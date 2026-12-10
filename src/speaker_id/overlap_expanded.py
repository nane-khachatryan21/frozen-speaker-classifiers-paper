"""Expanded development waveform screen.

Thresholds are declared in notes/audio_overlap_screen_v2.md. This module
does not read classifier scores or speaker embeddings, and it does not
remove crops.
"""

from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import signal

from speaker_id.audio import crop_from_start, load_audio
from speaker_id.config import load_config, paths_of, project_root, protocol_config, resolve_path
from speaker_id.selection import selection_utterances
from speaker_id.tables import read_table

CORRELATION_THRESHOLD = 0.95
SHORT_LAG_SEC = 0.05
BROAD_LAG_SEC = 1.0
MIN_OVERLAP_SEC = 1.0
SAMPLE_RATE = 16000
CROP_SECONDS = 2.0
BUDGETS = (2, 5, 10, 20)
ENROLLMENT_POOL = 20


def model_input_sha256(waveform: np.ndarray) -> str:
    """Hash the model-input samples. No clipping and no extra scaling."""
    samples = np.asarray(waveform, dtype=np.float32)
    return hashlib.sha256(samples.tobytes()).hexdigest()


def _center(waveform: np.ndarray) -> np.ndarray:
    values = np.asarray(waveform, dtype=np.float64)
    if values.size == 0:
        return values
    return values - float(values.mean())


def _best_window(
    left: np.ndarray,
    right: np.ndarray,
    corr: np.ndarray,
    lags: np.ndarray,
    max_lag: int,
    min_overlap: int,
) -> dict | None:
    """Pick the lag inside the window with the largest absolute correlation."""
    energy_left = np.concatenate([[0.0], np.cumsum(left * left)])
    energy_right = np.concatenate([[0.0], np.cumsum(right * right)])
    n_left = int(left.size)
    n_right = int(right.size)
    mask = np.abs(lags) <= max_lag
    use_lags = lags[mask].astype(np.int64)
    use_corr = np.asarray(corr[mask], dtype=np.float64)
    if use_lags.size == 0:
        return None
    overlap = np.empty(use_lags.size, dtype=np.int64)
    left_energy = np.empty(use_lags.size, dtype=np.float64)
    right_energy = np.empty(use_lags.size, dtype=np.float64)
    positive = use_lags >= 0
    negative = ~positive
    if np.any(positive):
        lag = use_lags[positive]
        overlap[positive] = np.minimum(n_left - lag, n_right)
        overlap_positive = overlap[positive]
        left_energy[positive] = energy_left[lag + overlap_positive] - energy_left[lag]
        right_energy[positive] = energy_right[overlap_positive] - energy_right[0]
    if np.any(negative):
        lag = use_lags[negative]
        overlap[negative] = np.minimum(n_right + lag, n_left)
        overlap_negative = overlap[negative]
        left_energy[negative] = energy_left[overlap_negative] - energy_left[0]
        right_energy[negative] = energy_right[-lag + overlap_negative] - energy_right[-lag]
    denom = np.sqrt(np.maximum(left_energy, 0.0) * np.maximum(right_energy, 0.0))
    valid = (overlap >= max(int(min_overlap), 1)) & (denom > 0)
    if not np.any(valid):
        return None
    score = np.zeros(use_lags.size, dtype=np.float64)
    score[valid] = np.abs(use_corr[valid] / denom[valid])
    index = int(np.argmax(score))
    lag = int(use_lags[index])
    n_overlap = int(overlap[index])
    if lag >= 0:
        aligned_left = left[lag : lag + n_overlap]
        aligned_right = right[:n_overlap]
    else:
        aligned_left = left[:n_overlap]
        aligned_right = right[-lag : -lag + n_overlap]
    right_energy_overlap = float(np.dot(aligned_right, aligned_right))
    gain = 0.0 if right_energy_overlap == 0 else float(np.dot(aligned_left, aligned_right) / right_energy_overlap)
    residual = aligned_left - gain * aligned_right
    residual_energy = float(np.dot(residual, residual))
    left_energy_overlap = float(np.dot(aligned_left, aligned_left))
    residual_fraction = 0.0 if left_energy_overlap == 0 else residual_energy / left_energy_overlap
    signed = 0.0 if denom[index] == 0 else float(use_corr[index] / denom[index])
    return {
        "lag_samples": lag,
        "overlap_samples": n_overlap,
        "correlation": signed,
        "abs_correlation": float(score[index]),
        "fitted_gain": gain,
        "residual_energy": residual_energy,
        "residual_fraction": residual_fraction,
    }


def measure_windows(left: np.ndarray, right: np.ndarray, sample_rate: int = SAMPLE_RATE) -> dict[str, dict]:
    """Short-lag and broader-offset measurements from one correlation."""
    centered_left = _center(left)
    centered_right = _center(right)
    if centered_left.size == 0 or centered_right.size == 0:
        empty = _empty_measurement(sample_rate)
        return {"short": empty, "broad": empty}
    corr = signal.correlate(centered_left, centered_right, mode="full", method="fft")
    lags = signal.correlation_lags(centered_left.size, centered_right.size, mode="full")
    short = _best_window(centered_left, centered_right, corr, lags, int(SHORT_LAG_SEC * sample_rate), 1)
    broad = _best_window(
        centered_left,
        centered_right,
        corr,
        lags,
        int(BROAD_LAG_SEC * sample_rate),
        int(MIN_OVERLAP_SEC * sample_rate),
    )
    return {
        "short": _finish(short, sample_rate),
        "broad": _finish(broad, sample_rate),
    }


def _empty_measurement(sample_rate: int) -> dict:
    return _finish(None, sample_rate)


def _finish(found: dict | None, sample_rate: int) -> dict:
    if found is None:
        return {
            "lag_samples": 0,
            "lag_sec": 0.0,
            "overlap_samples": 0,
            "overlap_sec": 0.0,
            "correlation": 0.0,
            "abs_correlation": 0.0,
            "fitted_gain": 0.0,
            "residual_energy": 0.0,
            "residual_fraction": 0.0,
        }
    found["lag_sec"] = float(found["lag_samples"]) / float(sample_rate)
    found["overlap_sec"] = float(found["overlap_samples"]) / float(sample_rate)
    return found


def rules_for(windows: dict[str, dict], exact_hash: bool = False) -> list[str]:
    rules = []
    if exact_hash:
        rules.append("exact_hash")
    if windows["short"]["abs_correlation"] >= CORRELATION_THRESHOLD:
        rules.append("short_lag")
    broad = windows["broad"]
    if broad["abs_correlation"] >= CORRELATION_THRESHOLD and broad["overlap_sec"] + 1e-9 >= MIN_OVERLAP_SEC:
        rules.append("broad_offset")
    return rules


def primary_measurement(windows: dict[str, dict], rules: list[str]) -> dict:
    """Prefer the short-lag alignment when that rule fires."""
    if "short_lag" in rules:
        return windows["short"]
    return windows["broad"]


def _video_of(utterance_id: str) -> str:
    parts = str(utterance_id).split("/")
    return parts[1] if len(parts) > 1 else ""


def _speaker_of(utterance_id: str) -> str:
    return str(utterance_id).split("/")[0]


def scope_ids(utterances: pd.DataFrame, speakers: pd.DataFrame, assignments: pd.DataFrame, subsets: pd.DataFrame, protocol: dict) -> dict:
    """Crops the expanded screen is allowed to compare."""
    dev = set(speakers.loc[speakers["partition"].astype(str) == "dev", "speaker_id"].astype(str))
    dev_assign = assignments[
        (assignments["partition"].astype(str) == "dev") & assignments["speaker_id"].astype(str).isin(dev)
    ].copy()
    dev_assign["utterance_id"] = dev_assign["utterance_id"].astype(str)
    dev_assign["speaker_id"] = dev_assign["speaker_id"].astype(str)
    dev_assign["video_id"] = dev_assign["video_id"].astype(str)
    used = subsets[
        (subsets["partition"].astype(str) == "dev")
        & subsets["speaker_id"].astype(str).isin(dev)
        & (subsets["rank"].astype(int) < ENROLLMENT_POOL)
    ]
    used_ids = set(used["utterance_id"].astype(str))
    test_ids = set(dev_assign.loc[dev_assign["role"].astype(str) == "test", "utterance_id"].astype(str))
    fit = {}
    val = {}
    for budget in BUDGETS:
        fit_rows, val_rows = selection_utterances(
            utterances, assignments, subsets, sorted(dev), budget, "dev", protocol
        )
        fit[budget] = set(map(str, fit_rows))
        val[budget] = set(map(str, val_rows))
    fit_ids = set().union(*fit.values())
    val_ids = set().union(*val.values())
    return {
        "dev_speakers": dev,
        "assignments": dev_assign,
        "used_ids": used_ids,
        "test_ids": test_ids,
        "fit": fit,
        "val": val,
        "fit_ids": fit_ids,
        "val_ids": val_ids,
        "scope_ids": used_ids | fit_ids | val_ids | test_ids,
    }


def _directed(left_id: str, right_id: str, scope: dict) -> tuple[str, str]:
    """Put a test crop, or otherwise a validation crop, on the right."""
    left_test = left_id in scope["test_ids"]
    right_test = right_id in scope["test_ids"]
    if left_test != right_test:
        return (right_id, left_id) if left_test else (left_id, right_id)
    left_val = left_id in scope["val_ids"] and left_id not in scope["fit_ids"]
    right_val = right_id in scope["val_ids"] and right_id not in scope["fit_ids"]
    if left_val != right_val:
        return (right_id, left_id) if left_val else (left_id, right_id)
    return (left_id, right_id) if left_id <= right_id else (right_id, left_id)


def correlation_pairs(scope: dict) -> tuple[dict[tuple[str, str], set[str]], int]:
    """One directed pair for every allowed relation. Same-video pairs are counted and skipped."""
    pairs: dict[tuple[str, str], set[str]] = defaultdict(set)
    skipped = 0
    by_speaker: dict[str, dict[str, set[str]]] = defaultdict(lambda: {"used": set(), "test": set(), "fit": set(), "val": set()})
    for utterance_id in scope["scope_ids"]:
        speaker_id = _speaker_of(utterance_id)
        bucket = by_speaker[speaker_id]
        if utterance_id in scope["used_ids"]:
            bucket["used"].add(utterance_id)
        if utterance_id in scope["test_ids"]:
            bucket["test"].add(utterance_id)
        if utterance_id in scope["fit_ids"]:
            bucket["fit"].add(utterance_id)
        if utterance_id in scope["val_ids"]:
            bucket["val"].add(utterance_id)

    def add(left_candidates: set[str], right_candidates: set[str], relation: str) -> None:
        nonlocal skipped
        for left_id in left_candidates:
            for right_id in right_candidates:
                if left_id == right_id:
                    continue
                if _video_of(left_id) == _video_of(right_id):
                    skipped += 1
                    continue
                key = _directed(left_id, right_id, scope)
                pairs[key].add(relation)

    for bucket in by_speaker.values():
        add(bucket["used"], bucket["test"], "enrollment_vs_test")
        add(bucket["fit"], bucket["val"], "fit_vs_validation")
        add(bucket["fit"] | bucket["val"], bucket["test"], "tuning_vs_test")
    return pairs, skipped


def _load_input(path: str, cache: dict[str, np.ndarray]) -> np.ndarray:
    if path not in cache:
        waveform = load_audio(Path(path), SAMPLE_RATE)
        if waveform.size < int(CROP_SECONDS * SAMPLE_RATE):
            raise ValueError(f"Shorter than {CROP_SECONDS:.1f}s: {path}")
        cache[path] = crop_from_start(waveform, SAMPLE_RATE, CROP_SECONDS)
    return cache[path]


def _candidate_row(left_id: str, right_id: str, relations: set[str], rules: list[str], windows: dict, exact: bool) -> dict:
    chosen = primary_measurement(windows, rules)
    return {
        "speaker_id": _speaker_of(left_id),
        "left_utterance_id": left_id,
        "right_utterance_id": right_id,
        "left_video_id": _video_of(left_id),
        "right_video_id": _video_of(right_id),
        "relations": ";".join(sorted(relations)),
        "rules": ";".join(rules),
        "exact_hash": bool(exact),
        "lag_sec": chosen["lag_sec"],
        "overlap_sec": chosen["overlap_sec"],
        "correlation": chosen["correlation"],
        "abs_correlation": chosen["abs_correlation"],
        "fitted_gain": chosen["fitted_gain"],
        "residual_energy": chosen["residual_energy"],
        "residual_fraction": chosen["residual_fraction"],
        "short_abs_correlation": windows["short"]["abs_correlation"],
        "broad_abs_correlation": windows["broad"]["abs_correlation"],
        "broad_lag_sec": windows["broad"]["lag_sec"],
        "broad_overlap_sec": windows["broad"]["overlap_sec"],
    }


def screen_arrays(pairs: dict[tuple[str, str], set[str]], waveforms: dict[str, np.ndarray], hashes: dict[str, str]) -> tuple[pd.DataFrame, dict]:
    """Flag pairs from arrays already in memory. Used by the tests and the file screen."""
    rows = []
    exact_keys = set()
    buckets: dict[str, list[str]] = defaultdict(list)
    for utterance_id, digest in hashes.items():
        buckets[digest].append(utterance_id)
    exact_pairs = 0
    for digest, ids in buckets.items():
        if len(ids) < 2:
            continue
        ordered = sorted(ids)
        for index, left_id in enumerate(ordered):
            for right_id in ordered[index + 1 :]:
                exact_pairs += 1
                key = _pair_key(left_id, right_id, pairs)
                exact_keys.add(key)
    compared = 0
    seen = set()
    work = dict(pairs)
    for left_id, right_id in list(exact_keys):
        work.setdefault((left_id, right_id), set()).add("exact_model_input")
    for (left_id, right_id), relations in work.items():
        if left_id not in waveforms or right_id not in waveforms:
            continue
        seen.add((left_id, right_id))
        windows = measure_windows(waveforms[left_id], waveforms[right_id])
        exact = hashes.get(left_id, "left") == hashes.get(right_id, "right") and left_id in hashes and right_id in hashes
        rules = rules_for(windows, exact_hash=exact)
        compared += 1
        if rules:
            rows.append(_candidate_row(left_id, right_id, relations, rules, windows, exact))
    counts = {
        "n_correlation_pairs": compared,
        "n_exact_pairs_within_loaded": exact_pairs,
        "n_flagged": len(rows),
        "n_flagged_exact_hash": int(sum("exact_hash" in row["rules"].split(";") for row in rows)),
        "n_flagged_short_lag": int(sum("short_lag" in row["rules"].split(";") for row in rows)),
        "n_flagged_broad_offset": int(sum("broad_offset" in row["rules"].split(";") for row in rows)),
    }
    return pd.DataFrame(rows), counts


def _pair_key(left_id: str, right_id: str, pairs: dict[tuple[str, str], set[str]]) -> tuple[str, str]:
    if (left_id, right_id) in pairs:
        return (left_id, right_id)
    if (right_id, left_id) in pairs:
        return (right_id, left_id)
    return (left_id, right_id) if left_id <= right_id else (right_id, left_id)


def run_expanded_screen(config_path: str) -> None:
    config = load_config(config_path)
    root = project_root()
    manifest_dir = resolve_path(paths_of(config)["manifest_dir"], root)
    output = resolve_path(config["output_dir"], root)
    review_dir = resolve_path(config.get("review_dir", "results/development/overlap_review"), root)
    output.mkdir(parents=True, exist_ok=True)
    protocol = protocol_config(config)
    speakers = read_table(manifest_dir / "speakers.csv")
    assignments = read_table(manifest_dir / "crop_assignments.csv")
    subsets = read_table(manifest_dir / "enrollment_subsets.csv")
    utterances = read_table(manifest_dir / "utterances.csv")
    scope = scope_ids(utterances, speakers, assignments, subsets, protocol)
    pairs, skipped = correlation_pairs(scope)
    print(
        f"expanded screen scope {len(scope['scope_ids'])} crops, {len(pairs)} pairs, {skipped} same-video skips",
        flush=True,
    )
    meta = utterances.copy()
    meta["utterance_id"] = meta["utterance_id"].astype(str)
    paths = meta.set_index("utterance_id")["audio_path"].astype(str).to_dict()
    cache: dict[str, np.ndarray] = {}
    waveforms: dict[str, np.ndarray] = {}
    hashes: dict[str, str] = {}
    short = []
    for index, utterance_id in enumerate(sorted(scope["scope_ids"]), start=1):
        if index % 200 == 0 or index == 1:
            print(f"decode development {index}/{len(scope['scope_ids'])}", flush=True)
        try:
            waveform = _load_input(paths[utterance_id], cache)
        except ValueError as exc:
            short.append({"utterance_id": utterance_id, "error": str(exc)})
            continue
        waveforms[utterance_id] = waveform
        hashes[utterance_id] = model_input_sha256(waveform)
    flagged, counts = screen_arrays(pairs, waveforms, hashes)
    waveforms.clear()
    cache.clear()
    cross_rows, final_hashed = _cross_partition_hashes(
        utterances, speakers, assignments, hashes, paths, short
    )
    if not cross_rows.empty:
        flagged = pd.concat([flagged, cross_rows], ignore_index=True)
    counts["n_flagged"] = int(len(flagged))
    counts["n_flagged_cross_partition"] = int(len(cross_rows))
    counts.update(
        {
            "n_development_crops_in_scope": len(scope["scope_ids"]),
            "n_used_enrollment_crops": len(scope["used_ids"]),
            "n_fit_crops": len(scope["fit_ids"]),
            "n_validation_crops": len(scope["val_ids"]),
            "n_test_crops": len(scope["test_ids"]),
            "n_same_video_pairs_skipped": skipped,
            "n_model_inputs_hashed_development": len(hashes),
            "n_model_inputs_hashed_final": final_hashed,
            "n_shorter_than_crop": len(short),
            "correlation_threshold": CORRELATION_THRESHOLD,
            "short_lag_sec": SHORT_LAG_SEC,
            "broad_lag_sec": BROAD_LAG_SEC,
            "min_overlap_sec": MIN_OVERLAP_SEC,
            "crop_seconds": CROP_SECONDS,
            "removed": False,
            "models_loaded": False,
            "classifier_scores_read": False,
        }
    )
    flagged.to_csv(output / "content_candidates.csv", index=False)
    (output / "content_screen.json").write_text(json.dumps(counts, indent=2), encoding="utf-8")
    if short:
        pd.DataFrame(short).to_csv(output / "short_crops.csv", index=False)
    print(f"expanded screen flagged {len(flagged)} pairs", flush=True)
    from speaker_id.review_package import build_review_package

    build_review_package(
        flagged,
        counts,
        utterances,
        assignments,
        subsets,
        speakers,
        protocol,
        review_dir,
        output,
    )


def _cross_partition_hashes(utterances, speakers, assignments, dev_hashes, paths, short) -> tuple[pd.DataFrame, int]:
    """Hash final enrollment and test inputs with no file-size gate."""
    final_speakers = set(speakers.loc[speakers["partition"].astype(str) == "final", "speaker_id"].astype(str))
    final_rows = assignments[
        assignments["speaker_id"].astype(str).isin(final_speakers)
        & assignments["role"].isin(["enrollment_pool", "test"])
        & (assignments["partition"].astype(str) == "final")
    ]
    dev_buckets: dict[str, list[str]] = defaultdict(list)
    for utterance_id, digest in dev_hashes.items():
        dev_buckets[digest].append(utterance_id)
    matches = []
    hashed = 0
    ids = sorted(set(final_rows["utterance_id"].astype(str)))
    for index, utterance_id in enumerate(ids, start=1):
        if index % 500 == 0 or index == 1:
            print(f"hash final {index}/{len(ids)}", flush=True)
        path = paths.get(utterance_id)
        if path is None:
            short.append({"utterance_id": utterance_id, "error": "missing audio path"})
            continue
        try:
            waveform = load_audio(Path(path), SAMPLE_RATE)
            waveform = crop_from_start(waveform, SAMPLE_RATE, CROP_SECONDS)
        except ValueError as exc:
            short.append({"utterance_id": utterance_id, "error": str(exc)})
            continue
        hashed += 1
        digest = model_input_sha256(waveform)
        del waveform
        if digest not in dev_buckets:
            continue
        for dev_id in dev_buckets[digest]:
            matches.append(
                {
                    "speaker_id": "",
                    "left_utterance_id": dev_id,
                    "right_utterance_id": utterance_id,
                    "left_video_id": _video_of(dev_id),
                    "right_video_id": _video_of(utterance_id),
                    "relations": "cross_partition_exact_hash",
                    "rules": "exact_hash",
                    "exact_hash": True,
                    "lag_sec": 0.0,
                    "overlap_sec": CROP_SECONDS,
                    "correlation": 1.0,
                    "abs_correlation": 1.0,
                    "fitted_gain": 1.0,
                    "residual_energy": 0.0,
                    "residual_fraction": 0.0,
                    "short_abs_correlation": 1.0,
                    "broad_abs_correlation": 1.0,
                    "broad_lag_sec": 0.0,
                    "broad_overlap_sec": CROP_SECONDS,
                }
            )
    return pd.DataFrame(matches), hashed
