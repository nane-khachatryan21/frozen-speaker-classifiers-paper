"""Listening files and a score-free review table for flagged waveform pairs."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import soundfile as sf

from speaker_id.audio import crop_from_start, load_audio
from speaker_id.overlap_expanded import (
    BUDGETS,
    CROP_SECONDS,
    MIN_OVERLAP_SEC,
    SAMPLE_RATE,
    SHORT_LAG_SEC,
    measure_windows,
    model_input_sha256,
    rules_for,
    scope_ids,
)

SILENCE_SEC = 0.5
KNOWN_LEFT = "id10838/BEOISoSqXqU/00001"
KNOWN_RIGHT = "id10838/RSchnoO2XtY/00001"
LIMITATION = (
    "The comparison uses the first 2.0 s only. Overlaps shorter than 1.0 s, "
    "correlation below 0.95, and material that starts later are not flagged. "
    "YouTube pages were not opened. No classifier score was consulted."
)


def _token(utterance_id: str) -> str:
    return str(utterance_id).replace("/", "_")


def _write_float(path: Path, waveform: np.ndarray, sample_rate: int = SAMPLE_RATE) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), np.asarray(waveform, dtype=np.float32), sample_rate, subtype="FLOAT")


def _write_pcm(path: Path, waveform: np.ndarray, sample_rate: int = SAMPLE_RATE) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    audio = np.asarray(waveform, dtype=np.float32)
    if audio.ndim == 1:
        sf.write(str(path), audio, sample_rate, subtype="PCM_16")
    else:
        sf.write(str(path), audio, sample_rate, subtype="PCM_16")


def _model_input(path: str) -> np.ndarray:
    return crop_from_start(load_audio(Path(path), SAMPLE_RATE), SAMPLE_RATE, CROP_SECONDS)


def _peak_normalize(waveform: np.ndarray) -> np.ndarray:
    peak = float(np.max(np.abs(waveform))) if waveform.size else 0.0
    if peak == 0:
        return np.asarray(waveform, dtype=np.float32)
    return (np.asarray(waveform, dtype=np.float32) / peak * 0.9).astype(np.float32)


def _back_to_back(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    gap = np.zeros(int(SILENCE_SEC * SAMPLE_RATE), dtype=np.float32)
    return np.concatenate([np.asarray(left, dtype=np.float32), gap, np.asarray(right, dtype=np.float32)])


def _aligned_stereo(left: np.ndarray, right: np.ndarray, lag_samples: int) -> np.ndarray:
    """Place the clips so left[lag] plays with right[0] when lag is positive."""
    left = np.asarray(left, dtype=np.float32)
    right = np.asarray(right, dtype=np.float32)
    if lag_samples >= 0:
        left_pad, right_pad = 0, int(lag_samples)
    else:
        left_pad, right_pad = int(-lag_samples), 0
    length = max(left_pad + left.size, right_pad + right.size)
    stereo = np.zeros((length, 2), dtype=np.float32)
    stereo[left_pad : left_pad + left.size, 0] = left
    stereo[right_pad : right_pad + right.size, 1] = right
    return stereo


def _plot(path: Path, left: np.ndarray, right: np.ndarray, lag_samples: int, title: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    time_left = np.arange(left.size) / SAMPLE_RATE
    time_right = np.arange(right.size) / SAMPLE_RATE
    figure, axes = plt.subplots(3, 1, figsize=(8, 6), sharex=False)
    axes[0].plot(time_left, left, linewidth=0.6)
    axes[0].set_ylabel("left")
    axes[1].plot(time_right, right, linewidth=0.6)
    axes[1].set_ylabel("right")
    stereo = _aligned_stereo(left, right, lag_samples)
    time_stereo = np.arange(stereo.shape[0]) / SAMPLE_RATE
    axes[2].plot(time_stereo, stereo[:, 0], linewidth=0.6, label="left")
    axes[2].plot(time_stereo, stereo[:, 1], linewidth=0.6, label="right")
    axes[2].set_ylabel("aligned")
    axes[2].legend(fontsize=8)
    axes[2].set_xlabel("seconds")
    figure.suptitle(title, fontsize=9)
    figure.tight_layout()
    figure.savefig(path, dpi=120)
    plt.close(figure)


def _membership(subsets: pd.DataFrame, utterance_id: str) -> str:
    rows = subsets[subsets["utterance_id"].astype(str) == str(utterance_id)]
    parts = []
    if rows.empty:
        return ""
    for seed, group in rows.groupby(rows["enrollment_seed"].astype(int)):
        rank = int(group["rank"].astype(int).min())
        budgets = [str(budget) for budget in BUDGETS if rank < budget]
        if budgets:
            parts.append(f"seed{int(seed)}:{','.join(budgets)}")
    return ";".join(parts)


def _budget_list(scope: dict, field: str, utterance_id: str) -> str:
    found = [str(budget) for budget, ids in scope[field].items() if utterance_id in ids]
    return ",".join(found)


def _role(assignments: pd.DataFrame, utterance_id: str) -> str:
    rows = assignments[assignments["utterance_id"].astype(str) == str(utterance_id)]
    if rows.empty:
        return ""
    return str(rows.iloc[0]["role"])


def _paths(utterances: pd.DataFrame) -> dict[str, str]:
    frame = utterances.copy()
    frame["utterance_id"] = frame["utterance_id"].astype(str)
    return frame.set_index("utterance_id")["audio_path"].astype(str).to_dict()


def scan_video_pair(assignments: pd.DataFrame, paths: dict[str, str], video_a: str, video_b: str) -> pd.DataFrame:
    """Compare every assigned crop from two videos. Local files only."""
    selected = assignments[
        assignments["video_id"].astype(str).isin([str(video_a), str(video_b)])
        & assignments["role"].astype(str).isin(["enrollment_pool", "test"])
    ].copy()
    selected["utterance_id"] = selected["utterance_id"].astype(str)
    waves = {}
    for utterance_id in sorted(set(selected["utterance_id"])):
        waves[utterance_id] = _model_input(paths[utterance_id])
    rows = []
    ids = sorted(waves)
    for index, left_id in enumerate(ids):
        for right_id in ids[index + 1 :]:
            windows = measure_windows(waves[left_id], waves[right_id])
            exact = model_input_sha256(waves[left_id]) == model_input_sha256(waves[right_id])
            rules = rules_for(windows, exact_hash=exact)
            chosen = windows["short"] if "short_lag" in rules else windows["broad"]
            rows.append(
                {
                    "left_utterance_id": left_id,
                    "right_utterance_id": right_id,
                    "left_video_id": left_id.split("/")[1],
                    "right_video_id": right_id.split("/")[1],
                    "same_video": left_id.split("/")[1] == right_id.split("/")[1],
                    "rules": ";".join(rules),
                    "flagged": bool(rules),
                    "correlation": chosen["correlation"],
                    "abs_correlation": chosen["abs_correlation"],
                    "lag_sec": chosen["lag_sec"],
                    "overlap_sec": chosen["overlap_sec"],
                    "fitted_gain": chosen["fitted_gain"],
                    "residual_energy": chosen["residual_energy"],
                    "residual_fraction": chosen["residual_fraction"],
                    "exact_hash": exact,
                }
            )
    return pd.DataFrame(rows)


def _group_key(row: pd.Series) -> tuple[str, str, str]:
    videos = tuple(sorted((str(row["left_video_id"]), str(row["right_video_id"]))))
    speaker = str(row["speaker_id"]) or str(row["left_utterance_id"]).split("/")[0]
    return (speaker, videos[0], videos[1])


def _write_pair_files(directory: Path, candidate_id: str, left_id: str, right_id: str, paths: dict[str, str], measurement: dict) -> dict[str, str]:
    directory.mkdir(parents=True, exist_ok=True)
    left_wave = _model_input(paths[left_id])
    right_wave = _model_input(paths[right_id])
    names = {}
    source_left = directory / f"source_{_token(left_id)}.wav"
    source_right = directory / f"source_{_token(right_id)}.wav"
    if not source_left.exists():
        shutil.copy2(paths[left_id], source_left)
    if not source_right.exists():
        shutil.copy2(paths[right_id], source_right)
    names["source_left"] = source_left.name
    names["source_right"] = source_right.name
    model_left = directory / f"model_input_{_token(left_id)}.wav"
    model_right = directory / f"model_input_{_token(right_id)}.wav"
    _write_float(model_left, left_wave)
    _write_float(model_right, right_wave)
    names["model_input_left"] = model_left.name
    names["model_input_right"] = model_right.name
    back = directory / f"back_to_back_{candidate_id}.wav"
    _write_pcm(back, _back_to_back(left_wave, right_wave))
    names["back_to_back"] = back.name
    stereo = directory / f"aligned_stereo_{candidate_id}.wav"
    lag_samples = int(round(float(measurement["lag_sec"]) * SAMPLE_RATE))
    _write_pcm(stereo, _aligned_stereo(left_wave, right_wave, lag_samples))
    names["aligned_stereo"] = stereo.name
    gain_left = directory / f"gain_normalized_listening_{_token(left_id)}.wav"
    gain_right = directory / f"gain_normalized_listening_{_token(right_id)}.wav"
    _write_pcm(gain_left, _peak_normalize(left_wave))
    _write_pcm(gain_right, _peak_normalize(right_wave))
    names["gain_normalized_left"] = gain_left.name
    names["gain_normalized_right"] = gain_right.name
    figure = directory / f"waveform_{candidate_id}.png"
    _plot(figure, left_wave, right_wave, lag_samples, f"{candidate_id}: {_token(left_id)} vs {_token(right_id)}")
    names["waveform"] = figure.name
    payload = {
        "candidate_id": candidate_id,
        "left_utterance_id": left_id,
        "right_utterance_id": right_id,
        "lag_sec": float(measurement["lag_sec"]),
        "lag_samples": lag_samples,
        "overlap_sec": float(measurement["overlap_sec"]),
        "correlation": float(measurement["correlation"]),
        "abs_correlation": float(measurement["abs_correlation"]),
        "fitted_gain": float(measurement["fitted_gain"]),
        "residual_energy": float(measurement["residual_energy"]),
        "residual_fraction": float(measurement["residual_fraction"]),
        "lag_convention": "Positive lag_sec means left[lag:] aligns with right[:overlap].",
        "gain_convention": "fitted_gain scales the mean-centered right overlap onto the left overlap.",
        "silence_between_back_to_back_sec": SILENCE_SEC,
        "youtube_pages_opened": False,
    }
    (directory / f"alignment_{candidate_id}.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    names["alignment"] = f"alignment_{candidate_id}.json"
    return names


def _known_row(paths: dict[str, str]) -> dict:
    left = _model_input(paths[KNOWN_LEFT])
    right = _model_input(paths[KNOWN_RIGHT])
    windows = measure_windows(left, right)
    exact = model_input_sha256(left) == model_input_sha256(right)
    rules = rules_for(windows, exact_hash=exact)
    chosen = windows["short"] if "short_lag" in rules else windows["broad"]
    return {
        "speaker_id": "id10838",
        "left_utterance_id": KNOWN_LEFT,
        "right_utterance_id": KNOWN_RIGHT,
        "left_video_id": "BEOISoSqXqU",
        "right_video_id": "RSchnoO2XtY",
        "relations": "enrollment_vs_test",
        "rules": ";".join(rules),
        "exact_hash": exact,
        "lag_sec": chosen["lag_sec"],
        "overlap_sec": chosen["overlap_sec"],
        "correlation": chosen["correlation"],
        "abs_correlation": chosen["abs_correlation"],
        "fitted_gain": chosen["fitted_gain"],
        "residual_energy": chosen["residual_energy"],
        "residual_fraction": chosen["residual_fraction"],
    }


def write_known_pair(review_dir: Path, utterances: pd.DataFrame, assignments: pd.DataFrame) -> Path:
    """Write listening files for the already flagged pair before the expanded screen."""
    review_dir.mkdir(parents=True, exist_ok=True)
    paths = _paths(utterances)
    directory = review_dir / "known_pair_id10838_BEOISoSqXqU_RSchnoO2XtY"
    row = _known_row(paths)
    names = _write_pair_files(directory, "C000", KNOWN_LEFT, KNOWN_RIGHT, paths, row)
    scan = scan_video_pair(assignments, paths, "BEOISoSqXqU", "RSchnoO2XtY")
    scan.to_csv(directory / "video_pair_crop_scan.csv", index=False)
    (directory / "pair_measurement.json").write_text(json.dumps(row, indent=2), encoding="utf-8")
    lines = [
        "# Known pair, prepared before the expanded screen",
        "",
        "These files are the local wavs for the pair already flagged by the first screen.",
        "YouTube pages were not opened. Classifier scores are not in this folder.",
        "",
        "1. Play the unmodified sources:",
        f"   - `{names['source_left']}`",
        f"   - `{names['source_right']}`",
        "2. Play the exact 2.0 s model inputs, float32, with no extra gain:",
        f"   - `{names['model_input_left']}`",
        f"   - `{names['model_input_right']}`",
        f"3. Play `{names['back_to_back']}`: left input, {SILENCE_SEC:.1f} s of silence, then the right input.",
        f"4. Play `{names['aligned_stereo']}`: left channel is the first crop, right channel is the second, shifted by the measured lag.",
        "5. Play the gain-normalized listening copies. The filename says listening. These are not the model inputs:",
        f"   - `{names['gain_normalized_left']}`",
        f"   - `{names['gain_normalized_right']}`",
        f"6. Look at `{names['waveform']}` and `{names['alignment']}`.",
        "7. Read `video_pair_crop_scan.csv` for the other crops from these two videos.",
        "",
    ]
    (directory / "README.md").write_text("\n".join(lines), encoding="utf-8")
    return directory


def _ensure_known(flagged: pd.DataFrame, paths: dict[str, str]) -> pd.DataFrame:
    if flagged.empty:
        return pd.DataFrame([_known_row(paths)])
    ids = set(zip(flagged["left_utterance_id"].astype(str), flagged["right_utterance_id"].astype(str)))
    if (KNOWN_LEFT, KNOWN_RIGHT) in ids or (KNOWN_RIGHT, KNOWN_LEFT) in ids:
        return flagged
    return pd.concat([flagged, pd.DataFrame([_known_row(paths)])], ignore_index=True)


def _add_scan_candidates(flagged: pd.DataFrame, scan: pd.DataFrame, video_a: str, video_b: str) -> pd.DataFrame:
    if scan.empty:
        return flagged
    existing = set(zip(flagged["left_utterance_id"].astype(str), flagged["right_utterance_id"].astype(str)))
    extra = []
    for row in scan.itertuples(index=False):
        if not bool(row.flagged):
            continue
        if str(row.left_video_id) == str(row.right_video_id):
            continue
        pair = (str(row.left_utterance_id), str(row.right_utterance_id))
        if pair in existing or (pair[1], pair[0]) in existing:
            continue
        extra.append(
            {
                "speaker_id": pair[0].split("/")[0],
                "left_utterance_id": pair[0],
                "right_utterance_id": pair[1],
                "left_video_id": video_a if pair[0].split("/")[1] == video_a else pair[0].split("/")[1],
                "right_video_id": pair[1].split("/")[1],
                "relations": "video_pair_followup",
                "rules": row.rules,
                "exact_hash": bool(row.exact_hash),
                "lag_sec": row.lag_sec,
                "overlap_sec": row.overlap_sec,
                "correlation": row.correlation,
                "abs_correlation": row.abs_correlation,
                "fitted_gain": row.fitted_gain,
                "residual_energy": row.residual_energy,
                "residual_fraction": row.residual_fraction,
            }
        )
        existing.add(pair)
    if not extra:
        return flagged
    return pd.concat([flagged, pd.DataFrame(extra)], ignore_index=True)


def build_review_package(
    flagged: pd.DataFrame,
    counts: dict,
    utterances: pd.DataFrame,
    assignments: pd.DataFrame,
    subsets: pd.DataFrame,
    speakers: pd.DataFrame,
    protocol: dict,
    review_dir: Path,
    screen_dir: Path,
) -> None:
    """Write the human package. Classifier scores are not copied."""
    review_dir.mkdir(parents=True, exist_ok=True)
    paths = _paths(utterances)
    flagged = _ensure_known(flagged, paths)
    scope = scope_ids(utterances, speakers, assignments, subsets, protocol)
    groups: dict[tuple[str, str, str], pd.DataFrame] = {}
    for key, subset in flagged.groupby(flagged.apply(_group_key, axis=1), sort=True):
        groups[key] = subset
    ordered_keys = sorted(groups)
    scan_cache: dict[tuple[str, str], pd.DataFrame] = {}
    augmented = []
    for key in ordered_keys:
        video_a, video_b = key[1], key[2]
        if (video_a, video_b) not in scan_cache and video_a and video_b:
            scan_cache[(video_a, video_b)] = scan_video_pair(assignments, paths, video_a, video_b)
        subset = groups[key]
        if (video_a, video_b) in scan_cache:
            subset = _add_scan_candidates(subset, scan_cache[(video_a, video_b)], video_a, video_b)
        augmented.append(subset)
    flagged = pd.concat(augmented, ignore_index=True) if augmented else flagged
    groups = {}
    for key, subset in flagged.groupby(flagged.apply(_group_key, axis=1), sort=True):
        groups[key] = subset.sort_values(["abs_correlation", "left_utterance_id", "right_utterance_id"], ascending=[False, True, True])
    ordered_keys = sorted(groups)
    records = []
    instructions = [
        "# Overlap review",
        "",
        "Listen before filling in a decision. This folder has no classifier scores.",
        "YouTube pages were not opened. The source copies are the local utterance files.",
        "",
        "For each candidate, the decision is one of: `same recorded event`, `different recording`, `uncertain`.",
        "Leave `review_decisions.csv` blank until you have listened. Do not delete any source recording.",
        "",
    ]
    candidate_number = 1
    for group_number, key in enumerate(ordered_keys, start=1):
        group_id = f"G{group_number:03d}"
        speaker, video_a, video_b = key
        directory = review_dir / "groups" / f"{group_id}_{speaker}_{video_a}_{video_b}"
        directory.mkdir(parents=True, exist_ok=True)
        if (video_a, video_b) in scan_cache:
            scan_cache[(video_a, video_b)].to_csv(directory / "video_pair_crop_scan.csv", index=False)
        subset = groups[key]
        related = [f"C{candidate_number + offset:03d}" for offset in range(len(subset))]
        instructions.append(f"## {group_id}: {speaker}, videos {video_a} and {video_b}")
        instructions.append("")
        instructions.append(f"Folder: `groups/{directory.name}`.")
        instructions.append("Start with the first candidate in this group. The later rows are other crops from the same videos.")
        instructions.append("")
        for offset, row in enumerate(subset.itertuples(index=False)):
            candidate_id = f"C{candidate_number:03d}"
            candidate_number += 1
            measurement = {
                "lag_sec": row.lag_sec,
                "overlap_sec": row.overlap_sec,
                "correlation": row.correlation,
                "abs_correlation": row.abs_correlation,
                "fitted_gain": row.fitted_gain,
                "residual_energy": row.residual_energy if row.residual_energy != "" else 0.0,
                "residual_fraction": row.residual_fraction,
            }
            names = _write_pair_files(
                directory,
                candidate_id,
                str(row.left_utterance_id),
                str(row.right_utterance_id),
                paths,
                measurement,
            )
            left_id = str(row.left_utterance_id)
            right_id = str(row.right_utterance_id)
            record = {
                "candidate_id": candidate_id,
                "group_id": group_id,
                "speaker_id": speaker,
                "left_utterance_id": left_id,
                "right_utterance_id": right_id,
                "left_video_id": str(row.left_video_id),
                "right_video_id": str(row.right_video_id),
                "left_role": _role(assignments, left_id),
                "right_role": _role(assignments, right_id),
                "relations": row.relations,
                "rules": row.rules,
                "exact_hash": bool(row.exact_hash),
                "lag_sec": row.lag_sec,
                "overlap_sec": row.overlap_sec,
                "correlation": row.correlation,
                "abs_correlation": row.abs_correlation,
                "fitted_gain": row.fitted_gain,
                "residual_energy": row.residual_energy,
                "residual_fraction": row.residual_fraction,
                "left_enrollment_seeds_budgets": _membership(subsets, left_id),
                "right_enrollment_seeds_budgets": _membership(subsets, right_id),
                "left_fit_budgets": _budget_list(scope, "fit", left_id),
                "left_validation_budgets": _budget_list(scope, "val", left_id),
                "right_fit_budgets": _budget_list(scope, "fit", right_id),
                "right_validation_budgets": _budget_list(scope, "val", right_id),
                "related_candidate_ids": ";".join(item for item in related if item != candidate_id),
                "listening_dir": f"groups/{directory.name}",
                "back_to_back": names["back_to_back"],
                "aligned_stereo": names["aligned_stereo"],
                "waveform": names["waveform"],
                "alignment": names["alignment"],
                "limitations": LIMITATION,
            }
            records.append(record)
            instructions.extend(
                [
                    f"### {candidate_id}",
                    "",
                    f"1. Play `groups/{directory.name}/{names['source_left']}` and `groups/{directory.name}/{names['source_right']}`. These are unmodified copies.",
                    f"2. Play `groups/{directory.name}/{names['model_input_left']}` and `groups/{directory.name}/{names['model_input_right']}`. These are the exact 2.0 s inputs.",
                    f"3. Play `groups/{directory.name}/{names['back_to_back']}` ({SILENCE_SEC:.1f} s of silence between the inputs).",
                    f"4. Play `groups/{directory.name}/{names['aligned_stereo']}` (left channel is the first crop, right channel is the second).",
                    f"5. Play `groups/{directory.name}/{names['gain_normalized_left']}` and `groups/{directory.name}/{names['gain_normalized_right']}`. The filename says these are listening copies, not the model inputs.",
                    f"6. Look at `groups/{directory.name}/{names['waveform']}` and `groups/{directory.name}/{names['alignment']}`.",
                    "",
                ]
            )
        instructions.append(f"Other crops from these videos: `groups/{directory.name}/video_pair_crop_scan.csv`.")
        instructions.append("")
    candidates = pd.DataFrame(records)
    candidates.to_csv(review_dir / "candidates.csv", index=False)
    decisions = candidates[["candidate_id", "group_id", "left_utterance_id", "right_utterance_id"]].copy()
    decisions["decision"] = ""
    decisions["comment"] = ""
    decisions.to_csv(review_dir / "review_decisions.csv", index=False)
    (review_dir / "README.md").write_text("\n".join(instructions), encoding="utf-8")
    _coverage(review_dir, screen_dir, counts, len(candidates), len(ordered_keys))


def _coverage(review_dir: Path, screen_dir: Path, counts: dict, n_candidates: int, n_groups: int) -> None:
    lines = [
        "# Coverage",
        "",
        "Classifier scores were not read. Nothing was removed from the manifests or the audio tree.",
        "",
        "## Already checked, and left unchanged",
        "",
        "- One lex-first 2 s crop per enrollment video against one lex-first 2 s crop per test video.",
        "- Absolute correlation at least 0.95 with lag at most 50 ms.",
        "- Cross-partition 2 s hashes only when the original files had the same size. Those hashes clipped samples to [-1, 1].",
        "- That run flagged one pair, `id10838/BEOISoSqXqU/00001` against `id10838/RSchnoO2XtY/00001`.",
        "",
        "## This screen",
        "",
        "- Development enrollment crops with rank below 20, fit and validation crops at budgets 2, 5, 10, and 20, and every development test crop.",
        "- Relations: enrollment versus test, fit versus validation, and tuning crops versus test. Same-video pairs were not correlated in that pass.",
        f"- Exact sha256 of the unclipped float32 model input. Development inputs hashed: {counts.get('n_model_inputs_hashed_development', 0)}. Final enrollment and test inputs hashed, with no file-size gate: {counts.get('n_model_inputs_hashed_final', 0)}.",
        f"- Short lag: correlation at least 0.95 and lag at most {SHORT_LAG_SEC:.3f} s.",
        f"- Broader offset: correlation at least 0.95, overlap at least {MIN_OVERLAP_SEC:.1f} s, and lag at most 1.0 s.",
        f"- Same-video relation checks skipped: {counts.get('n_same_video_pairs_skipped', 0)}.",
        f"- Pairs measured by correlation: {counts.get('n_correlation_pairs', 0)}.",
        f"- Flagged rows written by the screen: {counts.get('n_flagged', 0)}. Review candidates after grouping the video scans: {n_candidates} in {n_groups} groups.",
        f"- Crops shorter than 2.0 s, listed and not compared: {counts.get('n_shorter_than_crop', 0)}.",
        "",
        "## Still not checked",
        "",
        "- Speech that overlaps only after the first 2 seconds.",
        "- Offsets that leave less than 1.0 seconds of overlap inside those 2 seconds.",
        "- Re-encoding or editing that keeps the correlation below 0.95.",
        "- Waveform correlation between development and final speakers, except where the unclipped 2 s hashes match.",
        "- The original YouTube pages. Only the local utterance files were opened.",
        "",
        f"Screen directory: `{screen_dir}`.",
        "",
    ]
    (review_dir / "coverage.md").write_text("\n".join(lines), encoding="utf-8")
