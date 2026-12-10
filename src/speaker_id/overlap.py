"""Targeted waveform screen. Flagged pairs are saved and not removed."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import signal

from speaker_id.audio import crop_from_start, load_audio
from speaker_id.config import load_config, paths_of, project_root, protocol_config, resolve_path
from speaker_id.integrity import verify_protocol
from speaker_id.tables import read_table

CORRELATION_THRESHOLD = 0.95
MAX_LAG_SEC = 0.05
SAMPLE_RATE = 16000
CROP_SECONDS = 2.0


def peak_normalized_correlation(left: np.ndarray, right: np.ndarray, sample_rate: int = SAMPLE_RATE) -> float:
    """Maximum absolute correlation over lags of at most 50 ms, at every sample."""
    left = np.asarray(left, dtype=np.float64)
    right = np.asarray(right, dtype=np.float64)
    left = left - float(left.mean()) if left.size else left
    right = right - float(right.mean()) if right.size else right
    if left.size == 0 or right.size == 0:
        return 0.0
    max_lag = int(MAX_LAG_SEC * sample_rate)
    corr = signal.correlate(left, right, mode="full", method="fft")
    lags = signal.correlation_lags(left.size, right.size, mode="full")
    energy_left = np.concatenate([[0.0], np.cumsum(left * left)])
    energy_right = np.concatenate([[0.0], np.cumsum(right * right)])
    best = 0.0
    for index, lag in enumerate(lags):
        lag = int(lag)
        if abs(lag) > max_lag:
            continue
        if lag >= 0:
            n_samples = min(left.size - lag, right.size)
            if n_samples <= 0:
                continue
            denom = np.sqrt((energy_left[lag + n_samples] - energy_left[lag]) * (energy_right[n_samples] - energy_right[0]))
        else:
            n_samples = min(right.size + lag, left.size)
            if n_samples <= 0:
                continue
            denom = np.sqrt((energy_left[n_samples] - energy_left[0]) * (energy_right[-lag + n_samples] - energy_right[-lag]))
        if denom == 0:
            continue
        value = abs(float(corr[index]) / float(denom))
        if value > best:
            best = value
    return best


def _prefix_bytes(waveform: np.ndarray) -> bytes:
    clipped = np.clip(np.asarray(waveform, dtype=np.float32), -1.0, 1.0)
    return clipped.tobytes()


def prefix_sha256(waveform: np.ndarray) -> str:
    return hashlib.sha256(_prefix_bytes(waveform)).hexdigest()


def _lex_first(frame: pd.DataFrame) -> pd.DataFrame:
    ordered = frame.sort_values("utterance_id")
    return ordered.groupby(["speaker_id", "video_id"], as_index=False).first()


def _load_prefix(path: str, cache: dict[str, np.ndarray]) -> np.ndarray:
    if path not in cache:
        waveform = load_audio(Path(path), SAMPLE_RATE)
        cache[path] = crop_from_start(waveform, SAMPLE_RATE, CROP_SECONDS)
    return cache[path]


def screen_development_content(
    utterances: pd.DataFrame,
    speakers: pd.DataFrame,
    assignments: pd.DataFrame,
    load_prefix=_load_prefix,
) -> pd.DataFrame:
    """Return flagged candidate pairs. An empty frame means nothing was flagged."""
    dev_speakers = set(speakers.loc[speakers["partition"] == "dev", "speaker_id"].astype(str))
    roles = assignments[assignments["speaker_id"].astype(str).isin(dev_speakers) & assignments["role"].isin(["enrollment_pool", "test"])]
    meta = utterances[["utterance_id", "audio_path", "sha256"]].copy()
    meta["utterance_id"] = meta["utterance_id"].astype(str)
    roles = roles.copy()
    roles["utterance_id"] = roles["utterance_id"].astype(str)
    roles["speaker_id"] = roles["speaker_id"].astype(str)
    joined = roles.merge(meta, on="utterance_id", how="inner")
    cache: dict[str, np.ndarray] = {}
    rows = []
    for speaker_index, (speaker_id, speaker_rows) in enumerate(joined.groupby("speaker_id"), start=1):
        print(f"content screen speaker {speaker_index}: {speaker_id}", flush=True)
        enroll = _lex_first(speaker_rows[speaker_rows["role"] == "enrollment_pool"])
        test = _lex_first(speaker_rows[speaker_rows["role"] == "test"])
        for left in enroll.itertuples(index=False):
            for right in test.itertuples(index=False):
                if str(left.video_id) == str(right.video_id):
                    continue
                left_wave = load_prefix(str(left.audio_path), cache)
                right_wave = load_prefix(str(right.audio_path), cache)
                left_hash = prefix_sha256(left_wave)
                right_hash = prefix_sha256(right_wave)
                correlation = 1.0 if left_hash == right_hash else peak_normalized_correlation(left_wave, right_wave)
                if left_hash == right_hash or correlation >= CORRELATION_THRESHOLD:
                    rows.append(
                        {
                            "screen": "same_speaker_enrollment_test_prefix",
                            "speaker_id": speaker_id,
                            "left_utterance_id": str(left.utterance_id),
                            "right_utterance_id": str(right.utterance_id),
                            "left_video_id": str(left.video_id),
                            "right_video_id": str(right.video_id),
                            "prefix_sha256_match": left_hash == right_hash,
                            "peak_correlation": correlation,
                            "full_file_sha256_match": str(left.sha256) == str(right.sha256),
                        }
                    )
    rows.extend(_cross_partition_prefix_matches(utterances, speakers, load_prefix, cache))
    columns = [
        "screen",
        "speaker_id",
        "left_utterance_id",
        "right_utterance_id",
        "left_video_id",
        "right_video_id",
        "prefix_sha256_match",
        "peak_correlation",
        "full_file_sha256_match",
    ]
    return pd.DataFrame(rows, columns=columns)


def _cross_partition_prefix_matches(utterances, speakers, load_prefix, cache) -> list[dict]:
    """Compare 2 s prefixes only inside file-size groups that span both partitions.

    Full-file hashes in those groups were already different. This does not
    correlate every pair, and it does not rebuild the 523,947-row list.
    """
    needed = {"utterance_id", "speaker_id", "audio_path", "file_size", "sha256"}
    if not needed.issubset(utterances.columns):
        return []
    partition = speakers.set_index("speaker_id")["partition"].astype(str)
    frame = utterances.copy()
    frame["utterance_id"] = frame["utterance_id"].astype(str)
    frame["speaker_id"] = frame["speaker_id"].astype(str)
    frame["partition"] = frame["speaker_id"].map(partition)
    frame = frame[frame["partition"].isin(["dev", "final"])].dropna(subset=["file_size"])
    matches = []
    grouped = list(frame.groupby("file_size"))
    print(f"content screen file-size groups {len(grouped)}", flush=True)
    for group_index, (file_size, group) in enumerate(grouped, start=1):
        if set(group["partition"].astype(str)) < {"dev", "final"}:
            continue
        if group_index % 25 == 0:
            print(f"content screen file-size group {group_index}/{len(grouped)}", flush=True)
        hashes = {}
        for row in group.itertuples(index=False):
            waveform = load_prefix(str(row.audio_path), cache)
            hashes[str(row.utterance_id)] = prefix_sha256(waveform)
        dev_rows = group[group["partition"] == "dev"]
        final_rows = group[group["partition"] == "final"]
        for left in dev_rows.itertuples(index=False):
            for right in final_rows.itertuples(index=False):
                if str(left.speaker_id) == str(right.speaker_id):
                    continue
                left_id = str(left.utterance_id)
                right_id = str(right.utterance_id)
                if hashes[left_id] != hashes[right_id]:
                    continue
                matches.append(
                    {
                        "screen": "cross_partition_prefix_hash",
                        "speaker_id": "",
                        "left_utterance_id": left_id,
                        "right_utterance_id": right_id,
                        "left_video_id": "",
                        "right_video_id": "",
                        "prefix_sha256_match": True,
                        "peak_correlation": 1.0,
                        "full_file_sha256_match": str(left.sha256) == str(right.sha256) and str(left.sha256) not in {"", "nan"},
                        "file_size": int(file_size),
                    }
                )
    return matches


def recheck_scored_membership(predictions_path: Path, manifest_dir: Path, protocol: dict) -> dict:
    """Compare the locked assignment with the completed grid's scored crops."""
    speakers = read_table(manifest_dir / "speakers.csv")
    assignments = read_table(manifest_dir / "crop_assignments.csv")
    subsets = read_table(manifest_dir / "enrollment_subsets.csv")
    errors = verify_protocol(speakers, assignments, subsets, protocol)
    dev = set(speakers.loc[speakers["partition"] == "dev", "speaker_id"].astype(str))
    final = set(speakers.loc[speakers["partition"] == "final", "speaker_id"].astype(str))
    if dev & final:
        errors.append("development and final speakers overlap")
    predictions = pd.read_csv(predictions_path, usecols=["utterance_id", "speaker_id", "enrollment_seed", "budget"])
    scored_speakers = set(predictions["speaker_id"].astype(str))
    if scored_speakers != dev:
        errors.append("scored speakers are not the full development partition")
    test_ids = set(
        assignments.loc[
            (assignments["partition"] == "dev") & (assignments["role"] == "test") & assignments["speaker_id"].astype(str).isin(dev),
            "utterance_id",
        ].astype(str)
    )
    scored_ids = set(predictions["utterance_id"].astype(str))
    if scored_ids != test_ids:
        errors.append("scored test crops are not the assigned development test crops")
    enroll_overlap = set(
        assignments.loc[(assignments["partition"] == "dev") & (assignments["role"] == "enrollment_pool"), "video_id"].astype(str)
    ) & set(assignments.loc[(assignments["partition"] == "dev") & (assignments["role"] == "test"), "video_id"].astype(str))
    if enroll_overlap:
        errors.append("an enrollment video is also a test video")
    utterances = read_table(manifest_dir / "utterances.csv")
    used = utterances[utterances["utterance_id"].astype(str).isin(scored_ids | set(subsets.loc[subsets["partition"] == "dev", "utterance_id"].astype(str)))]
    duplicate_hashes = int(used.loc[used["sha256"].astype(str).str.len() > 0, "sha256"].duplicated().sum())
    return {
        "ok": not errors and duplicate_hashes == 0,
        "errors": errors,
        "n_dev_speakers": len(dev),
        "n_final_speakers": len(final),
        "n_scored_test_crops": len(scored_ids),
        "duplicate_sha256_among_scored_or_enrollment": duplicate_hashes,
        "models_loaded": False,
    }


def run_screen(config_path: str) -> None:
    config = load_config(config_path)
    if str(config.get("screen_version", "v1")) == "expanded":
        from speaker_id.overlap_expanded import run_expanded_screen

        run_expanded_screen(config_path)
        return
    root = project_root()
    manifest_dir = resolve_path(paths_of(config)["manifest_dir"], root)
    output = resolve_path(config["output_dir"], root)
    output.mkdir(parents=True, exist_ok=True)
    protocol = protocol_config(config)
    if config.get("check_predictions"):
        report = recheck_scored_membership(resolve_path(config["check_predictions"], root), manifest_dir, protocol)
        text = json.dumps(report, indent=2)
        (output / "integrity_recheck.json").write_text(text, encoding="utf-8")
        fixed = root / "results" / "development" / "integrity_recheck.json"
        fixed.parent.mkdir(parents=True, exist_ok=True)
        fixed.write_text(text, encoding="utf-8")
        if not report["ok"]:
            raise RuntimeError("Scored membership does not match the locked assignment:\n" + "\n".join(report["errors"]))
        print(f"membership recheck ok: {report['n_scored_test_crops']} test crops", flush=True)
    speakers = read_table(manifest_dir / "speakers.csv")
    assignments = read_table(manifest_dir / "crop_assignments.csv")
    utterances = read_table(manifest_dir / "utterances.csv")
    if config.get("partition") == "final":
        speakers = speakers.copy()
        speakers.loc[speakers["partition"] == "final", "partition"] = "dev"
        speakers.loc[~speakers["speaker_id"].isin(assignments.loc[assignments["partition"] == "final", "speaker_id"]), "partition"] = "unused"
        assignments = assignments[assignments["partition"] == "final"].copy()
        assignments["partition"] = "dev"
    flagged = screen_development_content(utterances, speakers, assignments)
    flagged.to_csv(output / "content_candidates.csv", index=False)
    (output / "content_screen.json").write_text(
        json.dumps(
            {
                "correlation_threshold": CORRELATION_THRESHOLD,
                "max_lag_sec": MAX_LAG_SEC,
                "crop_seconds": CROP_SECONDS,
                "n_flagged": int(len(flagged)),
                "n_prefix_hash_matches": int(flagged["prefix_sha256_match"].sum()) if not flagged.empty else 0,
                "removed": False,
                "models_loaded": False,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"content screen flagged {len(flagged)} pairs", flush=True)
