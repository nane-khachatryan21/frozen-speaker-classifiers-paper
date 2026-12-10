"""Inventory the VoxCeleb1 development face-track tree and any audio beside it."""

from __future__ import annotations

import os
from pathlib import Path

import pandas as pd

from speaker_id.audio import discover_audio_root, probe_audio, sha256_file
from speaker_id.config import load_config, paths_of, project_root, protocol_config, resolve_path


def load_duplicate_video_ids(references_dir: Path) -> set[str]:
    """Prefer a freshly downloaded official list, then the vendored copy."""
    candidates = [
        references_dir / "voxceleb1_duplicates_official.txt",
        references_dir / "voxceleb1_duplicate_videos.txt",
    ]
    path = next((candidate for candidate in candidates if candidate.exists()), None)
    if path is None:
        raise FileNotFoundError(f"No duplicate-video list in {references_dir}")
    video_ids = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        video_ids.add(line.split("/")[-1])
    return video_ids


def count_track_frames(path: Path) -> int:
    """Count face-track rows. VoxCeleb writes one video frame per line."""
    count = 0
    with path.open("r", encoding="utf-8", errors="replace") as handle:
        for line in handle:
            if line[:1].isdigit():
                count += 1
    return count


def apply_exclusion_rules(
    frame: pd.DataFrame,
    duplicate_ids: set[str],
    abs_tol: float,
    rel_tol: float,
) -> pd.DataFrame:
    """Mark recording-level exclusions without using speaker-encoder scores.

    Multi-speaker YouTube ids and the official duplicate ids are removed from
    both enrollment and test. Exact audio hashes keep the lexicographically
    first crop and drop the rest. Same duration and file size across two
    videos of one speaker is only a flag.
    """
    data = frame.copy()
    video_speakers = data.groupby("video_id")["speaker_id"].nunique()
    shared_videos = set(video_speakers[video_speakers > 1].index.astype(str))
    reasons = []
    for record in data.itertuples(index=False):
        video_id = str(record.video_id)
        if video_id in shared_videos:
            reasons.append("multi_speaker_video")
        elif video_id in duplicate_ids:
            reasons.append("official_duplicate")
        else:
            reasons.append("")
    data["protocol_exclude_reason"] = reasons

    hashes = data["sha256"].fillna("").astype(str)
    hashed = data[(hashes != "") & (data["protocol_exclude_reason"] == "")]
    for _digest, group in hashed.groupby("sha256", sort=False):
        if len(group) < 2:
            continue
        ordered = group.sort_values(["utterance_id"])
        drop_ids = set(ordered["utterance_id"].astype(str).iloc[1:])
        mask = data["utterance_id"].astype(str).isin(drop_ids)
        data.loc[mask, "protocol_exclude_reason"] = "exact_duplicate"

    data["near_duplicate_flag"] = False
    present = data[data["audio_status"] == "present"].copy()
    if not present.empty and "duration_audio_sec" in present.columns and "file_size" in present.columns:
        present["duration_key"] = pd.to_numeric(present["duration_audio_sec"], errors="coerce").round(3)
        present["size_key"] = pd.to_numeric(present["file_size"], errors="coerce")
        grouped = present.dropna(subset=["duration_key", "size_key"]).groupby(
            ["speaker_id", "duration_key", "size_key"], sort=False
        )
        flagged: set[str] = set()
        for _key, group in grouped:
            if group["video_id"].nunique() > 1:
                flagged.update(group["utterance_id"].astype(str))
        data["near_duplicate_flag"] = data["utterance_id"].astype(str).isin(flagged)

    meta = pd.to_numeric(data["duration_meta_sec"], errors="coerce")
    audio = pd.to_numeric(data["duration_audio_sec"], errors="coerce")
    delta = (audio - meta).abs()
    relative = delta / meta.clip(lower=1e-6)
    comparable = audio.notna() & meta.notna()
    data["duration_mismatch_flag"] = comparable & ((delta > abs_tol) | (relative > rel_tol))
    return data


def _expected_audio_path(audio_root: Path | None, speaker_id: str, video_id: str, crop_id: str) -> Path | None:
    if audio_root is None:
        return None
    wav = audio_root / speaker_id / video_id / f"{crop_id}.wav"
    if wav.exists():
        return wav
    upper = wav.with_suffix(".WAV")
    if upper.exists():
        return upper
    return wav


def inventory_tree(metadata_root: Path, audio_root: Path | None, frame_rate: float) -> pd.DataFrame:
    rows = []
    speaker_dirs = sorted(
        (entry for entry in os.scandir(metadata_root) if entry.is_dir() and not entry.name.startswith(".")),
        key=lambda entry: entry.name,
    )
    for speaker_index, speaker_entry in enumerate(speaker_dirs, start=1):
        if speaker_index % 200 == 0:
            print(f"inventory: {speaker_index}/{len(speaker_dirs)} speakers", flush=True)
        for video_entry in os.scandir(speaker_entry.path):
            if not video_entry.is_dir():
                continue
            for crop_entry in os.scandir(video_entry.path):
                if not crop_entry.is_file() or not crop_entry.name.endswith(".txt"):
                    continue
                crop_id = crop_entry.name[:-4]
                metadata_path = Path(crop_entry.path)
                n_frames = count_track_frames(metadata_path)
                audio_path = _expected_audio_path(audio_root, speaker_entry.name, video_entry.name, crop_id)
                row = {
                    "utterance_id": f"{speaker_entry.name}/{video_entry.name}/{crop_id}",
                    "speaker_id": speaker_entry.name,
                    "video_id": video_entry.name,
                    "crop_id": crop_id,
                    "metadata_path": str(metadata_path.relative_to(project_root()))
                    if metadata_path.is_relative_to(project_root())
                    else str(metadata_path),
                    "audio_path": "" if audio_path is None else str(audio_path),
                    "audio_status": "missing",
                    "n_frames": n_frames,
                    "duration_meta_sec": n_frames / frame_rate if frame_rate else float("nan"),
                    "duration_audio_sec": "",
                    "sample_rate": "",
                    "n_channels": "",
                    "file_size": "",
                    "sha256": "",
                }
                if audio_path is not None and audio_path.exists():
                    probe = probe_audio(audio_path)
                    row["audio_status"] = probe["audio_status"]
                    if probe["audio_status"] == "present":
                        row["duration_audio_sec"] = probe["duration_audio_sec"]
                        row["sample_rate"] = probe["sample_rate"]
                        row["n_channels"] = probe["n_channels"]
                        row["file_size"] = probe["file_size"]
                        row["sha256"] = sha256_file(audio_path)
                rows.append(row)
    return pd.DataFrame(rows)


def run_audit(config_path: str) -> Path:
    config = load_config(config_path)
    protocol = protocol_config(config)
    paths = paths_of(config)
    root = project_root()
    metadata_root = resolve_path(paths["metadata_root"], root)
    configured_audio = resolve_path(paths["audio_root"], root)
    audio_root, audio_layout = discover_audio_root(configured_audio)
    if audio_layout == "missing":
        audio_root = None
    references_dir = resolve_path(paths["references_dir"], root)
    manifest_dir = resolve_path(paths["manifest_dir"], root)
    manifest_dir.mkdir(parents=True, exist_ok=True)
    duplicate_ids = load_duplicate_video_ids(references_dir)
    print(f"metadata root: {metadata_root}", flush=True)
    print(f"audio root: {audio_root if audio_root is not None else configured_audio} ({audio_layout})", flush=True)
    frame = inventory_tree(metadata_root, audio_root, float(protocol["frame_rate"]))
    frame = apply_exclusion_rules(
        frame,
        duplicate_ids,
        float(protocol["duration_mismatch_abs_sec"]),
        float(protocol["duration_mismatch_rel"]),
    )
    output = manifest_dir / "utterances.csv"
    frame.to_csv(output, index=False)
    counts = {
        "n_crops": int(len(frame)),
        "n_speakers": int(frame["speaker_id"].nunique()),
        "n_video_dirs": int(frame.groupby(["speaker_id", "video_id"]).ngroups),
        "n_unique_videos": int(frame["video_id"].nunique()),
        "n_present_audio": int((frame["audio_status"] == "present").sum()),
        "n_missing_audio": int((frame["audio_status"] == "missing").sum()),
        "n_unreadable_audio": int((frame["audio_status"] == "unreadable").sum()),
        "audio_layout": audio_layout,
        "duplicate_list_size": len(duplicate_ids),
    }
    print(counts, flush=True)
    (manifest_dir / "audit_counts.json").write_text(__import__("json").dumps(counts, indent=2), encoding="utf-8")
    return output


def screen_near_duplicates(
    utterances: pd.DataFrame,
    speakers: pd.DataFrame,
    assignments: pd.DataFrame,
    duration_sec: float = 0.05,
) -> tuple[pd.DataFrame, dict]:
    """Screen plausible cross-partition copies. This is not a waveform comparison.

    Two screens are hashed: exact file-size matches between the development and
    final partitions, and same-speaker enrollment-versus-test crops whose
    durations differ by at most ``duration_sec``. Other pairs are not hashed
    and are not compared.
    """
    import hashlib

    needed = {"utterance_id", "speaker_id", "video_id", "file_size", "duration_audio_sec", "sha256"}
    missing = needed.difference(utterances.columns)
    if missing:
        raise KeyError(f"Utterance table is missing {sorted(missing)}")
    partition = speakers.set_index("speaker_id")["partition"].astype(str)
    frame = utterances.copy()
    frame["utterance_id"] = frame["utterance_id"].astype(str)
    frame["speaker_id"] = frame["speaker_id"].astype(str)
    frame["partition"] = frame["speaker_id"].map(partition)
    experimental = frame[frame["partition"].isin(["dev", "final"])].copy()

    size_rows = []
    sized = experimental.dropna(subset=["file_size"])
    for file_size, group in sized.groupby("file_size"):
        partitions = set(group["partition"].astype(str))
        if partitions != {"dev", "final"} and not {"dev", "final"}.issubset(partitions):
            continue
        dev_rows = group[group["partition"] == "dev"]
        final_rows = group[group["partition"] == "final"]
        for left in dev_rows.itertuples(index=False):
            for right in final_rows.itertuples(index=False):
                if str(left.speaker_id) == str(right.speaker_id):
                    continue
                size_rows.append(
                    {
                        "screen": "cross_partition_file_size",
                        "file_size": int(file_size),
                        "left_utterance_id": str(left.utterance_id),
                        "right_utterance_id": str(right.utterance_id),
                        "left_speaker_id": str(left.speaker_id),
                        "right_speaker_id": str(right.speaker_id),
                        "left_partition": "dev",
                        "right_partition": "final",
                        "left_sha256": str(left.sha256),
                        "right_sha256": str(right.sha256),
                        "byte_identical": str(left.sha256) == str(right.sha256) and str(left.sha256) not in {"", "nan"},
                    }
                )

    enroll = assignments[assignments["role"] == "enrollment_pool"][
        ["utterance_id", "speaker_id", "video_id", "partition"]
    ].copy()
    test = assignments[assignments["role"] == "test"][["utterance_id", "speaker_id", "video_id", "partition"]].copy()
    for table in (enroll, test):
        table["utterance_id"] = table["utterance_id"].astype(str)
        table["speaker_id"] = table["speaker_id"].astype(str)
    meta = frame[["utterance_id", "duration_audio_sec", "sha256", "file_size"]]
    enroll = enroll.merge(meta, on="utterance_id", how="inner")
    test = test.merge(meta, on="utterance_id", how="inner")
    paired = enroll.merge(test, on=["speaker_id", "partition"], suffixes=("_enroll", "_test"))
    paired = paired[paired["video_id_enroll"].astype(str) != paired["video_id_test"].astype(str)]
    gap = (paired["duration_audio_sec_enroll"] - paired["duration_audio_sec_test"]).abs()
    paired = paired[gap <= float(duration_sec)]
    duration_rows = []
    for row in paired.itertuples(index=False):
        duration_rows.append(
            {
                "screen": "same_speaker_enrollment_test_duration",
                "file_size": "",
                "left_utterance_id": str(row.utterance_id_enroll),
                "right_utterance_id": str(row.utterance_id_test),
                "left_speaker_id": str(row.speaker_id),
                "right_speaker_id": str(row.speaker_id),
                "left_partition": str(row.partition),
                "right_partition": str(row.partition),
                "left_sha256": str(row.sha256_enroll),
                "right_sha256": str(row.sha256_test),
                "duration_gap_sec": abs(float(row.duration_audio_sec_enroll) - float(row.duration_audio_sec_test)),
                "byte_identical": str(row.sha256_enroll) == str(row.sha256_test) and str(row.sha256_enroll) not in {"", "nan"},
            }
        )
    screened = pd.DataFrame(size_rows + duration_rows)
    if screened.empty:
        screened = pd.DataFrame(
            columns=[
                "screen",
                "left_utterance_id",
                "right_utterance_id",
                "left_sha256",
                "right_sha256",
                "byte_identical",
            ]
        )
    digest = hashlib.sha256()
    for row in screened.itertuples(index=False):
        digest.update(str(row.screen).encode("utf-8"))
        digest.update(str(row.left_sha256).encode("utf-8"))
        digest.update(str(row.right_sha256).encode("utf-8"))
    summary = {
        "n_cross_partition_file_size_pairs": int(sum(1 for row in size_rows)),
        "n_duration_pairs": int(len(duration_rows)),
        "n_byte_identical": int(screened["byte_identical"].astype(bool).sum()) if not screened.empty else 0,
        "duration_window_sec": float(duration_sec),
        "screen_sha256": digest.hexdigest(),
        "content_compared": False,
        "not_checked": (
            "Pairs outside these two screens were not hashed and were not compared. "
            "Inside the screen, stored sha256 values were recorded. Waveforms were not compared sample by sample."
        ),
    }
    return screened, summary
