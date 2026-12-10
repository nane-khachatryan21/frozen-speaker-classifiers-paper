"""CSV readers that keep speaker, video, and crop identifiers as strings."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

STRING_COLUMNS = [
    "utterance_id",
    "speaker_id",
    "video_id",
    "crop_id",
    "audio_status",
    "protocol_exclude_reason",
    "sha256",
    "audio_path",
    "metadata_path",
    "partition",
    "role",
    "gender",
    "split_method",
    "ineligible_reason",
    "stratification",
]


def read_table(path: Path) -> pd.DataFrame:
    header = pd.read_csv(path, nrows=0).columns.tolist()
    dtype = {column: str for column in STRING_COLUMNS if column in header}
    frame = pd.read_csv(path, dtype=dtype, keep_default_na=False)
    for column in ("near_duplicate_flag", "duration_mismatch_flag", "protocol_eligible", "audio_eligible"):
        if column in frame.columns:
            frame[column] = frame[column].astype(str).str.lower().isin(["1", "true", "yes"])
    for column in (
        "n_frames",
        "duration_meta_sec",
        "duration_audio_sec",
        "sample_rate",
        "n_channels",
        "file_size",
        "partition_order",
        "rank",
        "enrollment_seed",
    ):
        if column in frame.columns:
            frame[column] = pd.to_numeric(frame[column], errors="coerce")
    return frame
