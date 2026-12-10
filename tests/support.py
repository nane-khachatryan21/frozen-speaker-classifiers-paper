"""Small waveform and protocol fixtures."""

from __future__ import annotations

import wave
from pathlib import Path

import numpy as np
import pandas as pd


def write_wav(path: Path, waveform: np.ndarray, sample_rate: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    clipped = np.clip(waveform, -1, 1)
    pcm = (clipped * 32767).astype(np.int16)
    with wave.open(str(path), "w") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(sample_rate)
        handle.writeframes(pcm.tobytes())


def crop_rows(speaker: str, video: str, n_crops: int, audio_status: str = "present", reason: str = "") -> list[dict]:
    rows = []
    for index in range(n_crops):
        crop = f"{index:05d}"
        rows.append(
            {
                "utterance_id": f"{speaker}/{video}/{crop}",
                "speaker_id": speaker,
                "video_id": video,
                "crop_id": crop,
                "protocol_exclude_reason": reason,
                "audio_status": audio_status,
                "sha256": f"{speaker}-{video}-{crop}",
                "duration_meta_sec": 5.0,
                "duration_audio_sec": 5.0 if audio_status == "present" else "",
                "file_size": 1000 + index if audio_status == "present" else "",
            }
        )
    return rows


def speaker_block(speaker: str, n_videos: int = 4, n_crops: int = 3, audio_status: str = "present") -> list[dict]:
    rows = []
    for video_index in range(n_videos):
        rows.extend(crop_rows(speaker, f"{speaker}-v{video_index}", n_crops, audio_status=audio_status))
    return rows


def small_protocol(**overrides) -> dict:
    config = {
        "min_enroll_videos": 2,
        "min_enroll_utts": 4,
        "min_test_videos": 1,
        "min_test_utts": 2,
        "split_seed": 0,
        "speaker_partition_seed": 0,
        "enrollment_pool_size": 4,
        "enrollment_seeds": [0, 1],
        "n_dev_speakers": 2,
        "n_final_speakers": 2,
    }
    config.update(overrides)
    return config


def frame_from(rows: list[dict]) -> pd.DataFrame:
    return pd.DataFrame(rows)
