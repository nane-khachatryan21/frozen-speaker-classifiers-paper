"""Waveform loading, resampling, and energy measurements.

Decoding uses soundfile so the pipeline does not depend on a TorchAudio
backend. Resampling uses scipy so the same function runs in the unit tests.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

TARGET_SAMPLE_RATE = 16000


def sha256_file(path: Path, chunk_size: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            block = handle.read(chunk_size)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def resample_audio(waveform: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    waveform = np.asarray(waveform, dtype=np.float32)
    if orig_sr == target_sr:
        return waveform
    if orig_sr <= 0 or target_sr <= 0:
        raise ValueError(f"Invalid sample rates: {orig_sr} -> {target_sr}")
    factor = np.gcd(int(orig_sr), int(target_sr))
    converted = resample_poly(waveform.astype(np.float64), target_sr // factor, orig_sr // factor)
    return converted.astype(np.float32)


def probe_audio(path: Path) -> dict:
    try:
        info = sf.info(str(path))
    except Exception as exc:  # soundfile raises several backend-specific errors
        return {"audio_status": "unreadable", "error": str(exc)}
    if info.frames <= 0 or info.samplerate <= 0:
        return {"audio_status": "unreadable", "error": "empty audio"}
    return {
        "audio_status": "present",
        "duration_audio_sec": float(info.frames) / float(info.samplerate),
        "sample_rate": int(info.samplerate),
        "n_channels": int(info.channels),
        "file_size": int(path.stat().st_size),
        "error": "",
    }


def crop_from_start(waveform: np.ndarray, sample_rate: int, seconds: float) -> np.ndarray:
    """Keep the first ``seconds`` of a waveform. Shorter audio is an error."""
    needed = int(round(float(seconds) * int(sample_rate)))
    if needed <= 0:
        raise ValueError(f"Crop length must be positive, got {seconds}")
    waveform = np.asarray(waveform, dtype=np.float32)
    if waveform.size < needed:
        raise ValueError(
            f"Audio is {waveform.size / sample_rate:.3f}s, shorter than the {float(seconds):.3f}s crop"
        )
    return waveform[:needed].copy()


def load_audio(path: Path, target_sr: int = TARGET_SAMPLE_RATE) -> np.ndarray:
    """Load one recording as mono float32 at ``target_sr``."""
    data, sample_rate = sf.read(str(path), always_2d=True, dtype="float32")
    waveform = data.mean(axis=1)
    waveform = resample_audio(waveform, int(sample_rate), int(target_sr))
    if waveform.size == 0 or float(np.max(np.abs(waveform))) < 1e-8:
        raise ValueError(f"Silent or empty audio: {path}")
    return waveform


def active_rms(waveform: np.ndarray, sample_rate: int, frame_sec: float = 0.02, threshold_db: float = 30.0) -> float:
    """RMS of frames within ``threshold_db`` of the peak absolute amplitude.

    The frame gate keeps long leading or trailing silences from lowering the
    speech level used in the SNR definition. A full-scale sine has no silence,
    so every frame is included.
    """
    samples = np.asarray(waveform, dtype=np.float64)
    if samples.size == 0:
        return 0.0
    frame = max(int(round(frame_sec * sample_rate)), 1)
    if samples.size < frame:
        return float(np.sqrt(np.mean(samples**2)))
    usable = samples[: (samples.size // frame) * frame]
    frames = usable.reshape(-1, frame)
    peak = float(np.max(np.abs(samples)))
    if peak < 1e-12:
        return 0.0
    keep = np.max(np.abs(frames), axis=1) >= peak * (10 ** (-threshold_db / 20.0))
    selected = frames[keep] if np.any(keep) else frames
    return float(np.sqrt(np.mean(selected**2)))


def rms(waveform: np.ndarray) -> float:
    samples = np.asarray(waveform, dtype=np.float64)
    if samples.size == 0:
        return 0.0
    return float(np.sqrt(np.mean(samples**2)))


def discover_audio_root(configured: Path) -> tuple[Path | None, str]:
    """Accept either ``id*/video/crop.wav`` or a nested ``wav/`` directory."""
    if not configured.exists():
        return None, "missing"
    if any(configured.glob("id*")):
        return configured, "direct"
    nested = configured / "wav"
    if nested.exists() and any(nested.glob("id*")):
        return nested, "nested_wav"
    return configured, "empty"


def relocate_audio_paths(utterances, configured_root: Path):
    """Resolve the VoxCeleb tree on the current machine by utterance ID."""
    root, state = discover_audio_root(configured_root)
    if state not in {"direct", "nested_wav"}:
        return utterances
    return utterances.assign(
        audio_path=utterances["utterance_id"].map(lambda value: str(root / f"{value}.wav"))
    )
