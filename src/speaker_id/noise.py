"""Controlled additive noise for test recordings.

The speech level is the RMS of frames within 30 dB of the peak. The noise
level is the RMS of the aligned noise segment. SNR is
``20 log10(speech_rms / noise_rms)``. Enrollment audio is never mixed.

MUSAN was used while training both candidate encoders, so a MUSAN test would
be a familiar noise family. The corpus path is configurable and is left empty
until a held-out corpus is chosen.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from speaker_id.audio import active_rms, rms


def align_noise(noise: np.ndarray, n_samples: int, rng: np.random.Generator) -> tuple[np.ndarray, int]:
    """Return an aligned noise segment and the start index before any looping."""
    noise = np.asarray(noise, dtype=np.float64)
    if noise.size == 0:
        raise ValueError("Noise segment is empty")
    start = 0
    if noise.size < n_samples:
        repeats = int(np.ceil(n_samples / noise.size))
        noise = np.tile(noise, repeats)
    if noise.size > n_samples:
        start = int(rng.integers(0, noise.size - n_samples + 1))
        noise = noise[start : start + n_samples]
    else:
        noise = noise[:n_samples]
    return noise, start


def add_aligned_noise(speech: np.ndarray, aligned_noise: np.ndarray, snr_db: float, sample_rate: int) -> np.ndarray:
    """Mix a noise segment that has already been cropped or looped to length."""
    speech = np.asarray(speech, dtype=np.float64)
    aligned = np.asarray(aligned_noise, dtype=np.float64)
    if aligned.shape != speech.shape:
        raise ValueError("Aligned noise and speech have different lengths")
    speech_level = active_rms(speech, sample_rate)
    noise_level = rms(aligned)
    if speech_level < 1e-8:
        raise ValueError("Speech level is zero")
    if noise_level < 1e-12:
        raise ValueError("Noise level is zero")
    scale = speech_level / (noise_level * (10 ** (snr_db / 20.0)))
    return (speech + scale * aligned).astype(np.float32)


def mix_at_snr(
    speech: np.ndarray,
    noise: np.ndarray,
    snr_db: float,
    rng: np.random.Generator,
    sample_rate: int,
) -> np.ndarray:
    speech = np.asarray(speech, dtype=np.float64)
    aligned, _start = align_noise(noise, speech.size, rng)
    speech_level = active_rms(speech, sample_rate)
    noise_level = rms(aligned)
    if speech_level < 1e-8:
        raise ValueError("Speech level is zero")
    if noise_level < 1e-12:
        raise ValueError("Noise level is zero")
    scale = speech_level / (noise_level * (10 ** (snr_db / 20.0)))
    mixture = speech + scale * aligned
    return mixture.astype(np.float32)


def measure_snr_db(speech: np.ndarray, mixture: np.ndarray, sample_rate: int) -> float:
    residual = np.asarray(mixture, dtype=np.float64) - np.asarray(speech, dtype=np.float64)
    speech_level = active_rms(speech, sample_rate)
    noise_level = rms(residual)
    if speech_level < 1e-12 or noise_level < 1e-12:
        raise ValueError("Cannot measure SNR of a silent signal")
    return float(20.0 * np.log10(speech_level / noise_level))


def list_noise_files(noise_root: Path) -> list[Path]:
    if not noise_root.exists():
        return []
    files = []
    for pattern in ("*.wav", "*.flac", "*.WAV", "*.FLAC"):
        files.extend(noise_root.rglob(pattern))
    return sorted(path for path in files if path.is_file())


def paired_segment(noise: np.ndarray, n_samples: int, rng: np.random.Generator) -> tuple[np.ndarray, int]:
    """Crop or wrap one segment. The start does not depend on SNR."""
    noise = np.asarray(noise, dtype=np.float64)
    if noise.size == 0:
        raise ValueError("Noise segment is empty")
    if n_samples <= 0:
        raise ValueError("Speech length is empty")
    start = int(rng.integers(0, noise.size))
    if noise.size >= n_samples and start + n_samples <= noise.size:
        return noise[start : start + n_samples].copy(), start
    indices = (start + np.arange(n_samples)) % noise.size
    return noise[indices].copy(), start


def parse_noise_path(path: Path) -> tuple[str, str]:
    """DEMAND files are ``environment/chXX.wav``. Channels of one environment are one event."""
    channel = path.stem
    environment = path.parent.name
    return environment, channel


PROTOCOL_CHANNEL = "ch01"


def noise_manifest_rows(noise_root: Path) -> list[dict]:
    """Inventory a noise tree. Every environment in this copy is development-exposed."""
    from speaker_id.audio import sha256_file

    rows = []
    for path in list_noise_files(noise_root):
        environment, channel = parse_noise_path(path)
        rows.append(
            {
                "environment": environment,
                "channel": channel,
                "path": str(path),
                "sha256": sha256_file(path),
                "n_bytes": int(path.stat().st_size),
                "partition": "development_exposed",
                "protocol_use": "mono_protocol" if channel == PROTOCOL_CHANNEL else "same_event_not_used",
            }
        )
    return rows


def protocol_noise_rows(rows: list[dict]) -> list[dict]:
    """The mono protocol uses one channel of each environment."""
    chosen = [row for row in rows if row["channel"] == PROTOCOL_CHANNEL and row["protocol_use"] == "mono_protocol"]
    if not chosen:
        raise FileNotFoundError(f"No {PROTOCOL_CHANNEL} recordings are available for the mono noise protocol")
    environments = [row["environment"] for row in chosen]
    if len(environments) != len(set(environments)):
        raise ValueError("More than one protocol-channel file belongs to the same environment")
    return sorted(chosen, key=lambda row: row["environment"])


def manifest_content_hash(rows: list[dict]) -> str:
    import hashlib

    digest = hashlib.sha256()
    for row in sorted(rows, key=lambda item: (item["environment"], item["channel"], item["sha256"])):
        digest.update(row["environment"].encode("utf-8"))
        digest.update(row["channel"].encode("utf-8"))
        digest.update(row["sha256"].encode("utf-8"))
    return digest.hexdigest()
