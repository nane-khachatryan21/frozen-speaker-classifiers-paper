"""Cache raw encoder outputs for clean and noisy waveforms.

The cache key identifies the checkpoint, the source-audio hash, the crop, the
full-utterance preprocessing, and the noise condition. Classifier fitting
L2-normalizes these raw vectors later, so every classifier reuses one cache.
"""

from __future__ import annotations

import hashlib
import json
import time
from functools import lru_cache
from pathlib import Path

import numpy as np

from speaker_id.audio import crop_from_start, load_audio
from speaker_id.encoders import FrozenEncoder
from speaker_id.noise import add_aligned_noise, align_noise, paired_segment
from speaker_id.rngutil import make_rng

PREPROCESS = {
    "sample_rate": 16000,
    "channels": "mono_mean",
    "crop": "full_utterance",
    "vad": False,
    "stored_normalization": "raw_encoder_output",
}


def preprocess_spec(crop_seconds: float | None) -> dict:
    """Full-utterance preprocessing stays distinct from the fixed 2 s crop."""
    if crop_seconds is None:
        return dict(PREPROCESS)
    return {
        "sample_rate": 16000,
        "channels": "mono_mean",
        "crop": "from_start",
        "crop_seconds": float(crop_seconds),
        "crop_rule": "from_start",
        "vad": False,
        "stored_normalization": "raw_encoder_output",
    }


def preprocess_id(spec: dict | None = None) -> str:
    payload = json.dumps(spec or PREPROCESS, sort_keys=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:12]


def corpus_fingerprint(noise_files: list[Path]) -> str:
    digest = hashlib.sha256()
    for path in noise_files:
        digest.update(str(path).encode("utf-8"))
        digest.update(str(path.stat().st_size).encode("utf-8"))
    return digest.hexdigest()


def noise_condition_id(condition: dict, fingerprint: str) -> str:
    if condition["name"] == "clean":
        return "clean"
    return f"{condition['name']}_{int(condition['snr_db'])}db_active-rms_v1_{fingerprint[:8]}"


class EmbeddingCache:
    def __init__(self, root: Path, encoder: FrozenEncoder, noise_id: str):
        self.directory = (
            root
            / "embeddings"
            / encoder.name
            / f"{encoder.revision[:12]}_{encoder.weight_sha256[:8]}"
            / preprocess_id()
            / noise_id
        )
        self.directory.mkdir(parents=True, exist_ok=True)
        self.encoder = encoder
        self.noise_id = noise_id
        self.hits = 0
        self.misses = 0

    def _paths(self, speaker_id: str) -> tuple[Path, Path]:
        return self.directory / f"{speaker_id}.npz", self.directory / f"{speaker_id}.json"

    def get_speaker(self, speaker_id: str) -> dict[str, dict]:
        array_path, sidecar_path = self._paths(speaker_id)
        if not array_path.exists() or not sidecar_path.exists():
            return {}
        sidecar = json.loads(sidecar_path.read_text(encoding="utf-8"))
        if sidecar.get("weight_sha256") != self.encoder.weight_sha256 or sidecar.get("noise_id") != self.noise_id:
            return {}
        stored = np.load(array_path, allow_pickle=False)
        found = {}
        for index, utterance_id in enumerate(stored["utterance_id"].tolist()):
            found[str(utterance_id)] = {
                "embedding": np.asarray(stored["embedding"][index], dtype=np.float32).copy(),
                "sha256": str(stored["sha256"][index]),
                "noise_file": str(stored["noise_file"][index]),
                "noise_start": int(stored["noise_start"][index]),
            }
        return found

    def store_speaker(self, speaker_id: str, records: dict[str, dict]) -> None:
        ids = sorted(records)
        array_path, sidecar_path = self._paths(speaker_id)
        np.savez_compressed(
            array_path,
            utterance_id=np.array(ids),
            embedding=np.stack([records[item]["embedding"] for item in ids]).astype(np.float32),
            sha256=np.array([records[item]["sha256"] for item in ids]),
            noise_file=np.array([records[item].get("noise_file", "") for item in ids]),
            noise_start=np.array([int(records[item].get("noise_start", -1)) for item in ids]),
        )
        sidecar = {
            "encoder": self.encoder.name,
            "hf_id": self.encoder.spec["hf_id"],
            "revision": self.encoder.revision,
            "weight_sha256": self.encoder.weight_sha256,
            "preprocess": PREPROCESS,
            "noise_id": self.noise_id,
            "embedding_dim": int(self.encoder.spec["expected_dim"]),
            "n_utterances": len(ids),
        }
        sidecar_path.write_text(json.dumps(sidecar, indent=2), encoding="utf-8")


def _mixture(
    waveform: np.ndarray,
    noise_files: list[Path],
    condition: dict,
    noise_seed: int,
    utterance_id: str,
    sample_rate: int,
) -> tuple[np.ndarray, str, int]:
    if condition["name"] == "clean":
        return waveform, "", -1
    rng = make_rng(noise_seed, utterance_id, condition["name"], str(int(condition["snr_db"])))
    noise_path = noise_files[int(rng.integers(0, len(noise_files)))]
    noise = load_audio(noise_path, sample_rate)
    aligned, start = align_noise(noise, waveform.size, rng)
    mixed = add_aligned_noise(waveform, aligned, float(condition["snr_db"]), sample_rate)
    return mixed, str(noise_path), int(start)


def extract_embeddings(
    jobs: list[dict],
    encoder: FrozenEncoder,
    cache_root: Path,
    noise_id: str,
    condition: dict,
    noise_files: list[Path],
    noise_seed: int,
    sample_rate: int,
) -> tuple[dict[str, np.ndarray], dict]:
    """Embed each job, reusing cached vectors whose source hash still matches.

    ``jobs`` contains utterance_id, speaker_id, audio_path, and sha256.
    Noise is applied to a copy of the waveform and is not written to disk.
    """
    cache = EmbeddingCache(cache_root, encoder, noise_id)
    by_speaker: dict[str, list[dict]] = {}
    for job in jobs:
        by_speaker.setdefault(job["speaker_id"], []).append(job)
    vectors: dict[str, np.ndarray] = {}
    started = time.perf_counter()
    for speaker_index, (speaker_id, speaker_jobs) in enumerate(sorted(by_speaker.items()), start=1):
        cached = cache.get_speaker(speaker_id)
        updated = dict(cached)
        changed = False
        for job in speaker_jobs:
            utterance_id = job["utterance_id"]
            current = cached.get(utterance_id)
            if current is not None and current["sha256"] == job["sha256"] and current["embedding"].shape == (encoder.spec["expected_dim"],):
                vectors[utterance_id] = current["embedding"]
                cache.hits += 1
                continue
            waveform = load_audio(Path(job["audio_path"]), sample_rate)
            mixed, noise_file, noise_start = _mixture(waveform, noise_files, condition, noise_seed, utterance_id, sample_rate)
            embedding = encoder.embed(mixed)
            record = {
                "embedding": embedding,
                "sha256": job["sha256"],
                "noise_file": noise_file,
                "noise_start": noise_start,
            }
            updated[utterance_id] = record
            vectors[utterance_id] = embedding
            changed = True
            cache.misses += 1
        if changed:
            cache.store_speaker(speaker_id, updated)
        print(f"embed {encoder.name} {noise_id}: speaker {speaker_index}/{len(by_speaker)}", flush=True)
    elapsed = time.perf_counter() - started
    timing = {
        "encoder": encoder.name,
        "noise_id": noise_id,
        "n_utterances": len(jobs),
        "cache_hits": cache.hits,
        "cache_misses": cache.misses,
        "seconds": elapsed,
    }
    return vectors, timing


def cache_noise_id(
    noise_seed: int,
    snr_db: float | None,
    content_hash: str,
    channel: str = "ch01",
    pool: str | None = None,
) -> str:
    """Directory identity for one noise realization family.

    ``content_hash`` is the hash of the protocol-channel file contents.
    A different seed, SNR, channel, file content, or named pool cannot hit
    this directory. The full DEMAND pool keeps the historical id. Clean audio
    does not use the hash.
    """
    if snr_db is None:
        return "clean"
    body = f"paired_s{int(noise_seed)}_snr{int(snr_db)}_{channel}_{content_hash[:12]}"
    if pool and pool != "demand_all":
        return f"{pool}_{body}"
    return body


def _identity_matches(stored: dict, expected: dict) -> bool:
    keys = ("sha256", "noise_sha256", "noise_start", "noise_length", "snr_db", "noise_seed", "preprocess_id")
    return all(str(stored.get(key, "")) == str(expected.get(key, "")) for key in keys)


class EmbeddingCacheV2:
    """Corrected cache. Historical ``embeddings/<encoder>/`` directories are not read."""

    def __init__(self, root: Path, encoder: FrozenEncoder, noise_id: str, spec: dict):
        self.directory = (
            root
            / "embeddings"
            / "v2"
            / encoder.name
            / f"{encoder.revision[:12]}_{encoder.weight_sha256[:8]}"
            / preprocess_id(spec)
            / noise_id
        )
        self.directory.mkdir(parents=True, exist_ok=True)
        self.encoder = encoder
        self.noise_id = noise_id
        self.spec = spec
        self.hits = 0
        self.misses = 0

    def _paths(self, speaker_id: str) -> tuple[Path, Path]:
        return self.directory / f"{speaker_id}.npz", self.directory / f"{speaker_id}.json"

    def get_speaker(self, speaker_id: str) -> dict[str, dict]:
        array_path, sidecar_path = self._paths(speaker_id)
        if not array_path.exists() or not sidecar_path.exists():
            return {}
        sidecar = json.loads(sidecar_path.read_text(encoding="utf-8"))
        if sidecar.get("cache_version") != "v2" or sidecar.get("weight_sha256") != self.encoder.weight_sha256:
            return {}
        if sidecar.get("noise_id") != self.noise_id or sidecar.get("preprocess_id") != preprocess_id(self.spec):
            return {}
        stored = np.load(array_path, allow_pickle=False)
        found = {}
        for index, utterance_id in enumerate(stored["utterance_id"].tolist()):
            found[str(utterance_id)] = {
                "embedding": np.asarray(stored["embedding"][index], dtype=np.float32).copy(),
                "sha256": str(stored["sha256"][index]),
                "noise_sha256": str(stored["noise_sha256"][index]),
                "noise_start": int(stored["noise_start"][index]),
                "noise_length": int(stored["noise_length"][index]),
                "snr_db": str(stored["snr_db"][index]),
                "noise_seed": str(stored["noise_seed"][index]),
                "preprocess_id": str(stored["preprocess_id"][index]),
                "noise_file": str(stored["noise_file"][index]),
                "noise_environment": str(stored["noise_environment"][index]),
                "noise_channel": str(stored["noise_channel"][index]),
                "measured_snr_db": float(stored["measured_snr_db"][index]),
            }
        return found

    def store_speaker(self, speaker_id: str, records: dict[str, dict]) -> None:
        ids = sorted(records)
        array_path, sidecar_path = self._paths(speaker_id)

        def column(name: str, default=""):
            return np.array([records[item].get(name, default) for item in ids])

        np.savez_compressed(
            array_path,
            utterance_id=np.array(ids),
            embedding=np.stack([records[item]["embedding"] for item in ids]).astype(np.float32),
            sha256=column("sha256"),
            noise_sha256=column("noise_sha256"),
            noise_start=np.array([int(records[item].get("noise_start", -1)) for item in ids]),
            noise_length=np.array([int(records[item].get("noise_length", 0)) for item in ids]),
            snr_db=column("snr_db"),
            noise_seed=column("noise_seed"),
            preprocess_id=column("preprocess_id"),
            noise_file=column("noise_file"),
            noise_environment=column("noise_environment"),
            noise_channel=column("noise_channel"),
            measured_snr_db=np.array([float(records[item].get("measured_snr_db", -1)) for item in ids]),
        )
        sidecar = {
            "cache_version": "v2",
            "encoder": self.encoder.name,
            "revision": self.encoder.revision,
            "weight_sha256": self.encoder.weight_sha256,
            "preprocess": self.spec,
            "preprocess_id": preprocess_id(self.spec),
            "noise_id": self.noise_id,
            "embedding_dim": int(self.encoder.spec["expected_dim"]),
            "n_utterances": len(ids),
        }
        sidecar_path.write_text(json.dumps(sidecar, indent=2), encoding="utf-8")


@lru_cache(maxsize=24)
def _load_noise(path: str, sample_rate: int, content_hash: str) -> np.ndarray:
    return load_audio(Path(path), sample_rate)


def realize_paired(protocol_rows: list[dict], noise_seed: int, utterance_id: str, n_samples: int, sample_rate: int):
    """Pick one protocol-channel recording and segment. SNR is not an input."""
    if not protocol_rows:
        raise FileNotFoundError("The paired noise protocol has no recordings")
    rng = make_rng(int(noise_seed), utterance_id, "paired_ch01")
    row = protocol_rows[int(rng.integers(0, len(protocol_rows)))]
    noise = _load_noise(str(row["path"]), sample_rate, row["sha256"])
    segment, start = paired_segment(noise, n_samples, rng)
    return row, segment, start


def extract_embeddings_v2(
    jobs: list[dict],
    encoder: FrozenEncoder,
    cache_root: Path,
    spec: dict,
    noise_id: str,
    protocol_rows: list[dict],
    snr_db: float | None,
    noise_seed: int,
    sample_rate: int,
    measure_snr: bool = False,
) -> tuple[dict[str, np.ndarray], dict, list[dict]]:
    """Embed cropped waveforms. Cache hits must match the noise realization."""
    from speaker_id.noise import add_aligned_noise, measure_snr_db

    cache = EmbeddingCacheV2(cache_root, encoder, noise_id, spec)
    prepared = preprocess_id(spec)
    by_speaker: dict[str, list[dict]] = {}
    for job in jobs:
        by_speaker.setdefault(job["speaker_id"], []).append(job)
    vectors: dict[str, np.ndarray] = {}
    checks: list[dict] = []
    started = time.perf_counter()
    for speaker_index, (speaker_id, speaker_jobs) in enumerate(sorted(by_speaker.items()), start=1):
        cached = cache.get_speaker(speaker_id)
        updated = dict(cached)
        changed = False
        for job in speaker_jobs:
            waveform = load_audio(Path(job["audio_path"]), sample_rate)
            if spec.get("crop") == "from_start":
                waveform = crop_from_start(waveform, sample_rate, float(spec["crop_seconds"]))
            expected = {
                "sha256": job["sha256"],
                "noise_sha256": "",
                "noise_start": -1,
                "noise_length": int(waveform.size),
                "snr_db": "" if snr_db is None else str(int(snr_db)),
                "noise_seed": "" if snr_db is None else str(int(noise_seed)),
                "preprocess_id": prepared,
            }
            row = None
            segment = None
            start = -1
            if snr_db is not None:
                row, segment, start = realize_paired(protocol_rows, noise_seed, job["utterance_id"], waveform.size, sample_rate)
                expected["noise_sha256"] = row["sha256"]
                expected["noise_start"] = int(start)
                expected["noise_length"] = int(segment.size)
            current = cached.get(job["utterance_id"])
            if current is not None and _identity_matches(current, expected) and current["embedding"].shape == (encoder.spec["expected_dim"],):
                vectors[job["utterance_id"]] = current["embedding"]
                cache.hits += 1
                if measure_snr:
                    measured = current.get("measured_snr_db", -1.0)
                    if measured == -1.0:
                        mixed = add_aligned_noise(waveform, segment, float(snr_db), sample_rate)
                        measured = measure_snr_db(waveform, mixed, sample_rate)
                    checks.append(
                        {
                            "utterance_id": job["utterance_id"],
                            "encoder": encoder.name,
                            "snr_db": expected["snr_db"],
                            "measured_snr_db": measured,
                            "noise_environment": current["noise_environment"],
                            "noise_channel": current["noise_channel"],
                            "noise_start": current["noise_start"],
                            "from_cache": True,
                        }
                    )
                continue
            measured = -1.0
            if snr_db is None:
                mixed = waveform
                noise_file = ""
                environment = ""
                channel = ""
                noise_sha = ""
            else:
                mixed = add_aligned_noise(waveform, segment, float(snr_db), sample_rate)
                noise_file = row["path"]
                environment = row["environment"]
                channel = row["channel"]
                noise_sha = row["sha256"]
                if measure_snr:
                    measured = measure_snr_db(waveform, mixed, sample_rate)
                    checks.append(
                        {
                            "utterance_id": job["utterance_id"],
                            "encoder": encoder.name,
                            "snr_db": str(int(snr_db)),
                            "measured_snr_db": measured,
                            "noise_environment": environment,
                            "noise_channel": channel,
                            "noise_start": int(start),
                            "noise_sha256": noise_sha,
                            "from_cache": False,
                        }
                    )
            embedding = encoder.embed(mixed)
            updated[job["utterance_id"]] = {
                "embedding": embedding,
                "sha256": job["sha256"],
                "noise_sha256": noise_sha,
                "noise_start": int(start),
                "noise_length": int(waveform.size if snr_db is None else segment.size),
                "snr_db": expected["snr_db"],
                "noise_seed": expected["noise_seed"],
                "preprocess_id": prepared,
                "noise_file": noise_file,
                "noise_environment": environment,
                "noise_channel": channel,
                "measured_snr_db": measured,
            }
            vectors[job["utterance_id"]] = embedding
            changed = True
            cache.misses += 1
        if changed:
            cache.store_speaker(speaker_id, updated)
        print(f"embed {encoder.name} {noise_id}: speaker {speaker_index}/{len(by_speaker)}", flush=True)
    elapsed = time.perf_counter() - started
    timing = {
        "encoder": encoder.name,
        "noise_id": noise_id,
        "n_utterances": len(jobs),
        "cache_hits": cache.hits,
        "cache_misses": cache.misses,
        "seconds": elapsed,
        "preprocess_id": prepared,
    }
    return vectors, timing, checks
