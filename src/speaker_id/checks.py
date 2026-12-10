"""Synthetic pipeline checks. Their outputs are not speaker-identification evidence."""

from __future__ import annotations

import json
from pathlib import Path
from urllib.request import urlopen

import numpy as np

from speaker_id.config import load_config, paths_of, project_root, resolve_path
from speaker_id.encoders import ENCODERS, FrozenEncoder
from speaker_id.environment import write_environment
from speaker_id.noise import measure_snr_db, mix_at_snr

METADATA_URLS = {
    "vox1_meta.csv": [
        "https://www.robots.ox.ac.uk/~vgg/data/voxceleb/meta/vox1_meta.csv",
        "https://openslr.magicdatatech.com/resources/49/vox1_meta.csv",
    ],
    "vox2_meta.csv": [
        "https://www.robots.ox.ac.uk/~vgg/data/voxceleb/meta/vox2_meta.csv",
        "https://openslr.magicdatatech.com/resources/49/vox2_meta.csv",
    ],
    "voxceleb1_duplicates_official.txt": [
        "https://www.robots.ox.ac.uk/~vgg/data/voxceleb/duplicates.txt",
    ],
}


def run_noise_check(output_dir: Path | None = None) -> dict:
    sample_rate = 16000
    time = np.arange(sample_rate, dtype=np.float64) / sample_rate
    sine = np.sin(2 * np.pi * 440 * time).astype(np.float32)
    speech = np.concatenate([np.zeros(sample_rate, dtype=np.float32), sine])
    noise = np.random.default_rng(0).normal(0.0, 1.0, size=speech.size * 2).astype(np.float32)
    mixture = mix_at_snr(speech, noise, 10.0, np.random.default_rng(1), sample_rate)
    measured = measure_snr_db(speech, mixture, sample_rate)
    payload = {
        "synthetic": True,
        "research_evidence": False,
        "description": "White noise mixed with a sine that has an equal-length silence prefix. This checks the SNR arithmetic only.",
        "target_snr_db": 10.0,
        "measured_snr_db": measured,
        "absolute_error_db": abs(measured - 10.0),
        "passed": abs(measured - 10.0) < 0.5,
    }
    destination = output_dir or (project_root() / "results" / "synthetic")
    destination.mkdir(parents=True, exist_ok=True)
    (destination / "noise_snr_check.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    if not payload["passed"]:
        raise RuntimeError(f"Synthetic SNR check failed: measured {measured:.3f} dB")
    print(f"synthetic SNR check passed ({measured:.3f} dB)", flush=True)
    return payload


def run_encoder_contract(config_path: str) -> list[dict]:
    config = load_config(config_path)
    root = project_root()
    output = resolve_path(config["output_dir"], root)
    output.mkdir(parents=True, exist_ok=True)
    sample_rate = int(config.get("target_sample_rate", 16000))
    seconds = float(config.get("probe_seconds", 2.0))
    time = np.arange(int(seconds * sample_rate)) / sample_rate
    tone = (0.1 * np.sin(2 * np.pi * 220 * time)).astype(np.float32)
    cache_root = resolve_path(paths_of(config)["cache_root"], root)
    records = []
    for name in config["encoders"]:
        encoder = FrozenEncoder(name, cache_root)
        try:
            encoder.load()
            vector = encoder.embed(tone)
            record = encoder.record(
                "ok",
                "Synthetic tone only. This checks the checkpoint interface, not speaker identification.",
                synthetic=True,
            ).__dict__
            record["vector_norm"] = float(np.linalg.norm(vector))
            record["expected_dim"] = ENCODERS[name]["expected_dim"]
            record["research_evidence"] = False
        except Exception as exc:
            record = {
                "name": name,
                "hf_id": ENCODERS[name]["hf_id"],
                "status": "error",
                "detail": f"{type(exc).__name__}: {exc}",
                "synthetic": True,
                "research_evidence": False,
            }
            print(f"{name} contract check failed: {exc}", flush=True)
        records.append(record)
    (output / "contract.json").write_text(json.dumps(records, indent=2), encoding="utf-8")
    (output / "README.md").write_text(
        "# Synthetic encoder contract\n\n"
        "These files check that a checkpoint loads and returns a finite embedding "
        "for a generated tone. They are not speaker-identification results.\n",
        encoding="utf-8",
    )
    write_environment(output / "environment.json", {"synthetic": True, "stage": "encoder_contract"})
    failures = [record for record in records if record.get("status") != "ok"]
    if failures:
        raise RuntimeError(f"{len(failures)} encoder contract check(s) failed. See {output / 'contract.json'}")
    print(f"wrote {output / 'contract.json'}", flush=True)
    return records


def fetch_public_metadata(references_dir: Path | None = None) -> dict:
    destination = references_dir or (project_root() / "references")
    destination.mkdir(parents=True, exist_ok=True)
    status = {}
    for filename, urls in METADATA_URLS.items():
        errors = []
        saved = None
        for url in urls:
            try:
                with urlopen(url, timeout=60) as response:
                    payload = response.read()
                (destination / filename).write_bytes(payload)
                saved = {"ok": True, "bytes": len(payload), "url": url}
                if errors:
                    saved["note"] = "The Oxford URL did not respond. This copy is the next public mirror that did. " + " ".join(errors)
                print(f"downloaded {filename} ({len(payload)} bytes) from {url}", flush=True)
                break
            except Exception as exc:
                message = f"{url}: {type(exc).__name__}: {exc}"
                errors.append(message)
                print(f"could not download {filename} from {url}: {exc}", flush=True)
        status[filename] = saved or {
            "ok": False,
            "url": urls[0],
            "error": " | ".join(errors),
        }
    (destination / "fetch_status.json").write_text(json.dumps(status, indent=2), encoding="utf-8")
    return status
