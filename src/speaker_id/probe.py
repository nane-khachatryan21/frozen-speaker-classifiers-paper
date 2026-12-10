"""Development-only feasibility probe for one frozen self-supervised speaker checkpoint.

The probe does not score the identification task and does not add the checkpoint
to the retained encoder list.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from speaker_id.config import load_config, project_root, resolve_path


def run_probe(config_path: str) -> None:
    config = load_config(config_path)
    output = resolve_path(config["output_dir"], project_root())
    output.mkdir(parents=True, exist_ok=True)
    report = {
        "hf_id": config.get("hf_id", ""),
        "documented_training": config.get("documented_training", ""),
        "fallback_encoders": list(config.get("fallback_encoders", ["ecapa_vox2", "ecapa2"])),
        "status": "not_run",
        "used_for_scoring": False,
    }
    try:
        from huggingface_hub import model_info

        info = model_info(config["hf_id"])
        report["revision"] = info.sha
        report["card_last_modified"] = str(getattr(info, "last_modified", ""))
    except Exception as exc:
        report["status"] = "infeasible"
        report["reason"] = f"Checkpoint metadata was not available: {type(exc).__name__}: {exc}"
        report["retained_encoders"] = report["fallback_encoders"]
        (output / "encoder_probe.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"probe infeasible: {report['reason']}", flush=True)
        return
    try:
        import torch
        from transformers import AutoFeatureExtractor, AutoModel

        extractor = AutoFeatureExtractor.from_pretrained(config["hf_id"])
        model = AutoModel.from_pretrained(config["hf_id"])
        model.eval()
        seconds = float(config.get("synthetic_seconds", 2.0))
        sample_rate = int(config.get("sample_rate", 16000))
        trials = int(config.get("max_trials", 4))
        started = time.perf_counter()
        peak = 0
        for _ in range(trials):
            waveform = np.zeros(int(seconds * sample_rate), dtype=np.float32)
            features = extractor(waveform, sampling_rate=sample_rate, return_tensors="pt")
            with torch.no_grad():
                model(**features)
            if torch.cuda.is_available():
                peak = max(peak, int(torch.cuda.max_memory_allocated()))
        elapsed = time.perf_counter() - started
        import resource

        rss = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        report.update(
            {
                "status": "measured",
                "trials": trials,
                "seconds": elapsed,
                "crops_per_second": trials / elapsed if elapsed else None,
                "peak_rss_kb": rss,
                "peak_cuda_bytes": peak,
                "reason": "",
            }
        )
    except Exception as exc:
        report["status"] = "infeasible"
        report["reason"] = f"The checkpoint did not complete a synthetic forward pass: {type(exc).__name__}: {exc}"
        report["retained_encoders"] = report["fallback_encoders"]
    n_crops = int(config.get("estimated_development_crops", 2822))
    n_conditions = int(config.get("estimated_conditions", 10))
    rate = report.get("crops_per_second") or 0
    report["estimated_embedding_hours"] = None if not rate else (n_crops * n_conditions / rate) / 3600.0
    report["scoring_encoders_unchanged"] = report["fallback_encoders"]
    (output / "encoder_probe.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"probe {report['status']}: {output / 'encoder_probe.json'}", flush=True)
