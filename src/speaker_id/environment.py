"""Versions recorded next to a result directory."""

from __future__ import annotations

import importlib
import json
import os
import platform
from pathlib import Path

from speaker_id import __version__

THREAD_ENVIRONMENT = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
)


def runtime_threads() -> dict:
    """Thread settings visible inside this process.

    Library prefixes are omitted so a result directory does not store local paths.
    """
    payload = {
        "environment": {name: os.environ.get(name) for name in THREAD_ENVIRONMENT},
        "torch_num_threads": None,
        "torch_num_interop_threads": None,
        "threadpoolctl": [],
    }
    try:
        import torch

        payload["torch_num_threads"] = int(torch.get_num_threads())
        payload["torch_num_interop_threads"] = int(torch.get_num_interop_threads())
    except Exception as exc:
        payload["torch_num_threads"] = f"unavailable ({type(exc).__name__})"
    try:
        import threadpoolctl

        payload["threadpoolctl"] = [
            {
                "user_api": row.get("user_api"),
                "internal_api": row.get("internal_api"),
                "num_threads": row.get("num_threads"),
            }
            for row in threadpoolctl.threadpool_info()
        ]
    except Exception as exc:
        payload["threadpoolctl"] = [{"error": type(exc).__name__}]
    return payload


def collect_environment(extra: dict | None = None) -> dict:
    versions = {}
    modules = {
        "numpy": "numpy",
        "scipy": "scipy",
        "pandas": "pandas",
        "sklearn": "sklearn",
        "matplotlib": "matplotlib",
        "pyyaml": "yaml",
        "soundfile": "soundfile",
        "torch": "torch",
        "torchaudio": "torchaudio",
        "speechbrain": "speechbrain",
        "huggingface_hub": "huggingface_hub",
    }
    for label, module_name in modules.items():
        try:
            module = importlib.import_module(module_name)
            versions[label] = getattr(module, "__version__", "unknown")
        except Exception as exc:
            versions[label] = f"unavailable ({type(exc).__name__})"
    payload = {
        "package_version": __version__,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "versions": versions,
        "runtime_threads": runtime_threads(),
    }
    if extra:
        payload.update(extra)
    return payload


def write_environment(path: Path, extra: dict | None = None) -> dict:
    payload = collect_environment(extra)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload
