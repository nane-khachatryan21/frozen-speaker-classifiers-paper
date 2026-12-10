"""Versions recorded next to a result directory."""

from __future__ import annotations

import importlib
import json
import platform
from pathlib import Path

from speaker_id import __version__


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
    }
    if extra:
        payload.update(extra)
    return payload


def write_environment(path: Path, extra: dict | None = None) -> dict:
    payload = collect_environment(extra)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload
