"""YAML configuration loading and path resolution."""

from __future__ import annotations

import os
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]


class FinalEvaluationLocked(RuntimeError):
    """Raised when a command would score the reserved final speakers."""


def project_root() -> Path:
    return PROJECT_ROOT


def resolve_path(value: str | Path, root: Path | None = None) -> Path:
    path = Path(value)
    if path.is_absolute():
        return path
    return (root or PROJECT_ROOT) / path


def load_config(path: str | Path) -> dict:
    """Load a YAML config, following ``paths`` and ``protocol`` references."""
    config_path = resolve_path(path)
    with config_path.open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle) or {}
    if isinstance(config.get("paths"), str):
        with resolve_path(config["paths"]).open("r", encoding="utf-8") as handle:
            config["paths"] = yaml.safe_load(handle) or {}
    if isinstance(config.get("protocol"), str):
        config["protocol"] = load_config(config["protocol"])
    _apply_environment(config)
    config["_config_path"] = str(config_path.relative_to(PROJECT_ROOT)) if config_path.is_relative_to(PROJECT_ROOT) else str(config_path)
    return config


def _apply_environment(config: dict) -> None:
    paths = config.get("paths")
    if not isinstance(paths, dict):
        return
    if os.environ.get("VOX1_METADATA_ROOT"):
        paths["metadata_root"] = os.environ["VOX1_METADATA_ROOT"]
    if os.environ.get("VOX1_AUDIO_ROOT"):
        paths["audio_root"] = os.environ["VOX1_AUDIO_ROOT"]
    if os.environ.get("NOISE_ROOT"):
        paths["noise_root"] = os.environ["NOISE_ROOT"]


def protocol_config(config: dict) -> dict:
    """Return the protocol mapping whether this file is the protocol or a pilot."""
    nested = config.get("protocol")
    if isinstance(nested, dict) and "speaker_partition_seed" in nested:
        return nested
    return config


def paths_of(config: dict) -> dict:
    if isinstance(config.get("paths"), dict):
        return config["paths"]
    nested = config.get("protocol")
    if isinstance(nested, dict) and isinstance(nested.get("paths"), dict):
        return nested["paths"]
    raise KeyError("Config is missing a paths mapping")


def require_dev_partition(config: dict) -> None:
    partition = config.get("partition", "dev")
    if partition == "final" and not config.get("allow_final_eval", False):
        raise FinalEvaluationLocked(
            "Refusing partition 'final'. Those speakers are reserved for the "
            "later fixed protocol. Set allow_final_eval: true only when that "
            "protocol is intentionally being run."
        )
    if partition not in {"dev", "final"}:
        raise ValueError(f"Unsupported partition: {partition}")


def dump_config(config: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    serializable = {key: value for key, value in config.items() if not key.startswith("_")}
    with path.open("w", encoding="utf-8") as handle:
        yaml.safe_dump(serializable, handle, sort_keys=False)
