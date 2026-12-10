"""Imported classifier settings.

Development selection writes the file. A later run, including final
evaluation, loads it and does not search again.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

from speaker_id.config import FinalEvaluationLocked


def refuse_final_retune(config: dict) -> None:
    """Final speakers are scored only with settings chosen on development data."""
    if config.get("partition", "dev") != "final":
        return
    if not config.get("allow_final_eval", False):
        raise FinalEvaluationLocked(
            "Refusing partition 'final'. Those speakers are reserved for the "
            "later fixed protocol. Set allow_final_eval: true only when that "
            "protocol is intentionally being run."
        )
    if not config.get("frozen_settings_path"):
        raise RuntimeError(
            "Final evaluation refuses to select hyperparameters on the final speakers. "
            "Provide frozen_settings_path exported from the development search."
        )


def _blank(value) -> bool:
    if value is None:
        return True
    if isinstance(value, float) and math.isnan(value):
        return True
    return str(value) == ""


def _gamma(value):
    if _blank(value):
        return None
    text = str(value)
    if text == "scale":
        return "scale"
    return float(text)


def load_frozen_settings(path: str | Path) -> dict[tuple[str, int, str], tuple]:
    """Map (encoder, budget, classifier) to (C, gamma, validation macro-F1)."""
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    rows = payload.get("settings") or payload.get("selected")
    if not rows:
        raise ValueError(f"{path} does not contain selected settings")
    found = {}
    for row in rows:
        classifier = str(row["classifier"])
        if classifier == "centroid":
            continue
        key = (str(row["encoder"]), int(row["budget"]), classifier)
        score = row.get("validation_macro_f1", row.get("cv_macro_f1"))
        found[key] = (
            None if _blank(row.get("selected_C")) else float(row["selected_C"]),
            _gamma(row.get("selected_gamma")),
            None if _blank(score) else float(score),
        )
    if not found:
        raise ValueError(f"{path} has no parametric classifier settings")
    return found


def _gamma_token(value) -> str:
    if value is None or str(value) == "":
        return ""
    if str(value) == "scale":
        return "scale"
    return f"{float(value):.8g}"


def settings_equal(left: tuple, right: tuple) -> bool:
    c_left, gamma_left = left[0], left[1]
    c_right, gamma_right = right[0], right[1]
    if c_left is None or c_right is None:
        return c_left is None and c_right is None
    if abs(float(c_left) - float(c_right)) > 1e-8:
        return False
    return _gamma_token(gamma_left) == _gamma_token(gamma_right)
