"""Historical DEMAND exposure and the corrected noise manifest."""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from speaker_id.noise import parse_noise_path


def historical_noise_counts(cache_root: Path) -> pd.DataFrame:
    """Count environment-channel pairs stored in pre-correction noisy caches.

    The corrected cache lives under ``embeddings/v2`` and is not included.
    """
    counts: Counter[tuple[str, str]] = Counter()
    n_rows = 0
    n_files = 0
    root = cache_root / "embeddings"
    if not root.exists():
        return pd.DataFrame(columns=["environment", "channel", "n_cached_rows"])
    for path in sorted(root.glob("*/*/*/*/*.npz")):
        n_files += 1
        stored = np.load(path, allow_pickle=False)
        if "noise_file" not in stored.files:
            continue
        for raw in stored["noise_file"].tolist():
            text = str(raw)
            if not text or text in {"nan", "None"}:
                continue
            environment, channel = parse_noise_path(Path(text))
            counts[(environment, channel)] += 1
            n_rows += 1
    frame = pd.DataFrame(
        [{"environment": env, "channel": channel, "n_cached_rows": count} for (env, channel), count in sorted(counts.items())]
    )
    frame.attrs["n_rows"] = n_rows
    frame.attrs["n_files"] = n_files
    return frame
