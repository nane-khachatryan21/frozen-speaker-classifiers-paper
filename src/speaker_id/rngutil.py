"""Stable random generators keyed by the protocol seed and a few strings."""

from __future__ import annotations

import hashlib

import numpy as np


def make_rng(seed: int, *parts: str) -> np.random.Generator:
    material = "|".join((str(int(seed)), *parts)).encode("utf-8")
    digest = hashlib.sha256(material).digest()
    entropy = [int.from_bytes(digest[index : index + 4], "little") for index in range(0, 16, 4)]
    return np.random.default_rng(np.random.SeedSequence(entropy))
