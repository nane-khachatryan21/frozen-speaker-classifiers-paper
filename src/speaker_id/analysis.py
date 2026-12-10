"""Descriptive paired-error counts and a speaker-cluster interval.

The interval resamples test speakers in one fixed split. It is not a
superpopulation confidence interval, and enrollment seeds are not studies.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def _pair_keys(frame: pd.DataFrame) -> list[str]:
    candidates = [
        "speaker_set_hash",
        "test_set_hash",
        "preprocess_id",
        "noise_protocol",
        "tuning_rule",
        "run_id",
        "encoder",
        "noise",
        "noise_seed",
        "snr_db",
        "enrollment_seed",
        "budget",
        "utterance_id",
        "speaker_id",
        "video_id",
    ]
    return [column for column in candidates if column in frame.columns]


def paired_outcomes(predictions: pd.DataFrame) -> pd.DataFrame:
    """One row per test crop with the linear and RBF correctness bits."""
    needed = {"classifier", "y_true", "y_pred", "utterance_id"}
    if predictions.empty or not needed.issubset(predictions.columns):
        return pd.DataFrame()
    if not {"linear_svm", "rbf_svm"}.issubset(set(predictions["classifier"].astype(str))):
        return pd.DataFrame()
    keys = _pair_keys(predictions)
    linear = predictions[predictions["classifier"].astype(str) == "linear_svm"]
    rbf = predictions[predictions["classifier"].astype(str) == "rbf_svm"]
    merged = linear.merge(rbf, on=keys, suffixes=("_linear", "_rbf"))
    if merged.empty:
        return merged
    merged["linear_correct"] = merged["y_pred_linear"].astype(str) == merged["y_true_linear"].astype(str)
    merged["rbf_correct"] = merged["y_pred_rbf"].astype(str) == merged["y_true_rbf"].astype(str)
    merged["outcome"] = np.select(
        [
            merged["linear_correct"] & merged["rbf_correct"],
            ~merged["linear_correct"] & merged["rbf_correct"],
            merged["linear_correct"] & ~merged["rbf_correct"],
        ],
        ["both_correct", "rbf_only", "linear_only"],
        default="both_wrong",
    )
    return merged


def outcome_counts(outcomes: pd.DataFrame, unit: str) -> pd.DataFrame:
    if outcomes.empty or unit not in outcomes.columns:
        return pd.DataFrame()
    group = [column for column in _pair_keys(outcomes) if column not in {"utterance_id", "speaker_id", "video_id"}]
    group.append(unit)
    rows = []
    for key, subset in outcomes.groupby(group, dropna=False):
        values = key if isinstance(key, tuple) else (key,)
        record = dict(zip(group, values))
        counts = subset["outcome"].value_counts()
        record.update(
            {
                "n_crops": int(len(subset)),
                "both_correct": int(counts.get("both_correct", 0)),
                "rbf_only": int(counts.get("rbf_only", 0)),
                "linear_only": int(counts.get("linear_only", 0)),
                "both_wrong": int(counts.get("both_wrong", 0)),
                "delta_accuracy": float(subset["rbf_correct"].mean() - subset["linear_correct"].mean()),
            }
        )
        rows.append(record)
    return pd.DataFrame(rows)


def speaker_cluster_bootstrap(outcomes: pd.DataFrame, n_resamples: int = 1000, seed: int = 0) -> pd.DataFrame:
    """Percentile interval for RBF accuracy minus linear accuracy.

    Each draw resamples speakers with replacement and keeps every test crop
    from the drawn speakers. The point estimate is the observed difference.
    """
    if outcomes.empty:
        return pd.DataFrame()
    group = [column for column in _pair_keys(outcomes) if column not in {"utterance_id", "speaker_id", "video_id"}]
    rng = np.random.default_rng(seed)
    rows = []
    for key, subset in outcomes.groupby(group, dropna=False):
        values = key if isinstance(key, tuple) else (key,)
        speaker_ids = subset["speaker_id"].astype(str).to_numpy()
        rbf_correct = subset["rbf_correct"].to_numpy(dtype=bool)
        linear_correct = subset["linear_correct"].to_numpy(dtype=bool)
        unique, inverse = np.unique(speaker_ids, return_inverse=True)
        groups = [np.flatnonzero(inverse == index) for index in range(unique.size)]
        observed = float(rbf_correct.mean() - linear_correct.mean())
        draws = np.empty(n_resamples, dtype=np.float64)
        for draw in range(n_resamples):
            chosen = rng.integers(0, unique.size, size=unique.size)
            index = np.concatenate([groups[int(item)] for item in chosen])
            draws[draw] = float(rbf_correct[index].mean() - linear_correct[index].mean())
        samples = np.sort(draws)
        record = dict(zip(group, values))
        record.update(
            {
                "n_speakers": int(unique.size),
                "n_crops": int(len(subset)),
                "delta_accuracy": observed,
                "bootstrap_low": float(np.quantile(samples, 0.025)),
                "bootstrap_high": float(np.quantile(samples, 0.975)),
                "n_resamples": n_resamples,
                "cluster": "test_speaker",
                "estimand": "RBF accuracy minus linear accuracy on this fixed test set",
            }
        )
        rows.append(record)
    return pd.DataFrame(rows)
