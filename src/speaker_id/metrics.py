"""Scores for one closed-set identification run."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score


def score_predictions(y_true: np.ndarray, y_pred: np.ndarray, labels: list[str]) -> dict[str, float]:
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", labels=labels, zero_division=0)),
    }


def paired_svm_deltas(metrics: pd.DataFrame) -> pd.DataFrame:
    """RBF minus linear SVM on identical encoder, noise, seed, and budget.

    When a run records protocol identity, those columns are part of the pair.
    Rows from different speaker sets or crops are not subtracted.
    """
    identity = [
        column
        for column in ("speaker_set_hash", "test_set_hash", "preprocess_id", "noise_protocol", "tuning_rule", "noise_seed", "snr_db")
        if column in metrics.columns
    ]
    keys = [*identity, "run_id", "encoder", "noise", "enrollment_seed", "budget"]
    linear = metrics[metrics["classifier"] == "linear_svm"].set_index(keys)
    rbf = metrics[metrics["classifier"] == "rbf_svm"].set_index(keys)
    shared = linear.index.intersection(rbf.index)
    rows = []
    for key in shared:
        left = linear.loc[key]
        right = rbf.loc[key]
        record = dict(zip(keys, key if isinstance(key, tuple) else (key,)))
        record.update(
            {
                "accuracy_linear": float(left["accuracy"]),
                "accuracy_rbf": float(right["accuracy"]),
                "delta_accuracy": float(right["accuracy"] - left["accuracy"]),
                "macro_f1_linear": float(left["macro_f1"]),
                "macro_f1_rbf": float(right["macro_f1"]),
                "delta_macro_f1": float(right["macro_f1"] - left["macro_f1"]),
                "n_test": int(left["n_test"]),
            }
        )
        rows.append(record)
    columns = [
        *keys,
        "accuracy_linear",
        "accuracy_rbf",
        "delta_accuracy",
        "macro_f1_linear",
        "macro_f1_rbf",
        "delta_macro_f1",
        "n_test",
    ]
    return pd.DataFrame(rows, columns=columns)
