import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from speaker_id.classifiers import _select, _svc, fit_and_predict, l2_normalize
from speaker_id.config import FinalEvaluationLocked, require_dev_partition
from speaker_id.integrity import verify_predictions
from speaker_id.metrics import paired_svm_deltas, score_predictions


def _separated(n_classes=4, n_videos=3, n_per_video=4):
    rng = np.random.default_rng(0)
    features = []
    labels = []
    groups = []
    for label in range(n_classes):
        center = np.zeros(8)
        center[label] = 8.0
        for video in range(n_videos):
            for _repeat in range(n_per_video):
                features.append(center + rng.normal(0, 0.05, size=8))
                labels.append(f"s{label}")
                groups.append(f"s{label}-v{video}")
    return np.stack(features), np.array(labels), np.array(groups)


def _split_last_video(features, labels, groups):
    test = np.array([group.endswith("-v2") for group in groups])
    return features[~test], labels[~test], groups[~test], features[test], labels[test]


def test_primary_svms_are_one_versus_one():
    features, labels, groups = _separated()
    x_train, y_train, train_groups, x_test, _y_test = _split_last_video(features, labels, groups)
    for kernel, gamma in (("linear", None), ("rbf", "scale")):
        model = _svc(kernel, 1.0, gamma)
        model.fit(l2_normalize(x_train), y_train)
        assert model.decision_function(l2_normalize(x_test)).shape[1] == 6
        assert type(model).__name__ == "SVC"
    assert len(np.unique(train_groups)) >= 3


def test_classifiers_separate_a_simple_embedding_and_scaler_uses_enrollment_only():
    features, labels, groups = _separated()
    x_train, y_train, train_groups, x_test, y_test = _split_last_video(features, labels, groups)
    for name in ("centroid", "logistic_regression", "linear_svm", "rbf_svm"):
        result = fit_and_predict(x_train, y_train, train_groups, x_test, name, standardize=False, seed=0)
        accuracy = float(np.mean(result.y_pred == y_test))
        assert accuracy == 1.0, name
        if name != "centroid":
            assert result.n_splits == 1
            assert "enrollment_video_holdout" in result.selection_rule
            assert result.tuning_skipped is False
    scaled = fit_and_predict(x_train, y_train, train_groups, x_test, "linear_svm", standardize=True, seed=0)
    expected_mean = l2_normalize(x_train).mean(axis=0)
    assert scaled.scaler_mean is not None
    assert np.allclose(scaled.scaler_mean, expected_mean)
    leaked = np.concatenate([l2_normalize(x_train), l2_normalize(x_test)]).mean(axis=0)
    assert not np.allclose(scaled.scaler_mean, leaked)


def test_tie_break_prefers_smaller_penalty_then_smaller_gamma():
    chosen = _select(
        [
            {"mean_macro_f1": 0.5, "C": 10.0, "gamma_sort": 0.1, "gamma": 0.1},
            {"mean_macro_f1": 0.5, "C": 1.0, "gamma_sort": 0.2, "gamma": 0.2},
            {"mean_macro_f1": 0.4, "C": 0.1, "gamma_sort": 0.01, "gamma": 0.01},
        ]
    )
    assert chosen["C"] == 1.0
    tighter = _select(
        [
            {"mean_macro_f1": 0.5, "C": 1.0, "gamma_sort": 0.1, "gamma": 0.1},
            {"mean_macro_f1": 0.5, "C": 1.0, "gamma_sort": 0.01, "gamma": 0.01},
        ]
    )
    assert tighter["gamma"] == 0.01


def test_prediction_accounting_and_paired_difference():
    predictions = pd.DataFrame(
        [
            {"run_id": "r", "encoder": "e", "noise": "clean", "enrollment_seed": 0, "budget": budget, "classifier": classifier, "utterance_id": utterance, "y_true": truth, "y_pred": prediction}
            for budget in (2, 10)
            for classifier, prediction_flip in (("linear_svm", False), ("rbf_svm", True))
            for utterance, truth in (("u0", "s0"), ("u1", "s0"), ("u2", "s1"), ("u3", "s1"))
            for prediction in [truth if not (prediction_flip and utterance == "u1") else "s1"]
        ]
    )
    rows = []
    for key, group in predictions.groupby(["run_id", "encoder", "noise", "enrollment_seed", "budget", "classifier"]):
        scores = score_predictions(group["y_true"], group["y_pred"], ["s0", "s1"])
        rows.append(
            {
                "run_id": key[0],
                "encoder": key[1],
                "noise": key[2],
                "enrollment_seed": key[3],
                "budget": key[4],
                "classifier": key[5],
                "accuracy": scores["accuracy"],
                "macro_f1": scores["macro_f1"],
                "n_test": len(group),
            }
        )
    metrics = pd.DataFrame(rows)
    deltas = paired_svm_deltas(metrics)
    assert verify_predictions(predictions, metrics, deltas) == []
    assert np.allclose(deltas["delta_accuracy"], deltas["accuracy_rbf"] - deltas["accuracy_linear"])
    broken = metrics.copy()
    broken.loc[0, "accuracy"] = 0.0
    assert verify_predictions(predictions, broken, deltas)
    assert f1_score(["s0", "s1"], ["s0", "s1"], average="macro") == 1.0


def test_final_partition_is_locked():
    try:
        require_dev_partition({"partition": "final", "allow_final_eval": False})
    except FinalEvaluationLocked:
        pass
    else:
        raise AssertionError("final partition was not locked")
    require_dev_partition({"partition": "dev", "allow_final_eval": False})
