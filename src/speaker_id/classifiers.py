"""Downstream classifiers on L2-normalized frozen embeddings.

The primary comparison is linear SVM versus RBF SVM. Both are
``sklearn.svm.SVC``, so multiclass training is one-versus-one for both
kernels. Logistic regression is a separate multinomial linear baseline.
Centroids use cosine similarity to the enrollment mean.

Embeddings are L2-normalized and are not standardized in the main protocol.
A ``standardize`` flag fits ``StandardScaler`` on the enrollment rows of that
fit only, including each inner-tuning fold, for a later sensitivity check.
"""

from __future__ import annotations

import inspect
import time
import warnings
from dataclasses import dataclass, field

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

LINEAR_C_GRID = tuple(float(value) for value in np.logspace(-3, 3, 9))
RBF_C_GRID = (0.1, 1.0, 10.0, 100.0)
RBF_GAMMA_GRID = (0.01, 0.1, "scale")
# One predeclared extension. It is not expanded again if the new edge still wins.
RBF_C_EXTENSION = (1000.0,)
RBF_GAMMA_EXTENSION = (0.001,)
LOGISTIC_C_EXTENSION = (10000.0,)
CLASSIFIERS = ("centroid", "logistic_regression", "linear_svm", "rbf_svm")


@dataclass
class FitResult:
    y_pred: np.ndarray
    selected_c: float | None
    selected_gamma: float | str | None
    cv_macro_f1: float | None
    tuning_skipped: bool
    n_splits: int
    fit_seconds: float
    predict_seconds: float
    scaler_mean: np.ndarray | None
    grid_rows: list[dict] = field(default_factory=list)
    selection_rule: str = ""
    convergence_warnings: int = 0
    n_iter: int | None = None
    gamma_numeric: float | None = None
    boundary_unresolved: bool = False
    search_version: str = "v1"


class SelectionError(RuntimeError):
    """Raised when hyperparameter selection has no valid enrollment holdout."""


def l2_normalize(features: np.ndarray) -> np.ndarray:
    matrix = np.asarray(features, dtype=np.float64)
    if matrix.ndim == 1:
        matrix = matrix.reshape(1, -1)
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    return (matrix / np.maximum(norms, 1e-12)).astype(np.float64)


def gamma_scale_value(features: np.ndarray) -> float:
    """Match sklearn's ``gamma='scale'`` tie-break value: 1 / (n_features * var)."""
    variance = float(np.var(features))
    if variance <= 0:
        return 1.0
    return 1.0 / (features.shape[1] * variance)


def _scale(train: np.ndarray, test: np.ndarray, standardize: bool) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    if not standardize:
        return train, test, None
    scaler = StandardScaler()
    return scaler.fit_transform(train), scaler.transform(test), scaler.mean_.astype(np.float64)


def _macro_f1(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(f1_score(y_true, y_pred, average="macro", zero_division=0))


def holdout_indices(labels: np.ndarray, groups: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Hold out the last recording of each speaker.

    Recordings are the sorted unique group ids. Every validation identity is
    present in the fit. A speaker with only one recording cannot be split.
    """
    labels = np.asarray(labels).astype(str)
    groups = np.asarray(groups).astype(str)
    fit_mask = np.zeros(len(labels), dtype=bool)
    val_mask = np.zeros(len(labels), dtype=bool)
    for label in sorted(set(labels)):
        positions = np.flatnonzero(labels == label)
        recordings = sorted(set(groups[positions]))
        if len(recordings) < 2:
            raise SelectionError(
                f"Speaker {label} has {len(recordings)} enrollment recording(s); "
                "selection needs a fit recording and a separate validation recording."
            )
        validation = recordings[-1]
        val_mask[positions] = groups[positions] == validation
        fit_mask[positions] = groups[positions] != validation
    missing = set(labels[val_mask]) - set(labels[fit_mask])
    if missing:
        raise SelectionError(f"Validation identities missing from the fit: {sorted(missing)}")
    if set(labels[fit_mask]) != set(labels):
        raise SelectionError("The fit split dropped a speaker")
    return np.flatnonzero(fit_mask), np.flatnonzero(val_mask)


def _fit_counted(model, features: np.ndarray, labels: np.ndarray) -> tuple[int, int | None]:
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        model.fit(features, labels)
    n_warnings = sum(1 for item in caught if issubclass(item.category, ConvergenceWarning))
    n_iter = getattr(model, "n_iter_", None)
    if n_iter is not None:
        n_iter = int(np.max(np.asarray(n_iter)))
    return n_warnings, n_iter


def _candidate_score(factory, x_fit, y_fit, x_val, y_val, standardize: bool) -> tuple[float, int, int | None]:
    x_train, x_score, _mean = _scale(x_fit, x_val, standardize)
    model = factory()
    n_warnings, n_iter = _fit_counted(model, x_train, y_fit)
    predicted = model.predict(x_score)
    missing = set(np.asarray(y_val).astype(str)) - set(np.asarray(y_fit).astype(str))
    if missing:
        raise SelectionError(f"Validation identities missing from the fit: {sorted(missing)}")
    return _macro_f1(y_val, predicted), n_warnings, n_iter


def select_averaged_macro_f1(
    x_fit: np.ndarray,
    y_fit: np.ndarray,
    validations: list[tuple[np.ndarray, np.ndarray]],
    classifier: str,
    standardize: bool = False,
    search_version: str = "v2",
) -> FitResult:
    """Pick one grid point by mean macro-F1 across noise assignments.

    The candidate grid and the tie break are the same as clean selection.
    Each assignment is scored separately, then averaged. Centroid is not a candidate.
    """
    if not validations:
        raise SelectionError("Noisy selection needs at least one validation assignment")
    y_fit = np.asarray(y_fit).astype(str)
    x_fit = l2_normalize(x_fit)
    prepared = []
    for x_val, y_val in validations:
        labels = np.asarray(y_val).astype(str)
        missing = set(labels) - set(y_fit)
        if missing:
            raise SelectionError(f"Validation identities missing from the fit: {sorted(missing)}")
        prepared.append((l2_normalize(x_val), labels))
    candidates, selection_rule = candidate_grid(classifier, search_version)
    grid_rows = []
    warnings_total = 0
    for c_value, gamma in candidates:
        scores = []
        n_warnings = 0
        n_iter = None
        for x_val, labels in prepared:
            score, warnings, this_iter = _candidate_score(
                _factory(classifier, c_value, gamma), x_fit, y_fit, x_val, labels, standardize
            )
            scores.append(score)
            n_warnings += warnings
            n_iter = this_iter if n_iter is None else max(n_iter, this_iter or 0)
        warnings_total += n_warnings
        gamma_numeric = gamma_scale_value(x_fit) if gamma == "scale" else (None if gamma is None else float(gamma))
        grid_rows.append(
            {
                "C": float(c_value),
                "gamma": "" if gamma is None else gamma,
                "gamma_numeric": "" if gamma_numeric is None else float(gamma_numeric),
                "gamma_sort": 0.0 if gamma_numeric is None else float(gamma_numeric),
                "mean_macro_f1": float(np.mean(scores)),
                "convergence_warnings": n_warnings,
                "n_iter": "" if n_iter is None else n_iter,
                "n_assignments": len(prepared),
                "search_version": search_version,
            }
        )
    chosen = _select(grid_rows)
    selected_c = float(chosen["C"])
    selected_gamma = None if chosen["gamma"] == "" else chosen["gamma"]
    for row in grid_rows:
        row["selected"] = row["C"] == selected_c and row["gamma"] == ("" if selected_gamma is None else selected_gamma)
    return FitResult(
        y_pred=np.array([]),
        selected_c=selected_c,
        selected_gamma=selected_gamma,
        cv_macro_f1=float(chosen["mean_macro_f1"]),
        tuning_skipped=False,
        n_splits=len(prepared),
        fit_seconds=0.0,
        predict_seconds=0.0,
        scaler_mean=None,
        grid_rows=grid_rows,
        selection_rule=selection_rule + "_mean_over_noise_assignments",
        convergence_warnings=warnings_total,
        gamma_numeric=None if chosen["gamma_numeric"] == "" else float(chosen["gamma_numeric"]),
        boundary_unresolved=boundary_unresolved(classifier, selected_c, selected_gamma),
        search_version=search_version,
    )


def _select(grid_rows: list[dict]) -> dict:
    def sort_key(row: dict) -> tuple:
        gamma = row["gamma_sort"]
        return (-row["mean_macro_f1"], row["C"], gamma)

    return sorted(grid_rows, key=sort_key)[0]


def _logistic(c_value: float):
    kwargs = {"C": c_value, "solver": "lbfgs", "max_iter": 2000, "random_state": 0}
    if "multi_class" in inspect.signature(LogisticRegression.__init__).parameters:
        kwargs["multi_class"] = "multinomial"
    return LogisticRegression(**kwargs)


def _svc(kernel: str, c_value: float, gamma: float | str | None):
    kwargs = {
        "kernel": kernel,
        "C": c_value,
        "decision_function_shape": "ovo",
        "class_weight": None,
    }
    if kernel == "rbf":
        kwargs["gamma"] = gamma
    return SVC(**kwargs)


def _predict_centroid(x_train: np.ndarray, y_train: np.ndarray, x_test: np.ndarray) -> np.ndarray:
    classes = np.unique(y_train)
    centroids = []
    for label in classes:
        mean = x_train[y_train == label].mean(axis=0)
        norm = np.linalg.norm(mean)
        centroids.append(mean / max(norm, 1e-12))
    scores = x_test @ np.stack(centroids).T
    return classes[np.argmax(scores, axis=1)]


def _unique_candidates(candidates: list[tuple]) -> list[tuple]:
    seen = set()
    ordered = []
    for c_value, gamma in candidates:
        key = (float(c_value), "" if gamma is None else str(gamma))
        if key in seen:
            continue
        seen.add(key)
        ordered.append((float(c_value), gamma))
    return ordered


def candidate_grid(classifier: str, search_version: str = "v1") -> tuple[list[tuple], str]:
    """Return the predeclared candidates. ``v2`` is a single extension of ``v1``."""
    if search_version not in {"v1", "v2"}:
        raise ValueError(f"Unknown search version: {search_version}")
    if classifier == "linear_svm":
        candidates = [(c_value, None) for c_value in LINEAR_C_GRID]
        return candidates, "enrollment_video_holdout_macro_f1_then_smaller_C"
    if classifier == "rbf_svm":
        candidates = [(c_value, gamma) for c_value in RBF_C_GRID for gamma in RBF_GAMMA_GRID]
        if search_version == "v2":
            candidates.extend((c_value, gamma) for c_value in RBF_C_EXTENSION for gamma in (0.001, 0.01, 0.1, "scale"))
            candidates.extend((c_value, gamma) for c_value in RBF_C_GRID for gamma in RBF_GAMMA_EXTENSION)
        return _unique_candidates(candidates), "enrollment_video_holdout_macro_f1_then_smaller_C_then_smaller_gamma"
    if classifier == "logistic_regression":
        values = LINEAR_C_GRID + (LOGISTIC_C_EXTENSION if search_version == "v2" else ())
        return [(c_value, None) for c_value in values], "enrollment_video_holdout_macro_f1_then_smaller_C"
    raise ValueError(f"Classifier {classifier} has no hyperparameter grid")


def boundary_unresolved(classifier: str, selected_c: float | None, selected_gamma: float | str | None) -> bool:
    """True when the one allowed extension still ends on its new outer candidate."""
    if selected_c is None:
        return False
    if classifier == "rbf_svm" and (float(selected_c) == 1000.0 or str(selected_gamma) == "0.001"):
        return True
    if classifier == "logistic_regression" and float(selected_c) == 10000.0:
        return True
    return False


def _grid_for(classifier: str) -> tuple[list[tuple], str]:
    return candidate_grid(classifier, "v1")


def _factory(classifier: str, c_value: float, gamma: float | str | None):
    if classifier == "linear_svm":
        return lambda: _svc("linear", c_value, None)
    if classifier == "rbf_svm":
        return lambda: _svc("rbf", c_value, gamma)
    return lambda: _logistic(c_value)


def select_hyperparameters(
    x_fit: np.ndarray,
    y_fit: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    classifier: str,
    standardize: bool = False,
    search_version: str = "v1",
) -> FitResult:
    """Choose one setting on a recording holdout. There is no fallback setting."""
    if classifier not in {"linear_svm", "rbf_svm", "logistic_regression"}:
        raise ValueError(f"No selection for {classifier}")
    y_fit = np.asarray(y_fit).astype(str)
    y_val = np.asarray(y_val).astype(str)
    x_fit = l2_normalize(x_fit)
    x_val = l2_normalize(x_val)
    missing = set(y_val) - set(y_fit)
    if missing:
        raise SelectionError(f"Validation identities missing from the fit: {sorted(missing)}")
    if len(set(y_fit)) < 2 or len(set(y_val)) < 2:
        raise SelectionError("Selection needs at least two speakers in the fit and in the validation recordings")
    candidates, selection_rule = candidate_grid(classifier, search_version)
    upper_c = 1000.0 if search_version == "v2" else max(RBF_C_GRID)
    grid_rows = []
    warnings_total = 0
    for c_value, gamma in candidates:
        score, n_warnings, n_iter = _candidate_score(
            _factory(classifier, c_value, gamma),
            x_fit,
            y_fit,
            x_val,
            y_val,
            standardize,
        )
        warnings_total += n_warnings
        gamma_numeric = gamma_scale_value(x_fit) if gamma == "scale" else (None if gamma is None else float(gamma))
        gamma_sort = 0.0 if gamma_numeric is None else float(gamma_numeric)
        grid_rows.append(
            {
                "C": float(c_value),
                "gamma": "" if gamma is None else gamma,
                "gamma_numeric": "" if gamma_numeric is None else float(gamma_numeric),
                "gamma_sort": float(gamma_sort),
                "mean_macro_f1": score,
                "convergence_warnings": n_warnings,
                "n_iter": "" if n_iter is None else n_iter,
                "at_rbf_upper_boundary": bool(classifier == "rbf_svm" and float(c_value) == upper_c),
                "search_version": search_version,
            }
        )
    if not grid_rows:
        raise SelectionError(f"No hyperparameter candidates were scored for {classifier}")
    chosen = _select(grid_rows)
    selected_c = float(chosen["C"])
    selected_gamma = None if chosen["gamma"] == "" else chosen["gamma"]
    for row in grid_rows:
        row["selected"] = row["C"] == selected_c and row["gamma"] == ("" if selected_gamma is None else selected_gamma)
    selected_numeric = chosen["gamma_numeric"]
    return FitResult(
        y_pred=np.array([]),
        selected_c=selected_c,
        selected_gamma=selected_gamma,
        cv_macro_f1=float(chosen["mean_macro_f1"]),
        tuning_skipped=False,
        n_splits=1,
        fit_seconds=0.0,
        predict_seconds=0.0,
        scaler_mean=None,
        grid_rows=grid_rows,
        selection_rule=selection_rule,
        convergence_warnings=warnings_total,
        gamma_numeric=None if selected_numeric == "" else float(selected_numeric),
        boundary_unresolved=boundary_unresolved(classifier, selected_c, selected_gamma),
        search_version=search_version,
    )


def fit_and_predict(
    x_train: np.ndarray,
    y_train: np.ndarray,
    groups: np.ndarray,
    x_test: np.ndarray,
    classifier: str,
    standardize: bool = False,
    seed: int = 0,
    frozen: tuple | None = None,
    search_version: str = "v1",
) -> FitResult:
    """Fit on enrollment rows and predict the held-out test rows.

    ``seed`` is accepted so every call site records the enrollment seed. The
    SVM and logistic solvers used here are deterministic given the data.
    When ``frozen`` is omitted, settings are chosen by holding out each
    speaker's last enrollment recording. A caller that already selected
    settings passes ``frozen=(C, gamma)`` and those values are not searched.
    """
    del seed
    if classifier not in CLASSIFIERS:
        raise ValueError(f"Unknown classifier: {classifier}")
    y_train = np.asarray(y_train)
    y_groups = np.asarray(groups)
    x_train = l2_normalize(x_train)
    x_test = l2_normalize(x_test)
    if len(np.unique(y_train)) < 2:
        raise ValueError("Enrollment labels contain fewer than two speakers")

    if classifier == "centroid":
        started = time.perf_counter()
        x_fit, x_score, scaler_mean = _scale(x_train, x_test, standardize)
        predictions = _predict_centroid(x_fit, y_train, x_score)
        elapsed = time.perf_counter() - started
        return FitResult(
            y_pred=predictions,
            selected_c=None,
            selected_gamma=None,
            cv_macro_f1=None,
            tuning_skipped=False,
            n_splits=0,
            fit_seconds=elapsed,
            predict_seconds=0.0,
            scaler_mean=scaler_mean,
            selection_rule="cosine_to_l2_centroid",
        )

    selected = None
    if frozen is None:
        fit_index, val_index = holdout_indices(y_train, y_groups)
        selected = select_hyperparameters(
            x_train[fit_index],
            y_train[fit_index],
            x_train[val_index],
            y_train[val_index],
            classifier,
            standardize=standardize,
            search_version=search_version,
        )
        selected_c = selected.selected_c
        selected_gamma = selected.selected_gamma
        grid_rows = selected.grid_rows
        selection_rule = selected.selection_rule
        validation_score = selected.cv_macro_f1
        search_warnings = selected.convergence_warnings
    else:
        selected_c = None if frozen[0] is None else float(frozen[0])
        selected_gamma = frozen[1]
        grid_rows = []
        selection_rule = "frozen_from_clean_enrollment_holdout"
        validation_score = None
        search_warnings = 0

    if classifier == "linear_svm":
        model = _svc("linear", float(selected_c), None)
    elif classifier == "rbf_svm":
        model = _svc("rbf", float(selected_c), selected_gamma)
    else:
        model = _logistic(float(selected_c))

    fit_started = time.perf_counter()
    x_fit, x_score, scaler_mean = _scale(x_train, x_test, standardize)
    fit_warnings, n_iter = _fit_counted(model, x_fit, y_train)
    fit_seconds = time.perf_counter() - fit_started
    predict_started = time.perf_counter()
    predictions = model.predict(x_score)
    predict_seconds = time.perf_counter() - predict_started
    if selected_gamma == "scale":
        gamma_numeric = gamma_scale_value(x_fit)
    elif selected_gamma in (None, ""):
        gamma_numeric = None
    else:
        gamma_numeric = float(selected_gamma)
    return FitResult(
        y_pred=predictions,
        selected_c=None if selected_c is None else float(selected_c),
        selected_gamma=selected_gamma,
        cv_macro_f1=validation_score,
        tuning_skipped=False,
        n_splits=1,
        fit_seconds=fit_seconds,
        predict_seconds=predict_seconds,
        scaler_mean=scaler_mean,
        grid_rows=grid_rows,
        selection_rule=selection_rule,
        convergence_warnings=search_warnings + fit_warnings,
        n_iter=n_iter,
        gamma_numeric=gamma_numeric,
        boundary_unresolved=False if selected is None else selected.boundary_unresolved,
        search_version="frozen" if frozen is not None else search_version,
    )


def fit_frozen_model(x_train: np.ndarray, y_train: np.ndarray, classifier: str, frozen: tuple | None, standardize: bool = False) -> dict:
    """Fit one enrollment list. The same object can score several test conditions."""
    if classifier not in CLASSIFIERS:
        raise ValueError(f"Unknown classifier: {classifier}")
    x_train = l2_normalize(x_train)
    y_train = np.asarray(y_train)
    if len(np.unique(y_train)) < 2:
        raise ValueError("Enrollment labels contain fewer than two speakers")
    scaler = StandardScaler().fit(x_train) if standardize else None
    x_fit = scaler.transform(x_train) if scaler is not None else x_train
    if classifier == "centroid":
        return {"kind": "centroid", "x": x_fit, "y": y_train, "scaler": scaler, "warnings": 0, "n_iter": None}
    selected_c, selected_gamma = frozen
    if classifier == "linear_svm":
        model = _svc("linear", float(selected_c), None)
    elif classifier == "rbf_svm":
        model = _svc("rbf", float(selected_c), selected_gamma)
    else:
        model = _logistic(float(selected_c))
    warnings, n_iter = _fit_counted(model, x_fit, y_train)
    return {
        "kind": "sklearn",
        "model": model,
        "scaler": scaler,
        "warnings": warnings,
        "n_iter": n_iter,
        "selected_c": float(selected_c),
        "selected_gamma": selected_gamma,
    }


def predict_fitted(fitted: dict, x_test: np.ndarray) -> np.ndarray:
    x_test = l2_normalize(x_test)
    if fitted["scaler"] is not None:
        x_test = fitted["scaler"].transform(x_test)
    if fitted["kind"] == "centroid":
        return _predict_centroid(fitted["x"], fitted["y"], x_test)
    return fitted["model"].predict(x_test)
