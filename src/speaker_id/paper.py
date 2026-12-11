"""Paper summaries for the 18 November analysis plan.

The interval is a paired speaker bootstrap. A development rehearsal resamples
the speakers that were actually scored. The plan's draw of 160 speakers is the
final-evaluation draw.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

N_RESAMPLES = 10000
BOOTSTRAP_SEED = 0
FINAL_DRAW_SIZE = 160
MARGIN_PP = 1.0


def _accuracy(correct: np.ndarray) -> float:
    if correct.size == 0:
        return float("nan")
    return float(correct.mean())


def _condition_columns(frame: pd.DataFrame) -> list[str]:
    columns = []
    for name in ("encoder", "budget", "tuning_rule", "regime", "noise_pool", "snr_db"):
        if name in frame.columns:
            columns.append(name)
    return columns


def assert_method_alignment(predictions: pd.DataFrame) -> None:
    """Every method in a condition must score the same test ids and labels."""
    if predictions.empty:
        raise ValueError("Predictions are empty")
    keys = _condition_columns(predictions) + ["enrollment_seed", "noise_seed"]
    keys = [column for column in keys if column in predictions.columns]
    for key, subset in predictions.groupby(keys, dropna=False):
        reference = None
        for _name, method in subset.groupby(subset["classifier"].astype(str)):
            ordered = method.sort_values("utterance_id")
            if ordered["utterance_id"].duplicated().any():
                raise ValueError(f"Duplicate test crops for {key} / {_name}")
            signature = list(zip(ordered["utterance_id"].astype(str), ordered["y_true"].astype(str)))
            if reference is None:
                reference = signature
            elif signature != reference:
                raise ValueError(f"Test ids or labels differ across methods for {key}")


def equivalence_table(
    predictions: pd.DataFrame,
    n_resamples: int = N_RESAMPLES,
    seed: int = BOOTSTRAP_SEED,
    draw_size: int | None = None,
) -> pd.DataFrame:
    """One 90% interval per condition for RBF minus linear, in percentage points.

    Inside a draw, every crop of a sampled speaker is kept with multiplicity.
    Enrollment selections and noise assignments are averaged. Original audio is
    its own condition, so it is counted once per enrollment selection.
    """
    assert_method_alignment(predictions)
    needed = {"linear_svm", "rbf_svm"}
    if not needed.issubset(set(predictions["classifier"].astype(str))):
        return pd.DataFrame()
    frame = predictions.copy()
    if "snr_db" not in frame.columns:
        frame["snr_db"] = "none"
    frame["snr_db"] = frame["snr_db"].astype(str)
    conditions = _condition_columns(frame)
    # Enrollment seed and noise seed are averaged inside the draw, not used as conditions.
    rows = []
    for key, subset in frame.groupby(conditions, dropna=False):
        values = key if isinstance(key, tuple) else (key,)
        record = dict(zip(conditions, values))
        wide = _paired_bits(subset)
        if wide.empty:
            continue
        n_speakers = wide["speaker_id"].nunique()
        size = n_speakers if draw_size is None else int(draw_size)
        draws, rbf_accuracy, linear_accuracy = _bootstrap_accuracy(wide, n_resamples, seed, size)
        low, high = (float(value) for value in np.quantile(draws, [0.05, 0.95]))
        record.update(
            {
                "n_speakers_scored": int(n_speakers),
                "plan_draw_size": FINAL_DRAW_SIZE,
                "draw_size": size,
                "rehearsal": n_speakers != FINAL_DRAW_SIZE or size != FINAL_DRAW_SIZE,
                "n_resamples": n_resamples,
                "bootstrap_seed": seed,
                "delta_accuracy_pp": (rbf_accuracy - linear_accuracy) * 100.0,
                "rbf_accuracy": rbf_accuracy,
                "linear_accuracy": linear_accuracy,
                "relative_error_reduction_vs_linear_pct": _error_reduction(linear_accuracy, rbf_accuracy),
                "interval_low_pp": low,
                "interval_high_pp": high,
                "interval": "paired_speaker_bootstrap_90",
                "equivalent_within_1pp": bool(low > -MARGIN_PP and high < MARGIN_PP),
                "margin_pp": MARGIN_PP,
            }
        )
        rows.append(record)
    return pd.DataFrame(rows)


def _paired_bits(subset: pd.DataFrame) -> pd.DataFrame:
    keys = [
        column
        for column in (
            "speaker_id",
            "utterance_id",
            "enrollment_seed",
            "noise_seed",
            "y_true",
        )
        if column in subset.columns
    ]
    linear = subset[subset["classifier"].astype(str) == "linear_svm"]
    rbf = subset[subset["classifier"].astype(str) == "rbf_svm"]
    # Only pairing keys and predictions are required for the bootstrap.
    columns = keys + ["y_pred"]
    merged = linear[columns].merge(rbf[columns], on=keys, suffixes=("_linear", "_rbf"), validate="one_to_one")
    if merged.empty:
        return merged
    merged["linear_correct"] = merged["y_pred_linear"].astype(str) == merged["y_true"].astype(str)
    merged["rbf_correct"] = merged["y_pred_rbf"].astype(str) == merged["y_true"].astype(str)
    return merged


def _error_reduction(reference_accuracy: float, model_accuracy: float) -> float | None:
    reference_error = 1.0 - reference_accuracy
    if reference_error == 0:
        return None
    return 100.0 * (reference_error - (1.0 - model_accuracy)) / reference_error


def _bootstrap_accuracy(wide: pd.DataFrame, n_resamples: int, seed: int, size: int):
    """Evaluate the crop-weighted estimator from counts within each speaker."""
    fields = ["rbf_correct", "linear_correct", "n_crops"]
    paired = wide.assign(
        enrollment_seed=wide["enrollment_seed"] if "enrollment_seed" in wide else 0,
        noise_seed=wide["noise_seed"] if "noise_seed" in wide else -1,
        n_crops=1,
    )
    counts = paired.groupby(["speaker_id", "enrollment_seed", "noise_seed"], sort=True)[fields].sum()
    speakers = counts.index.get_level_values("speaker_id").unique()
    draws = np.random.default_rng(seed).integers(0, len(speakers), size=(n_resamples, size))
    weights = np.zeros((n_resamples + 1, len(speakers)), dtype=np.int32)
    weights[0] = 1
    np.add.at(weights, (np.arange(1, n_resamples + 1)[:, None], draws), 1)

    enrollment_averages = []
    for _, enrollment in counts.groupby(level="enrollment_seed"):
        assignment_averages = []
        for _, assignment in enrollment.groupby(level="noise_seed"):
            per_speaker = assignment.droplevel(["enrollment_seed", "noise_seed"]).reindex(speakers, fill_value=0)
            totals = weights @ per_speaker[fields].to_numpy(dtype=np.int32)
            assignment_averages.append(totals[:, :2] / totals[:, 2, None])
        enrollment_averages.append(np.mean(assignment_averages, axis=0))
    accuracy = np.mean(enrollment_averages, axis=0)
    return (accuracy[1:, 0] - accuracy[1:, 1]) * 100.0, accuracy[0, 0], accuracy[0, 1]


def _mean_over_assignments(method: pd.DataFrame) -> float:
    correct = method["y_pred"].astype(str) == method["y_true"].astype(str)
    frame = method.assign(_correct=correct.to_numpy())
    enrollment = frame["enrollment_seed"].astype(int) if "enrollment_seed" in frame.columns else pd.Series(0, index=frame.index)
    noise = frame["noise_seed"].astype(int) if "noise_seed" in frame.columns else pd.Series(-1, index=frame.index)
    seed_means = []
    for _seed, seed_rows in frame.groupby(enrollment):
        assignment_means = []
        seed_noise = noise.loc[seed_rows.index]
        for _assignment, rows in seed_rows.groupby(seed_noise):
            assignment_means.append(float(rows["_correct"].mean()))
        seed_means.append(float(np.mean(assignment_means)))
    return float(np.mean(seed_means))


def centroid_contrasts(predictions: pd.DataFrame) -> pd.DataFrame:
    """Absolute accuracy difference and relative error reduction against centroid."""
    if "centroid" not in set(predictions["classifier"].astype(str)):
        return pd.DataFrame()
    keys = _condition_columns(predictions)
    rows = []
    for key, subset in predictions.groupby(keys, dropna=False):
        values = key if isinstance(key, tuple) else (key,)
        base = dict(zip(keys, values))
        reference = subset[subset["classifier"].astype(str) == "centroid"]
        if reference.empty:
            continue
        ref_acc = _mean_over_assignments(reference)
        ref_error = 1.0 - ref_acc
        for classifier, method in subset.groupby(subset["classifier"].astype(str)):
            if classifier == "centroid":
                continue
            accuracy = _mean_over_assignments(method)
            error = 1.0 - accuracy
            reduction = None if ref_error == 0 else 100.0 * (ref_error - error) / ref_error
            base_row = dict(base)
            base_row.update(
                {
                    "classifier": classifier,
                    "reference": "centroid",
                    "accuracy_pp": accuracy * 100.0,
                    "centroid_accuracy_pp": ref_acc * 100.0,
                    "accuracy_difference_pp": (accuracy - ref_acc) * 100.0,
                    "relative_error_reduction_pct": reduction,
                }
            )
            rows.append(base_row)
    return pd.DataFrame(rows)


def geometry_frame(enrollment_ids: list[str], test_ids: list[str], enrollment_vectors: dict, test_vectors: dict, speaker_of, video_of) -> pd.DataFrame:
    """Fixed within-speaker pairs and a matched between-speaker rotation.

    Between-speaker pairs use the next speaker in sorted order, so the pair
    list does not change when only the noise gain changes.
    """
    test_by: dict[str, list[int]] = {}
    for index, utterance_id in enumerate(test_ids):
        test_by.setdefault(speaker_of(utterance_id), []).append(index)
    speakers = sorted({speaker_of(utterance_id) for utterance_id in enrollment_ids})
    following = dict(zip(speakers, speakers[1:] + speakers[:1]))
    test_videos = [video_of(utterance_id) for utterance_id in test_ids]
    right = np.stack([test_vectors[utterance_id] for utterance_id in test_ids]).astype(np.float64)
    right /= np.maximum(np.linalg.norm(right, axis=1, keepdims=True), 1e-12)

    rows = []
    for utterance_id in enrollment_ids:
        speaker_id = speaker_of(utterance_id)
        video_id = video_of(utterance_id)
        left = np.asarray(enrollment_vectors[utterance_id], dtype=np.float64)
        left = left / max(float(np.linalg.norm(left)), 1e-12)
        partners = [(speaker_id, "within_speaker")]
        if len(speakers) > 1:
            partners.append((following[speaker_id], "between_speaker"))
        for speaker, relation in partners:
            indices = [index for index in test_by.get(speaker, []) if video_id != test_videos[index]]
            cosines = right[indices] @ left
            rows.extend(
                {
                    "speaker_id": speaker_id,
                    "enrollment_utterance_id": utterance_id,
                    "test_utterance_id": test_ids[index],
                    "relation": relation,
                    "cosine": float(cosine),
                }
                for index, cosine in zip(indices, cosines)
            )
    return pd.DataFrame(rows)


def fixed_pair_cosines(
    enrollment_ids: list[str],
    test_ids: list[str],
    enrollment_vectors: dict,
    test_vectors: dict,
    speaker_of,
    video_of,
) -> pd.DataFrame:
    """Cosines for the same enrollment/test crop pairs. Vectors must already be L2-normalized by the caller."""
    rows = []
    by_speaker_test: dict[str, list[str]] = {}
    for utterance_id in test_ids:
        by_speaker_test.setdefault(speaker_of(utterance_id), []).append(utterance_id)
    for utterance_id in enrollment_ids:
        speaker_id = speaker_of(utterance_id)
        for test_id in by_speaker_test.get(speaker_id, []):
            if video_of(utterance_id) == video_of(test_id):
                continue
            left = np.asarray(enrollment_vectors[utterance_id], dtype=np.float64)
            right = np.asarray(test_vectors[test_id], dtype=np.float64)
            left = left / max(np.linalg.norm(left), 1e-12)
            right = right / max(np.linalg.norm(right), 1e-12)
            rows.append(
                {
                    "speaker_id": speaker_id,
                    "enrollment_utterance_id": utterance_id,
                    "test_utterance_id": test_id,
                    "relation": "within_speaker",
                    "cosine": float(left @ right),
                }
            )
    return pd.DataFrame(rows)


def cosine_pair_table(enrollment: np.ndarray, test: np.ndarray, enrollment_speakers: np.ndarray, test_speakers: np.ndarray) -> pd.DataFrame:
    """Within- and between-speaker cosines for one encoder and one noise condition.

    Rows of ``enrollment`` and ``test`` are already L2-normalized. The pairs are
    the Cartesian product of the supplied crops, which the caller keeps fixed
    across noise conditions.
    """
    left = np.asarray(enrollment, dtype=np.float64)
    right = np.asarray(test, dtype=np.float64)
    left = left / np.maximum(np.linalg.norm(left, axis=1, keepdims=True), 1e-12)
    right = right / np.maximum(np.linalg.norm(right, axis=1, keepdims=True), 1e-12)
    scores = left @ right.T
    same = enrollment_speakers[:, None] == test_speakers[None, :]
    return pd.DataFrame(
        {
            "relation": np.where(same.ravel(), "within_speaker", "between_speaker"),
            "cosine": scores.ravel(),
        }
    )


def _validate_final_predictions(frame: pd.DataFrame, n_test_crops: int) -> None:
    if frame.empty or len(frame[_condition_columns(frame)].drop_duplicates()) != frame["budget"].nunique():
        raise ValueError("Each final prediction file must cover one encoder, regime, noise pool and SNR.")
    if set(frame["budget"]) != {2, 5, 10, 20}:
        raise ValueError("A final prediction file is missing enrollment budgets.")
    seeds = {-1} if frame["noise_pool"].iloc[0] == "original" else {0, 1, 2}
    methods = {"centroid", "logistic_regression", "linear_svm", "rbf_svm"}
    reference = None
    for _, budget in frame.groupby("budget"):
        cells = budget.groupby(["enrollment_seed", "noise_seed", "classifier"])
        if set(cells.groups) != {(e, n, classifier) for e in range(5) for n in seeds for classifier in methods}:
            raise ValueError("A final prediction file is missing planned enrollment, noise or classifier combinations.")
        for _, cell in cells:
            if len(cell) != n_test_crops or cell["speaker_id"].nunique() != FINAL_DRAW_SIZE:
                raise ValueError("A final prediction cell does not cover the full test set.")
            signature = cell.sort_values("utterance_id")[["utterance_id", "speaker_id", "y_true"]].to_numpy()
            if reference is None:
                reference = signature
            elif not np.array_equal(reference, signature):
                raise ValueError("Test IDs or labels differ between final prediction cells.")


def normalize_snr(value) -> str:
    text = str(value).strip()
    if text.lower() in {"none", "nan"}:
        return "none"
    return f"{float(text):.1f}"


def speaker_count_table(predictions: pd.DataFrame) -> pd.DataFrame:
    """Correct and total test crops for one prediction table.

    The keys match the released ``speaker_counts.csv.gz`` rows: one count per
    classifier, condition, enrollment list, noise assignment, and speaker.
    """
    frame = predictions.copy()
    frame["snr_db"] = frame["snr_db"].map(normalize_snr) if "snr_db" in frame.columns else "none"
    frame["n_correct"] = (frame["y_pred"].astype(str) == frame["y_true"].astype(str)).astype(int)
    keys = [
        "encoder",
        "budget",
        "tuning_rule",
        "noise_pool",
        "snr_db",
        "classifier",
        "enrollment_seed",
        "noise_seed",
        "speaker_id",
    ]
    counts = (
        frame.groupby(keys, dropna=False, sort=False)
        .agg(n_correct=("n_correct", "sum"), n_crops=("n_correct", "size"))
        .reset_index()
    )
    counts["budget"] = counts["budget"].astype(int)
    counts["enrollment_seed"] = counts["enrollment_seed"].astype(int)
    counts["noise_seed"] = counts["noise_seed"].astype(int)
    return counts


def _resample_weights(n_speakers: int, n_resamples: int, seed: int, size: int) -> np.ndarray:
    draws = np.random.default_rng(seed).integers(0, n_speakers, size=(n_resamples, size))
    weights = np.zeros((n_resamples + 1, n_speakers), dtype=np.int32)
    weights[0] = 1
    np.add.at(weights, (np.arange(1, n_resamples + 1)[:, None], draws), 1)
    return weights


def _paired_difference_from_counts(
    counts: pd.DataFrame,
    left: str,
    right: str,
    n_resamples: int = N_RESAMPLES,
    seed: int = BOOTSTRAP_SEED,
    draw_size: int = FINAL_DRAW_SIZE,
) -> tuple[float, float, float]:
    """Point difference and 5th/95th percentiles, in percentage points.

    ``left`` minus ``right``. Speaker draws, crop weights, and the average over
    enrollment lists and noise assignments follow ``_bootstrap_accuracy``.
    """
    index = ["speaker_id", "enrollment_seed", "noise_seed"]
    parts = []
    for name in (left, right):
        part = counts[counts["classifier"].astype(str) == name][index + ["n_correct", "n_crops"]]
        parts.append(part.rename(columns={"n_correct": name, "n_crops": f"{name}_crops"}))
    merged = parts[0].merge(parts[1], on=index, validate="one_to_one")
    if not np.array_equal(merged[f"{left}_crops"].to_numpy(), merged[f"{right}_crops"].to_numpy()):
        raise ValueError(f"{left} and {right} do not share test-crop totals")
    fields = [left, right, "n_crops"]
    grouped = merged.rename(columns={f"{left}_crops": "n_crops"}).groupby(index, sort=True)[fields].sum()
    speakers = grouped.index.get_level_values("speaker_id").unique()
    weights = _resample_weights(len(speakers), n_resamples, seed, draw_size)
    enrollment_averages = []
    for _, enrollment in grouped.groupby(level="enrollment_seed"):
        assignment_averages = []
        for _, assignment in enrollment.groupby(level="noise_seed"):
            per_speaker = assignment.droplevel(["enrollment_seed", "noise_seed"]).reindex(speakers, fill_value=0)
            totals = weights @ per_speaker[fields].to_numpy(dtype=np.int32)
            assignment_averages.append(totals[:, :2] / totals[:, 2, None])
        enrollment_averages.append(np.mean(assignment_averages, axis=0))
    accuracy = np.mean(enrollment_averages, axis=0)
    samples = (accuracy[1:, 0] - accuracy[1:, 1]) * 100.0
    low, high = np.quantile(samples, [0.05, 0.95])
    return float((accuracy[0, 0] - accuracy[0, 1]) * 100.0), float(low), float(high)


CONDITION_COLUMNS = ["encoder", "budget", "tuning_rule", "noise_pool", "snr_db"]
TRAINED_CLASSIFIERS = ("logistic_regression", "linear_svm", "rbf_svm")


def release_intervals(
    counts: pd.DataFrame,
    n_resamples: int = N_RESAMPLES,
    seed: int = BOOTSTRAP_SEED,
    draw_size: int = FINAL_DRAW_SIZE,
) -> pd.DataFrame:
    """Centroid and RBF-minus-linear intervals for every condition in ``counts``.

    One seed-0 draw is shared by every contrast in a condition. The point values
    and percentiles are calculated before any rounding.
    """
    rows = []
    index = ["speaker_id", "enrollment_seed", "noise_seed"]
    names = (*TRAINED_CLASSIFIERS, "centroid")
    for key, subset in counts.groupby(CONDITION_COLUMNS, sort=False):
        values = key if isinstance(key, tuple) else (key,)
        merged = None
        for name in names:
            part = subset[subset["classifier"].astype(str) == name][index + ["n_correct", "n_crops"]]
            part = part.rename(columns={"n_correct": name, "n_crops": f"{name}_crops"})
            merged = part if merged is None else merged.merge(part, on=index, validate="one_to_one")
        crop_columns = [f"{name}_crops" for name in names]
        if merged[crop_columns].nunique(axis=1).max() != 1:
            raise ValueError(f"Classifiers do not share test crops for {values}")
        fields = [*names, "n_crops"]
        grouped = merged.rename(columns={"centroid_crops": "n_crops"}).groupby(index, sort=True)[fields].sum()
        speakers = grouped.index.get_level_values("speaker_id").unique()
        weights = _resample_weights(len(speakers), n_resamples, seed, draw_size)
        enrollment_averages = []
        for _, enrollment in grouped.groupby(level="enrollment_seed"):
            assignment_averages = []
            for _, assignment in enrollment.groupby(level="noise_seed"):
                per_speaker = assignment.droplevel(["enrollment_seed", "noise_seed"]).reindex(speakers, fill_value=0)
                totals = weights @ per_speaker[fields].to_numpy(dtype=np.int32)
                assignment_averages.append(totals[:, :-1] / totals[:, -1, None])
            enrollment_averages.append(np.mean(assignment_averages, axis=0))
        accuracy = np.mean(enrollment_averages, axis=0)
        point = (accuracy[0, :3] - accuracy[0, 3]) * 100.0
        samples = (accuracy[1:, :3] - accuracy[1:, 3:4]) * 100.0
        low, high = np.quantile(samples, [0.05, 0.95], axis=0)
        kernel_point = float((accuracy[0, 2] - accuracy[0, 1]) * 100.0)
        kernel_samples = (accuracy[1:, 2] - accuracy[1:, 1]) * 100.0
        kernel_low, kernel_high = (float(value) for value in np.quantile(kernel_samples, [0.05, 0.95]))
        base = dict(zip(CONDITION_COLUMNS, values))
        for classifier_index, classifier in enumerate(TRAINED_CLASSIFIERS):
            rows.append({
                **base,
                "classifier": classifier,
                "accuracy_difference_pp": float(point[classifier_index]),
                "centroid_difference_low_pp": float(low[classifier_index]),
                "centroid_difference_high_pp": float(high[classifier_index]),
                "centroid_equivalent_within_1pp": bool(low[classifier_index] > -MARGIN_PP and high[classifier_index] < MARGIN_PP),
                "centroid_below_zero": bool(high[classifier_index] < 0.0),
                "centroid_below_minus_one": bool(high[classifier_index] < -MARGIN_PP),
                "rbf_minus_linear_pp": kernel_point,
                "rbf_minus_linear_low_pp": kernel_low,
                "rbf_minus_linear_high_pp": kernel_high,
                "rbf_linear_equivalent_within_1pp": bool(kernel_low > -MARGIN_PP and kernel_high < MARGIN_PP),
            })
    return pd.DataFrame(rows)


def run_paper(config_path: str) -> None:
    from speaker_id.config import load_config, resolve_path

    config = load_config(config_path)
    source = resolve_path(config["predictions"])
    output = resolve_path(config["output_dir"])
    draw_size = config.get("bootstrap_draw_size")
    draw_size = None if draw_size in (None, "scored") else int(draw_size)
    n_resamples = int(config.get("n_resamples", N_RESAMPLES))
    seed = int(config.get("bootstrap_seed", BOOTSTRAP_SEED))
    final = config.get("partition") == "final"
    if final:
        if (draw_size, n_resamples, seed) != (FINAL_DRAW_SIZE, N_RESAMPLES, BOOTSTRAP_SEED):
            raise ValueError("Final reporting requires the bootstrap settings from the analysis plan.")
        completion = json.loads((source / "COMPLETE.json").read_text(encoding="utf-8"))
        files = sorted(source.glob("*.csv.gz"))
        if len(files) != completion["prediction_files"]:
            raise ValueError("The final prediction set is incomplete.")
    else:
        files = [source]

    kernel = []
    baselines = []
    counts = []
    for path in files:
        predictions = pd.read_csv(path, low_memory=False)
        if final:
            _validate_final_predictions(predictions, completion["n_test_crops"])
        kernel.append(equivalence_table(predictions, n_resamples=n_resamples, seed=seed, draw_size=draw_size))
        baselines.append(centroid_contrasts(predictions))
        counts.append(speaker_count_table(predictions))
    equivalence = pd.concat(kernel, ignore_index=True)
    if final and (equivalence["rehearsal"].any() or equivalence.duplicated(_condition_columns(equivalence)).any()):
        raise ValueError("Final reports require complete, unique conditions from the 160-speaker run.")
    output.mkdir(parents=True, exist_ok=True)
    equivalence.to_csv(output / "equivalence.csv", index=False)
    pd.concat(baselines, ignore_index=True).to_csv(output / "centroid_contrasts.csv", index=False)
    pd.concat(counts, ignore_index=True).to_csv(output / "speaker_counts.csv.gz", index=False)
    if config.get("metrics"):
        metrics = pd.read_csv(resolve_path(config["metrics"]), low_memory=False)
        factors = _condition_columns(metrics) + ["classifier"]
        timing_columns = ["fit_seconds", "predict_seconds", "fit_seconds_per_crop", "predict_seconds_per_crop"]
        grouped = metrics.groupby(factors, dropna=False)
        grouped[timing_columns].mean().reset_index().to_csv(output / "backend_timing.csv", index=False)
        grouped[["accuracy", "macro_f1"]].mean().reset_index().to_csv(output / "accuracy.csv", index=False)
    if config.get("geometry"):
        _geometry_histogram(resolve_path(config["geometry"])).to_csv(output / "cosine_histograms.csv", index=False)
    (output / "rehearsal.json").write_text(
        json.dumps(
            {
                "plan_draw_size": FINAL_DRAW_SIZE,
                "applied_draw_size": "speakers_present_in_predictions" if draw_size is None else draw_size,
                "rehearsal": bool(equivalence["rehearsal"].any()) if not equivalence.empty else False,
                "n_resamples": n_resamples,
                "bootstrap_seed": seed,
                "equivalence_margin_pp": MARGIN_PP,
                "interval": "paired_speaker_bootstrap_90",
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"paper tables wrote {output}", flush=True)


def _geometry_histogram(path: Path) -> pd.DataFrame:
    columns = ["encoder", "noise_pool", "snr_db", "relation"]
    bins = np.linspace(-1.0, 1.0, 101)
    totals: dict[tuple, np.ndarray] = {}
    for chunk in pd.read_csv(path, usecols=columns + ["cosine"], dtype={"snr_db": str}, chunksize=200_000):
        for key, group in chunk.groupby(columns, dropna=False):
            counts, _ = np.histogram(group["cosine"].clip(-1.0, 1.0), bins=bins)
            if key in totals:
                totals[key] += counts
            else:
                totals[key] = counts
    rows = []
    for key, counts in sorted(totals.items()):
        counts_total = int(counts.sum())
        for left, right, count in zip(bins[:-1], bins[1:], counts):
            rows.append({
                **dict(zip(columns, key)),
                "cosine_left": left,
                "cosine_right": right,
                "count": count,
                "fraction": count / counts_total,
            })
    return pd.DataFrame(rows)
