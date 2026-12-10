"""Regenerate the paper tables and figures from the saved final results.

This command does not read audio, noise, checkpoints, or per-clip predictions.
It rebuilds the 512-row condition table, checks the paired intervals against
the shipped speaker counts, and writes the figures.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

CONDITION = ["encoder", "budget", "tuning_rule", "noise_pool", "snr_db"]
IDENTITY = CONDITION + ["classifier"]
TRAINED = ["logistic_regression", "linear_svm", "rbf_svm"]
CENTROID_COLUMNS = [
    "centroid_difference_low_pp",
    "centroid_difference_high_pp",
    "centroid_equivalent_within_1pp",
    "centroid_interval",
]
# Revised manuscript Table II, in logistic / linear / RBF order.
TABLE_II = {
    "logistic_regression": (90, 49, 5),
    "linear_svm": (72, 76, 15),
    "rbf_svm": (80, 61, 7),
}
KERNEL = [
    "rbf_minus_linear_pp",
    "rbf_minus_linear_low_pp",
    "rbf_minus_linear_high_pp",
    "rbf_linear_equivalent_within_1pp",
    "rbf_accuracy",
    "linear_accuracy",
    "relative_error_reduction_vs_linear_pct",
    "n_resamples",
    "bootstrap_seed",
    "draw_size",
    "margin_pp",
    "rbf_minus_linear_interval",
]


def _read(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path, dtype={"snr_db": str})
    if "budget" in frame.columns:
        frame["budget"] = frame["budget"].astype(int)
    if "snr_db" in frame.columns:
        frame["snr_db"] = frame["snr_db"].astype(str)
    return frame


def rebuild_table(paper: Path) -> pd.DataFrame:
    accuracy = _read(paper / "accuracy.csv")
    timing = _read(paper / "backend_timing.csv")
    equivalence = _read(paper / "equivalence.csv")
    contrasts = _read(paper / "centroid_contrasts.csv")
    table = accuracy.merge(timing, on=IDENTITY, validate="one_to_one")
    table = table.merge(
        contrasts[IDENTITY + ["accuracy_difference_pp", "relative_error_reduction_pct", "centroid_accuracy_pp", "reference"]],
        on=IDENTITY,
        how="left",
        validate="one_to_one",
    )
    kernel = equivalence[CONDITION + [
        "delta_accuracy_pp",
        "interval_low_pp",
        "interval_high_pp",
        "equivalent_within_1pp",
        "rbf_accuracy",
        "linear_accuracy",
        "relative_error_reduction_vs_linear_pct",
        "n_resamples",
        "bootstrap_seed",
        "draw_size",
        "margin_pp",
    ]].rename(columns={
        "delta_accuracy_pp": "rbf_minus_linear_pp",
        "interval_low_pp": "rbf_minus_linear_low_pp",
        "interval_high_pp": "rbf_minus_linear_high_pp",
        "equivalent_within_1pp": "rbf_linear_equivalent_within_1pp",
    })
    table = table.merge(kernel, on=CONDITION, how="left", validate="many_to_one")
    table["rbf_minus_linear_interval"] = "paired_speaker_bootstrap_90"
    return table.sort_values(IDENTITY).reset_index(drop=True)


def _intervals_from_counts(counts: pd.DataFrame) -> pd.DataFrame:
    """Same crop-weighted speaker bootstrap as ``speaker_id.paper._bootstrap_accuracy``."""
    rows = []
    for key, subset in counts.groupby(CONDITION, sort=False):
        values = key if isinstance(key, tuple) else (key,)
        parts = {}
        for name, label in (("rbf_svm", "rbf"), ("linear_svm", "linear")):
            part = subset[subset["classifier"] == name][
                ["speaker_id", "enrollment_seed", "noise_seed", "n_correct", "n_crops"]
            ]
            parts[label] = part.rename(columns={"n_correct": f"{label}_correct", "n_crops": f"{label}_crops"})
        merged = parts["rbf"].merge(
            parts["linear"],
            on=["speaker_id", "enrollment_seed", "noise_seed"],
            validate="one_to_one",
        )
        if not np.array_equal(merged["rbf_crops"].to_numpy(), merged["linear_crops"].to_numpy()):
            raise RuntimeError(f"RBF and linear crop counts differ for {values}")
        grouped = (
            merged.rename(columns={"rbf_crops": "n_crops"})
            .groupby(["speaker_id", "enrollment_seed", "noise_seed"], sort=True)[
                ["rbf_correct", "linear_correct", "n_crops"]
            ]
            .sum()
        )
        speakers = grouped.index.get_level_values("speaker_id").unique()
        draws = np.random.default_rng(0).integers(0, len(speakers), size=(10000, 160))
        weights = np.zeros((10001, len(speakers)), dtype=np.int32)
        weights[0] = 1
        np.add.at(weights, (np.arange(1, 10001)[:, None], draws), 1)
        enrollment_averages = []
        for _, enrollment in grouped.groupby(level="enrollment_seed"):
            assignment_averages = []
            for _, assignment in enrollment.groupby(level="noise_seed"):
                per_speaker = assignment.droplevel(["enrollment_seed", "noise_seed"]).reindex(speakers, fill_value=0)
                totals = weights @ per_speaker[["rbf_correct", "linear_correct", "n_crops"]].to_numpy(dtype=np.int32)
                assignment_averages.append(totals[:, :2] / totals[:, 2, None])
            enrollment_averages.append(np.mean(assignment_averages, axis=0))
        accuracy = np.mean(enrollment_averages, axis=0)
        samples = (accuracy[1:, 0] - accuracy[1:, 1]) * 100.0
        low, high = np.quantile(samples, [0.05, 0.95])
        rows.append({
            **dict(zip(CONDITION, values)),
            "check_delta_pp": (accuracy[0, 0] - accuracy[0, 1]) * 100.0,
            "check_low_pp": float(low),
            "check_high_pp": float(high),
        })
    return pd.DataFrame(rows)


def _centroid_intervals(counts: pd.DataFrame) -> pd.DataFrame:
    """Paired 90% intervals for each trained classifier minus the centroid.

    The speaker draws match ``_intervals_from_counts``: 10,000 resamples, seed 0,
    draw size 160, and the same sampled speakers on both sides of the contrast.
    Enrollment lists and noise assignments are averaged inside each draw.
    """
    rows = []
    index_columns = ["speaker_id", "enrollment_seed", "noise_seed"]
    for key, subset in counts.groupby(CONDITION, sort=False):
        values = key if isinstance(key, tuple) else (key,)
        merged = None
        for name in ["centroid", *TRAINED]:
            part = subset[subset["classifier"] == name][index_columns + ["n_correct", "n_crops"]]
            part = part.rename(columns={"n_correct": name, "n_crops": f"{name}_crops"})
            merged = part if merged is None else merged.merge(part, on=index_columns, validate="one_to_one")
        crop_columns = [f"{name}_crops" for name in ["centroid", *TRAINED]]
        if not np.all(merged[crop_columns].nunique(axis=1) == 1):
            raise RuntimeError(f"Classifiers do not share test-crop counts for {values}")
        fields = [*TRAINED, "centroid", "n_crops"]
        grouped = (
            merged.rename(columns={"centroid_crops": "n_crops"})
            .groupby(index_columns, sort=True)[fields]
            .sum()
        )
        speakers = grouped.index.get_level_values("speaker_id").unique()
        draws = np.random.default_rng(0).integers(0, len(speakers), size=(10000, 160))
        weights = np.zeros((10001, len(speakers)), dtype=np.int32)
        weights[0] = 1
        np.add.at(weights, (np.arange(1, 10001)[:, None], draws), 1)
        enrollment_averages = []
        for _, enrollment in grouped.groupby(level="enrollment_seed"):
            assignment_averages = []
            for _, assignment in enrollment.groupby(level="noise_seed"):
                per_speaker = assignment.droplevel(["enrollment_seed", "noise_seed"]).reindex(speakers, fill_value=0)
                totals = weights @ per_speaker[fields].to_numpy(dtype=np.int32)
                assignment_averages.append(totals[:, :4] / totals[:, 4, None])
            enrollment_averages.append(np.mean(assignment_averages, axis=0))
        accuracy = np.mean(enrollment_averages, axis=0)
        samples = (accuracy[1:, :3] - accuracy[1:, 3:4]) * 100.0
        low, high = np.quantile(samples, [0.05, 0.95], axis=0)
        point = (accuracy[0, :3] - accuracy[0, 3]) * 100.0
        for index, classifier in enumerate(TRAINED):
            rows.append({
                **dict(zip(CONDITION, values)),
                "classifier": classifier,
                "check_centroid_difference_pp": float(point[index]),
                "check_centroid_low_pp": float(low[index]),
                "check_centroid_high_pp": float(high[index]),
                "check_centroid_equivalent": bool(low[index] > -1.0 and high[index] < 1.0),
                "check_below_zero": bool(high[index] < 0.0),
                "check_below_minus_one": bool(high[index] < -1.0),
            })
    return pd.DataFrame(rows)


def _manuscript_centroid_checks(checked: pd.DataFrame) -> None:
    for classifier, (equivalent, below_zero, below_minus_one) in TABLE_II.items():
        part = checked[checked["classifier"] == classifier]
        found = (int(part["check_centroid_equivalent"].sum()), int(part["check_below_zero"].sum()), int(part["check_below_minus_one"].sum()))
        if found != (equivalent, below_zero, below_minus_one):
            raise RuntimeError(f"{classifier} Table II counts are {found}, expected {(equivalent, below_zero, below_minus_one)}.")
    example = checked[
        (checked["encoder"] == "ecapa_vox2")
        & (checked["budget"] == 20)
        & (checked["tuning_rule"] == "primary_settings_on_heldout_demand")
        & (checked["noise_pool"] == "demand_test")
        & (checked["snr_db"] == "0.0")
        & (checked["classifier"] == "rbf_svm")
    ]
    if len(example) != 1:
        raise RuntimeError("The held-out DEMAND worked example is missing.")
    row = example.iloc[0]
    rounded = (
        round(row["check_centroid_difference_pp"], 2),
        round(row["check_centroid_low_pp"], 2),
        round(row["check_centroid_high_pp"], 2),
    )
    if rounded != (-0.53, -0.93, -0.11):
        raise RuntimeError(f"Held-out DEMAND RBF-minus-centroid example rounds to {rounded}.")


def _check(table: pd.DataFrame, saved: pd.DataFrame, counts: pd.DataFrame) -> None:
    if len(table) != 512 or table.groupby(CONDITION).ngroups != 128:
        raise RuntimeError(f"Expected 512 rows and 128 conditions, found {len(table)} rows.")
    if set(table["classifier"]) != {"centroid", "logistic_regression", "linear_svm", "rbf_svm"}:
        raise RuntimeError("A classifier is missing from the condition table.")
    compared = table.merge(saved, on=IDENTITY, suffixes=("", "_saved"), validate="one_to_one")
    for column in ("accuracy", "macro_f1", "accuracy_difference_pp", "rbf_minus_linear_pp", "rbf_minus_linear_low_pp", "rbf_minus_linear_high_pp"):
        gap = (compared[column] - compared[f"{column}_saved"]).abs()
        if gap.max() > 1e-9:
            raise RuntimeError(f"{column} does not match the saved paper table.")
    trained = table[table["classifier"] != "centroid"]
    reconstructed = trained["centroid_accuracy_pp"] + trained["accuracy_difference_pp"]
    if (reconstructed - trained["accuracy"] * 100).abs().max() > 1e-6:
        raise RuntimeError("Centroid contrasts do not match top-1 accuracy.")
    checked = _intervals_from_counts(counts).merge(table[CONDITION + ["rbf_minus_linear_pp", "rbf_minus_linear_low_pp", "rbf_minus_linear_high_pp"]].drop_duplicates(), on=CONDITION)
    if len(checked) != 128:
        raise RuntimeError("Speaker counts do not cover every condition.")
    worst = np.max(np.abs(np.column_stack([
        checked["check_delta_pp"] - checked["rbf_minus_linear_pp"],
        checked["check_low_pp"] - checked["rbf_minus_linear_low_pp"],
        checked["check_high_pp"] - checked["rbf_minus_linear_high_pp"],
    ])))
    if worst > 1e-8:
        raise RuntimeError(f"Speaker counts do not reproduce the saved RBF-minus-linear intervals (max abs error {worst}).")
    centroid = _centroid_intervals(counts)
    if len(centroid) != 384:
        raise RuntimeError(f"Expected 384 trained-classifier centroid intervals, found {len(centroid)}.")
    compared_centroid = centroid.merge(
        saved[saved["classifier"] != "centroid"],
        on=IDENTITY,
        validate="one_to_one",
    )
    centroid_gap = np.max(np.abs(np.column_stack([
        compared_centroid["check_centroid_difference_pp"] - compared_centroid["accuracy_difference_pp"],
        compared_centroid["check_centroid_low_pp"] - compared_centroid["centroid_difference_low_pp"],
        compared_centroid["check_centroid_high_pp"] - compared_centroid["centroid_difference_high_pp"],
    ])))
    if centroid_gap > 1e-8:
        raise RuntimeError(f"Speaker counts do not reproduce the saved centroid intervals (max abs error {centroid_gap}).")
    saved_flag = compared_centroid["centroid_equivalent_within_1pp"].astype("boolean")
    if not saved_flag.equals(compared_centroid["check_centroid_equivalent"].astype("boolean")):
        raise RuntimeError("Saved centroid equivalence flags do not match the recomputed intervals.")
    if saved.loc[saved["classifier"] == "centroid", "centroid_difference_low_pp"].notna().any():
        raise RuntimeError("A centroid row has a centroid-contrast interval.")
    _manuscript_centroid_checks(centroid)


def _snr_label(value: str) -> str:
    return "original" if value == "none" else f"{float(value):.0f} dB"


def _condition_label(row: pd.Series) -> str:
    return f"{row.encoder} | {row.tuning_rule} | {row.noise_pool} | {_snr_label(row.snr_db)} | N={int(row.budget)}"


def _centroid_forest(frame: pd.DataFrame, path: Path, title: str) -> None:
    labeled = frame.copy()
    labeled["_label"] = labeled.apply(_condition_label, axis=1)
    conditions = list(dict.fromkeys(labeled.sort_values(CONDITION)["_label"]))
    positions = {label: index for index, label in enumerate(conditions)}
    offsets = {"logistic_regression": -0.22, "linear_svm": 0.0, "rbf_svm": 0.22}
    colors = {"logistic_regression": "#0072B2", "linear_svm": "#E69F00", "rbf_svm": "#009E73"}
    height = max(4.0, 0.32 * len(conditions) + 1.4)
    figure, axis = plt.subplots(figsize=(10, height))
    axis.axvline(-1, color="0.6", linestyle="--", linewidth=0.8)
    axis.axvline(0, color="0.4", linewidth=0.8)
    axis.axvline(1, color="0.6", linestyle="--", linewidth=0.8)
    for classifier in TRAINED:
        subset = labeled[labeled["classifier"] == classifier]
        center = subset["accuracy_difference_pp"].to_numpy()
        y = np.array([positions[label] + offsets[classifier] for label in subset["_label"]])
        low = center - subset["centroid_difference_low_pp"].to_numpy()
        high = subset["centroid_difference_high_pp"].to_numpy() - center
        axis.errorbar(
            center, y, xerr=[low, high], fmt="o", label=classifier, color=colors[classifier],
            ecolor=colors[classifier], elinewidth=1, capsize=2, markersize=3,
        )
    axis.set_yticks(np.arange(len(conditions)))
    axis.set_yticklabels(conditions, fontsize=7 if len(conditions) <= 20 else 5)
    axis.set_xlabel("Trained back end minus cosine centroid (percentage points)")
    axis.set_title(title, fontsize=11)
    axis.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), fontsize=8, frameon=False, borderaxespad=0.0)
    figure.tight_layout()
    figure.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(figure)


def _forest(frame: pd.DataFrame, path: Path, title: str) -> None:
    labeled = frame.copy()
    labeled["_label"] = labeled.apply(_condition_label, axis=1)
    conditions = list(dict.fromkeys(labeled.sort_values(CONDITION)["_label"]))
    height = max(4.0, 0.22 * len(conditions) + 1.2)
    figure, axis = plt.subplots(figsize=(10, height))
    ordered = labeled.drop_duplicates(CONDITION).set_index("_label").loc[conditions]
    center = ordered["rbf_minus_linear_pp"].to_numpy()
    low = center - ordered["rbf_minus_linear_low_pp"].to_numpy()
    high = ordered["rbf_minus_linear_high_pp"].to_numpy() - center
    axis.errorbar(center, np.arange(len(conditions)), xerr=[low, high], fmt="o", color="black", ecolor="0.45", elinewidth=1, capsize=2, markersize=3)
    axis.axvline(-1, color="0.6", linestyle="--", linewidth=0.8)
    axis.axvline(1, color="0.6", linestyle="--", linewidth=0.8)
    axis.set_xlabel("RBF minus linear SVM (percentage points)")
    axis.set_yticks(np.arange(len(conditions)))
    axis.set_yticklabels(conditions, fontsize=6)
    axis.set_title(title, fontsize=11)
    figure.tight_layout()
    figure.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(figure)


def _histograms(histograms: pd.DataFrame, path: Path) -> None:
    chosen = histograms[
        ((histograms["noise_pool"] == "original") & (histograms["snr_db"] == "none"))
        | ((histograms["noise_pool"] == "demand_all") & (histograms["snr_db"].isin(["0.0", "20.0"])))
        | ((histograms["noise_pool"] == "musan_noise") & (histograms["snr_db"] == "0.0"))
    ]
    encoders = ["ecapa2", "ecapa_vox2"]
    panels = [("original", "none"), ("demand_all", "0.0"), ("demand_all", "20.0"), ("musan_noise", "0.0")]
    figure, axes = plt.subplots(len(encoders), len(panels), figsize=(12, 6), sharex=True, sharey=True)
    for row, encoder in enumerate(encoders):
        for column, (pool, snr) in enumerate(panels):
            axis = axes[row, column]
            part = chosen[(chosen.encoder == encoder) & (chosen.noise_pool == pool) & (chosen.snr_db == snr)]
            for relation, color in (("within_speaker", "#0072B2"), ("between_speaker", "#D55E00")):
                curve = part[part.relation == relation].sort_values("cosine_left")
                centers = (curve["cosine_left"] + curve["cosine_right"]) / 2
                axis.plot(centers, curve["fraction"], color=color, label=relation.replace("_", " "))
            axis.set_title(f"{encoder}, {pool}, {_snr_label(snr)}", fontsize=8)
            if row == len(encoders) - 1:
                axis.set_xlabel("Cosine similarity")
            if column == 0:
                axis.set_ylabel("Bin fraction")
    axes[0, 0].legend(fontsize=7)
    figure.tight_layout()
    figure.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", default="results/paper")
    args = parser.parse_args()
    paper = Path(args.results)
    table = rebuild_table(paper)
    saved = _read(paper / "per_condition_results.csv").sort_values(IDENTITY).reset_index(drop=True)
    counts = _read(paper / "speaker_counts.csv.gz")
    counts["classifier"] = counts["classifier"].astype(str)
    _check(table, saved, counts)
    figures = paper / "figures"
    figures.mkdir(exist_ok=True)
    for stale in ("centroid_forest_budget20.png", "centroid_forest_all_budgets.png"):
        (figures / stale).unlink(missing_ok=True)
    # Table I: both encoders, budgets 2/5/10/20, original audio and full-pool DEMAND at 0 dB,
    # settings selected on original audio.
    figure1 = saved[
        (saved["tuning_rule"] == "primary_familiar_demand")
        & (saved["classifier"] != "centroid")
        & (
            ((saved["noise_pool"] == "original") & (saved["snr_db"] == "none"))
            | ((saved["noise_pool"] == "demand_all") & (saved["snr_db"] == "0.0"))
        )
    ].copy()
    if len(figure1) != 48 or figure1.groupby(CONDITION).ngroups != 16:
        raise RuntimeError(f"Figure 1 should contain 48 intervals in 16 conditions, found {len(figure1)}.")
    _centroid_forest(
        figure1.sort_values(CONDITION),
        figures / "centroid_forest_figure1.png",
        "Figure 1: trained back end minus cosine centroid",
    )
    full = saved[saved["classifier"] != "centroid"].sort_values(CONDITION)
    _centroid_forest(
        full,
        figures / "centroid_forest_all_conditions.png",
        "All conditions: trained back end minus cosine centroid",
    )
    kernel = table.drop_duplicates(CONDITION).sort_values(CONDITION)
    _forest(
        kernel,
        figures / "rbf_minus_linear_forest.png",
        "RBF minus linear SVM, 90% paired speaker-bootstrap interval",
    )
    _histograms(_read(paper / "cosine_histograms.csv"), figures / "cosine_similarity_histograms.png")
    equivalent = int(kernel["rbf_linear_equivalent_within_1pp"].sum())
    if equivalent != 117:
        raise RuntimeError(f"Expected 117 RBF-minus-linear intervals inside ±1 percentage point, found {equivalent}.")
    print(
        f"paper figures wrote {figures} ({len(saved)} rows, {kernel.shape[0]} conditions, "
        f"{equivalent} RBF-linear intervals inside ±1 percentage point; "
        f"centroid Table II logistic/linear/RBF equivalent 90/72/80)",
        flush=True,
    )


if __name__ == "__main__":
    main()
