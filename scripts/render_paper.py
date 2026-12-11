"""Regenerate the manuscript tables and figures from saved results.

The command reads one results directory and writes a different directory.
It does not read audio, checkpoints, or per-clip predictions, and it does not
fall back to the historical speaker counts when another results directory is
requested.
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
matplotlib.rcParams["pdf.fonttype"] = 42
matplotlib.rcParams["ps.fonttype"] = 42
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from speaker_id.paper import CONDITION_COLUMNS, TRAINED_CLASSIFIERS, release_intervals

CONDITION = CONDITION_COLUMNS
IDENTITY = CONDITION + ["classifier"]
CLASSIFIER_ORDER = ["centroid", *TRAINED_CLASSIFIERS]
CLASSIFIER_LABELS = {
    "centroid": "Centroid",
    "logistic_regression": "Logistic",
    "linear_svm": "Linear SVM",
    "rbf_svm": "RBF SVM",
}
ENCODER_LABELS = {"ecapa2": "ECAPA2", "ecapa_vox2": "ECAPA-TDNN"}
ENCODER_ORDER = ["ecapa2", "ecapa_vox2"]
COLORS = {"logistic_regression": "#0072B2", "linear_svm": "#E69F00", "rbf_svm": "#009E73"}
REQUIRED = (
    "accuracy.csv",
    "backend_timing.csv",
    "centroid_contrasts.csv",
    "equivalence.csv",
    "cosine_histograms.csv",
    "speaker_counts.csv.gz",
)
SLICES = [
    ("primary_familiar_demand", "original", "none", "Original"),
    ("primary_familiar_demand", "demand_all", "0.0", "DEMAND 0 dB"),
    ("primary_familiar_demand", "demand_all", "10.0", "DEMAND 10 dB"),
    ("primary_familiar_demand", "demand_all", "20.0", "DEMAND 20 dB"),
    ("primary_settings_on_heldout_demand", "demand_test", "0.0", "Held-out DEMAND 0 dB"),
    ("primary_settings_on_heldout_demand", "demand_test", "10.0", "Held-out DEMAND 10 dB"),
    ("primary_settings_on_heldout_demand", "demand_test", "20.0", "Held-out DEMAND 20 dB"),
    ("secondary_noisy_validation", "demand_test", "0.0", "Secondary held-out 0 dB"),
    ("secondary_noisy_validation", "demand_test", "10.0", "Secondary held-out 10 dB"),
    ("secondary_noisy_validation", "demand_test", "20.0", "Secondary held-out 20 dB"),
    ("musan_primary", "musan_noise", "0.0", "MUSAN 0 dB"),
    ("musan_primary", "musan_noise", "10.0", "MUSAN 10 dB"),
    ("musan_primary", "musan_noise", "20.0", "MUSAN 20 dB"),
    ("musan_secondary", "musan_noise", "0.0", "Secondary MUSAN 0 dB"),
    ("musan_secondary", "musan_noise", "10.0", "Secondary MUSAN 10 dB"),
    ("musan_secondary", "musan_noise", "20.0", "Secondary MUSAN 20 dB"),
]
TABLE_I_SLICES = {("original", "none"), ("demand_all", "0.0")}
PDF_DATE = datetime(2026, 12, 11, tzinfo=timezone.utc)
WINS = {
    "logistic_regression": (41, 86, 1),
    "linear_svm": (24, 104, 0),
    "rbf_svm": (27, 100, 1),
}
TABLE_II = {
    "logistic_regression": (90, 49, 5),
    "linear_svm": (72, 76, 15),
    "rbf_svm": (80, 61, 7),
}


def load_tables(results: Path) -> dict[str, pd.DataFrame]:
    missing = [name for name in REQUIRED if not (results / name).is_file()]
    if missing:
        raise FileNotFoundError(
            f"{results} is missing {', '.join(missing)}. "
            "Speaker counts must be produced from the predictions being reported."
        )
    tables = {}
    for name in REQUIRED:
        frame = pd.read_csv(results / name, dtype={"snr_db": str})
        if "budget" in frame.columns:
            frame["budget"] = frame["budget"].astype(int)
        if "snr_db" in frame.columns:
            frame["snr_db"] = frame["snr_db"].map(lambda value: "none" if str(value) == "none" else f"{float(value):.1f}")
        tables[name] = frame
    return tables


def assemble(tables: dict[str, pd.DataFrame], intervals: pd.DataFrame) -> pd.DataFrame:
    accuracy = tables["accuracy.csv"]
    timing = tables["backend_timing.csv"]
    contrasts = tables["centroid_contrasts.csv"]
    equivalence = tables["equivalence.csv"]
    table = accuracy.merge(timing, on=IDENTITY, validate="one_to_one")
    table = table.merge(
        contrasts[IDENTITY + ["accuracy_difference_pp", "relative_error_reduction_pct", "centroid_accuracy_pp", "reference"]],
        on=IDENTITY,
        how="left",
        validate="one_to_one",
    )
    kernel = equivalence[CONDITION + [
        "delta_accuracy_pp", "interval_low_pp", "interval_high_pp", "equivalent_within_1pp",
        "rbf_accuracy", "linear_accuracy", "relative_error_reduction_vs_linear_pct",
        "n_resamples", "bootstrap_seed", "draw_size", "margin_pp",
    ]].rename(columns={
        "delta_accuracy_pp": "rbf_minus_linear_pp",
        "interval_low_pp": "rbf_minus_linear_low_pp",
        "interval_high_pp": "rbf_minus_linear_high_pp",
        "equivalent_within_1pp": "rbf_linear_equivalent_within_1pp",
    })
    table = table.merge(kernel, on=CONDITION, how="left", validate="many_to_one")
    table["rbf_minus_linear_interval"] = "paired_speaker_bootstrap_90"
    trained = intervals[IDENTITY + [
        "centroid_difference_low_pp", "centroid_difference_high_pp", "centroid_equivalent_within_1pp",
    ]]
    table = table.merge(trained, on=IDENTITY, how="left", validate="one_to_one")
    table["centroid_interval"] = pd.NA
    table.loc[table["classifier"] != "centroid", "centroid_interval"] = "paired_speaker_bootstrap_90"
    return table.sort_values(IDENTITY).reset_index(drop=True)


def _fail(checks: list[dict], name: str, detail: str) -> None:
    checks.append({"name": name, "status": "fail", "detail": detail})


def _ok(checks: list[dict], name: str, detail: str) -> None:
    checks.append({"name": name, "status": "pass", "detail": detail})


def _max_gap(frame: pd.DataFrame, left: str, right: str) -> float:
    return float((frame[left] - frame[right]).abs().max())


def check_intervals(table: pd.DataFrame, intervals: pd.DataFrame, reference: pd.DataFrame | None, checks: list[dict]) -> None:
    merged = intervals.merge(table[table["classifier"] != "centroid"], on=IDENTITY, suffixes=("_count", "_saved"))
    point_gap = _max_gap(merged, "accuracy_difference_pp_count", "accuracy_difference_pp_saved")
    kernel_gap = _max_gap(merged.drop_duplicates(CONDITION), "rbf_minus_linear_pp_count", "rbf_minus_linear_pp_saved")
    if point_gap > 1e-8 or kernel_gap > 1e-8:
        _fail(checks, "interval_point_estimates", f"centroid gap {point_gap}, kernel gap {kernel_gap}")
    else:
        _ok(checks, "interval_point_estimates", "full-precision point estimates match the saved tables")
    if reference is None:
        checks.append({"name": "published_interval_endpoints", "status": "not_run", "detail": "no per_condition_results.csv in the requested results directory"})
        return
    compared = intervals.merge(reference[reference["classifier"] != "centroid"], on=IDENTITY, suffixes=("_count", "_csv"))
    endpoint_gap = max(
        _max_gap(compared, "accuracy_difference_pp_count", "accuracy_difference_pp_csv"),
        _max_gap(compared, "centroid_difference_low_pp_count", "centroid_difference_low_pp_csv"),
        _max_gap(compared, "centroid_difference_high_pp_count", "centroid_difference_high_pp_csv"),
        _max_gap(compared.drop_duplicates(CONDITION), "rbf_minus_linear_pp_count", "rbf_minus_linear_pp_csv"),
        _max_gap(compared.drop_duplicates(CONDITION), "rbf_minus_linear_low_pp_count", "rbf_minus_linear_low_pp_csv"),
        _max_gap(compared.drop_duplicates(CONDITION), "rbf_minus_linear_high_pp_count", "rbf_minus_linear_high_pp_csv"),
    )
    n_rows = len(reference)
    n_conditions = reference.groupby(CONDITION).ngroups
    n_trained = int((reference["classifier"] != "centroid").sum())
    kernel = reference.drop_duplicates(CONDITION)
    by_encoder = kernel.groupby("encoder")["rbf_linear_equivalent_within_1pp"].sum().to_dict()
    equivalent = int(kernel["rbf_linear_equivalent_within_1pp"].sum())
    detail = (
        f"rows {n_rows}, trained intervals {n_trained}, kernel intervals {n_conditions}, "
        f"endpoint gap {endpoint_gap}, equivalent {equivalent}, by encoder {by_encoder}"
    )
    expected = n_rows == 512 and n_trained == 384 and n_conditions == 128 and endpoint_gap <= 1e-8 and equivalent == 117
    expected = expected and int(by_encoder.get("ecapa2", 0)) == 64 and int(by_encoder.get("ecapa_vox2", 0)) == 53
    (_ok if expected else _fail)(checks, "published_interval_endpoints", detail)


def check_table_two(intervals: pd.DataFrame, contrasts: pd.DataFrame, checks: list[dict]) -> None:
    for classifier in TRAINED_CLASSIFIERS:
        part = intervals[intervals["classifier"] == classifier]
        found = (
            int(part["centroid_equivalent_within_1pp"].sum()),
            int(part["centroid_below_zero"].sum()),
            int(part["centroid_below_minus_one"].sum()),
        )
        if found != TABLE_II[classifier]:
            _fail(checks, f"table_ii_{classifier}", f"found {found}, expected {TABLE_II[classifier]}")
        else:
            _ok(checks, f"table_ii_{classifier}", f"equivalent/below zero/below -1 pp = {found}")
        point = contrasts[contrasts["classifier"] == classifier]["accuracy_difference_pp"]
        wins = (int((point > 0).sum()), int((point < 0).sum()), int((point == 0).sum()))
        if wins != WINS[classifier]:
            _fail(checks, f"wins_{classifier}", f"found {wins}, expected {WINS[classifier]}")
        else:
            _ok(checks, f"wins_{classifier}", f"wins/losses/ties = {wins}; median {float(point.median())}")


def check_examples(contrasts: pd.DataFrame, equivalence: pd.DataFrame, intervals: pd.DataFrame, checks: list[dict]) -> None:
    gain = contrasts.loc[contrasts["accuracy_difference_pp"].idxmax()]
    gain_text = f"{gain['classifier']} {gain['encoder']} budget {int(gain['budget'])} {gain['tuning_rule']} {gain['noise_pool']} {gain['snr_db']}: {gain['accuracy_difference_pp']}"
    if round(float(gain["accuracy_difference_pp"]), 2) != 0.21:
        _fail(checks, "largest_centroid_gain", gain_text)
    else:
        _ok(checks, "largest_centroid_gain", gain_text)
    kernel = equivalence.loc[equivalence["delta_accuracy_pp"].idxmax()]
    kernel_text = (
        f"{kernel['encoder']} budget {int(kernel['budget'])} {kernel['tuning_rule']} {kernel['noise_pool']} "
        f"{kernel['snr_db']}: {kernel['delta_accuracy_pp']}"
    )
    if round(float(kernel["delta_accuracy_pp"]), 2) != 1.65:
        _fail(checks, "largest_rbf_minus_linear", kernel_text)
    else:
        _ok(checks, "largest_rbf_minus_linear", kernel_text)
    example = intervals[
        (intervals["encoder"] == "ecapa_vox2")
        & (intervals["budget"] == 20)
        & (intervals["tuning_rule"] == "primary_settings_on_heldout_demand")
        & (intervals["noise_pool"] == "demand_test")
        & (intervals["snr_db"] == "0.0")
        & (intervals["classifier"] == "rbf_svm")
    ].iloc[0]
    rounded = (
        round(float(example["accuracy_difference_pp"]), 2),
        round(float(example["centroid_difference_low_pp"]), 2),
        round(float(example["centroid_difference_high_pp"]), 2),
    )
    text = f"{example['accuracy_difference_pp']} [{example['centroid_difference_low_pp']}, {example['centroid_difference_high_pp']}]"
    if rounded != (-0.53, -0.93, -0.11):
        _fail(checks, "heldout_rbf_minus_centroid", text)
    else:
        _ok(checks, "heldout_rbf_minus_centroid", text)


def check_table_three(table: pd.DataFrame, checks: list[dict]) -> pd.DataFrame:
    keys = ["encoder", "budget", "noise_pool", "snr_db", "classifier"]
    rows = []
    for pool, primary, secondary in (
        ("demand_test", "primary_settings_on_heldout_demand", "secondary_noisy_validation"),
        ("musan_noise", "musan_primary", "musan_secondary"),
    ):
        base = table[(table["noise_pool"] == pool) & (table["tuning_rule"] == primary) & (table["classifier"] != "centroid")]
        other = table[(table["noise_pool"] == pool) & (table["tuning_rule"] == secondary) & (table["classifier"] != "centroid")]
        merged = base[keys + ["accuracy"]].merge(other[keys + ["accuracy"]], on=keys, suffixes=("_primary", "_secondary"))
        if len(merged) != 72:
            _fail(checks, f"table_iii_{pool}", f"expected 72 paired comparisons, found {len(merged)}")
            continue
        for classifier in TRAINED_CLASSIFIERS:
            part = merged[merged["classifier"] == classifier]
            higher = int((part["accuracy_secondary"] > part["accuracy_primary"]).sum())
            equal = int((part["accuracy_secondary"] == part["accuracy_primary"]).sum())
            lower = int((part["accuracy_secondary"] < part["accuracy_primary"]).sum())
            if higher + equal + lower != 24:
                _fail(checks, f"table_iii_{pool}_{classifier}", f"{higher}/{equal}/{lower}")
            else:
                _ok(checks, f"table_iii_{pool}_{classifier}", f"secondary higher/equal/lower {higher}/{equal}/{lower}")
            rows.append({"pool": pool, "classifier": classifier, "higher": higher, "equal": equal, "lower": lower})
    return pd.DataFrame(rows)


def check_timing(table: pd.DataFrame, timing_path: Path, checks: list[dict]) -> None:
    fit_crops = table["fit_seconds"] / table["fit_seconds_per_crop"]
    predict_crops = table["predict_seconds"] / table["predict_seconds_per_crop"]
    fit_ok = np.allclose(fit_crops, table["budget"] * 160)
    predict_ok = np.allclose(predict_crops, 2801)
    if fit_ok and predict_ok:
        _ok(checks, "backend_timing_denominator", "fit crops = 160 x budget; predict crops = 2801")
    else:
        _fail(checks, "backend_timing_denominator", f"fit match {bool(fit_ok)}, predict match {bool(predict_ok)}")
    if not timing_path.is_file():
        checks.append({"name": "embedding_timing", "status": "not_run", "detail": f"{timing_path} is not in this checkout"})
        return
    recorded = pd.read_csv(timing_path)
    clean = recorded[recorded["noise_id"] == "clean"].set_index("encoder")
    expected = {"ecapa_vox2": 110.96655008400558, "ecapa2": 7751.482372165992}
    problems = []
    for encoder, seconds in expected.items():
        row = clean.loc[encoder]
        if int(row["n_utterances"]) != 10711 or int(row["cache_misses"]) != 10711 or float(row["seconds"]) != seconds:
            problems.append(encoder)
        elif round(float(row["seconds"]), 2) != round(seconds, 2):
            problems.append(encoder)
    if problems or round(expected["ecapa_vox2"], 2) != 110.97 or round(expected["ecapa2"], 2) != 7751.48:
        _fail(checks, "embedding_timing", f"clean rows differ for {problems or 'rounding'}")
    else:
        _ok(checks, "embedding_timing", "clean rows: 10711 clips; ECAPA-TDNN 110.96655008400558 s; ECAPA2 7751.482372165992 s")


def median_bin(part: pd.DataFrame) -> dict:
    ordered = part.sort_values("cosine_left")
    total = int(ordered["count"].sum())
    position = ordered["count"].cumsum() >= (total / 2)
    row = ordered.loc[position.idxmax()]
    return {
        "cosine_left": float(row["cosine_left"]),
        "cosine_right": float(row["cosine_right"]),
        "count": int(row["count"]),
        "n_pairs": total,
    }


def check_geometry(histograms: pd.DataFrame, checks: list[dict]) -> pd.DataFrame:
    rows = []
    fraction_gap = []
    for encoder in ENCODER_ORDER:
        for pool, snr in (("original", "none"), ("demand_all", "0.0")):
            for relation in ("within_speaker", "between_speaker"):
                part = histograms[
                    (histograms["encoder"] == encoder)
                    & (histograms["noise_pool"] == pool)
                    & (histograms["snr_db"] == snr)
                    & (histograms["relation"] == relation)
                ]
                fraction_gap.append(abs(float(part["fraction"].sum()) - 1.0))
                edges = np.round(np.linspace(-1.0, 1.0, 101), 10)
                left = np.round(part.sort_values("cosine_left")["cosine_left"].to_numpy(), 10)
                if len(part) != 100 or not np.array_equal(left, edges[:-1]):
                    _fail(checks, f"histogram_bins_{encoder}_{pool}_{relation}", f"{len(part)} bins")
                else:
                    rows.append({"encoder": encoder, "noise_pool": pool, "snr_db": snr, "relation": relation, **median_bin(part)})
    if fraction_gap and max(fraction_gap) <= 1e-8 and len(rows) == 8:
        _ok(checks, "cosine_histogram_normalization", "each relation sums to 1 on 100 bins from -1 to 1")
    elif not any(item["name"].startswith("histogram_bins_") and item["status"] == "fail" for item in checks):
        _fail(checks, "cosine_histogram_normalization", f"max fraction gap {max(fraction_gap) if fraction_gap else 'missing'}")
    return pd.DataFrame(rows)


def _tex(value: float) -> str:
    return f"{round(float(value), 2):.2f}"


def _bold_row(values: list[float]) -> list[str]:
    rendered = [_tex(value) for value in values]
    best = max(rendered)
    return [f"\\textbf{{{text}}}" if text == best else text for text in rendered]


def write_table_one(table: pd.DataFrame, path: Path) -> None:
    selected = table[
        (table["tuning_rule"] == "primary_familiar_demand")
        & (
            ((table["noise_pool"] == "original") & (table["snr_db"] == "none"))
            | ((table["noise_pool"] == "demand_all") & (table["snr_db"] == "0.0"))
        )
    ]
    lines = [
        "% Accuracies are percentages. Bold marks the highest value in the row after rounding to two decimals.",
        "% Ties at the displayed precision are all bold. Values were rounded from full precision with round-half-to-even.",
        "\\begin{tabular}{llrrrr}",
        "Encoder & Budget & Centroid & Logistic & Linear SVM & RBF SVM \\\\",
        "\\hline",
    ]
    for pool, snr, title in (("original", "none", "Original audio"), ("demand_all", "0.0", "Full-pool DEMAND at 0 dB")):
        lines.append(f"\\multicolumn{{6}}{{l}}{{{title}}} \\\\")
        block = selected[(selected["noise_pool"] == pool) & (selected["snr_db"] == snr)]
        for encoder in ENCODER_ORDER:
            for budget in (2, 5, 10, 20):
                row = block[(block["encoder"] == encoder) & (block["budget"] == budget)].set_index("classifier")
                numbers = [float(row.loc[name, "accuracy"]) * 100.0 for name in CLASSIFIER_ORDER]
                cells = " & ".join(_bold_row(numbers))
                lines.append(f"{ENCODER_LABELS[encoder]} & {budget} & {cells} \\\\")
    lines.append("\\end{tabular}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_table_two(contrasts: pd.DataFrame, intervals: pd.DataFrame, path: Path) -> None:
    lines = [
        "% Medians are percentage points, rounded to two decimals from the full-precision median.",
        "% Wins, losses, and ties use the sign of the full-precision difference, before rounding.",
        "\\begin{tabular}{lrrrrrrr}",
        "Classifier & Median & Wins & Losses & Ties & Equivalent & Below 0 & Below $-1$ pp \\\\",
        "\\hline",
    ]
    labels = {"logistic_regression": "Logistic regression", "linear_svm": "Linear SVM", "rbf_svm": "RBF SVM"}
    for classifier in TRAINED_CLASSIFIERS:
        point = contrasts[contrasts["classifier"] == classifier]["accuracy_difference_pp"]
        part = intervals[intervals["classifier"] == classifier]
        lines.append(
            f"{labels[classifier]} & {_tex(point.median())} & {int((point > 0).sum())} & {int((point < 0).sum())} & "
            f"{int((point == 0).sum())} & {int(part['centroid_equivalent_within_1pp'].sum())} & "
            f"{int(part['centroid_below_zero'].sum())} & {int(part['centroid_below_minus_one'].sum())} \\\\"
        )
    lines.append("\\end{tabular}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_table_three(summary: pd.DataFrame, path: Path) -> None:
    lines = [
        "% Higher, equal, and lower compare secondary tuning with original-audio tuning on the same test condition.",
        "% The comparison uses full-precision accuracy. Each cell is one of 24 encoder, budget, and SNR comparisons.",
        "\\begin{tabular}{llrrr}",
        "Pool & Classifier & Higher & Equal & Lower \\\\",
        "\\hline",
    ]
    labels = {"demand_test": "Held-out DEMAND", "musan_noise": "MUSAN", "logistic_regression": "Logistic regression", "linear_svm": "Linear SVM", "rbf_svm": "RBF SVM"}
    for _, row in summary.iterrows():
        lines.append(f"{labels[row['pool']]} & {labels[row['classifier']]} & {int(row['higher'])} & {int(row['equal'])} & {int(row['lower'])} \\\\")
    lines.append("\\end{tabular}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _save(figure, path: Path) -> None:
    figure.savefig(
        path,
        metadata={"Creator": "speaker-id", "CreationDate": PDF_DATE, "ModDate": PDF_DATE},
    )
    plt.close(figure)


def figure_one(table: pd.DataFrame, path: Path) -> None:
    selected = table[
        (table["tuning_rule"] == "primary_familiar_demand")
        & (table["classifier"] != "centroid")
        & (table.apply(lambda row: (row["noise_pool"], row["snr_db"]) in TABLE_I_SLICES, axis=1))
    ]
    figure, axes = plt.subplots(2, 2, figsize=(7.16, 5.8), sharex=True, sharey=True)
    panels = [
        (0, 0, "ecapa2", "original", "none", "ECAPA2, original"),
        (0, 1, "ecapa2", "demand_all", "0.0", "ECAPA2, DEMAND 0 dB"),
        (1, 0, "ecapa_vox2", "original", "none", "ECAPA-TDNN, original"),
        (1, 1, "ecapa_vox2", "demand_all", "0.0", "ECAPA-TDNN, DEMAND 0 dB"),
    ]
    offsets = {"logistic_regression": -0.18, "linear_svm": 0.0, "rbf_svm": 0.18}
    for row_index, column_index, encoder, pool, snr, title in panels:
        axis = axes[row_index, column_index]
        axis.axvspan(-1, 1, color="0.85", zorder=0)
        axis.axvline(0, color="0.45", linewidth=0.6, zorder=1)
        part = selected[(selected["encoder"] == encoder) & (selected["noise_pool"] == pool) & (selected["snr_db"] == snr)]
        for classifier in TRAINED_CLASSIFIERS:
            rows = part[part["classifier"] == classifier].set_index("budget").loc[[2, 5, 10, 20]]
            center = rows["accuracy_difference_pp"].to_numpy()
            y = np.arange(4) + offsets[classifier]
            axis.errorbar(
                center, y,
                xerr=[center - rows["centroid_difference_low_pp"], rows["centroid_difference_high_pp"] - center],
                fmt="o", color=COLORS[classifier], ecolor=COLORS[classifier], markersize=3.5, elinewidth=1,
                capsize=2, label=CLASSIFIER_LABELS[classifier], zorder=2,
            )
        axis.set_yticks(np.arange(4), ["2", "5", "10", "20"])
        axis.set_title(title, fontsize=9)
        if column_index == 0:
            axis.set_ylabel("Enrollment crops")
        if row_index == 1:
            axis.set_xlabel("Minus centroid (pp)")
    axes[0, 1].legend(fontsize=7, frameon=False, loc="upper left", bbox_to_anchor=(1.02, 1))
    figure.tight_layout()
    _save(figure, path)


def figure_two(table: pd.DataFrame, path: Path) -> None:
    kernel = table.drop_duplicates(CONDITION).copy()
    figure, axes = plt.subplots(2, 4, figsize=(7.16, 8.2), sharex=True)
    orange = 0
    for row_index, encoder in enumerate(ENCODER_ORDER):
        for column_index, budget in enumerate((2, 5, 10, 20)):
            axis = axes[row_index, column_index]
            axis.axvspan(-1, 1, color="0.9", zorder=0)
            axis.axvline(0, color="0.55", linewidth=0.5, zorder=1)
            ys, labels = [], []
            for position, (rule, pool, snr, label) in enumerate(SLICES):
                row = kernel[
                    (kernel["encoder"] == encoder) & (kernel["budget"] == budget)
                    & (kernel["tuning_rule"] == rule) & (kernel["noise_pool"] == pool) & (kernel["snr_db"] == snr)
                ].iloc[0]
                color = "#E69F00" if not bool(row["rbf_linear_equivalent_within_1pp"]) else "black"
                orange += int(color != "black")
                center = float(row["rbf_minus_linear_pp"])
                axis.errorbar(
                    center, position,
                    xerr=[[center - float(row["rbf_minus_linear_low_pp"])], [float(row["rbf_minus_linear_high_pp"]) - center]],
                    fmt="o", color=color, ecolor=color, markersize=2.5, elinewidth=0.8, capsize=1.5, zorder=2,
                )
                ys.append(position)
                labels.append(label)
            axis.set_yticks(ys, labels, fontsize=5)
            axis.set_title(f"{ENCODER_LABELS[encoder]}, N={budget}", fontsize=8)
            if row_index == 1:
                axis.set_xlabel("RBF minus linear (pp)", fontsize=7)
    if orange != 11:
        raise RuntimeError(f"Figure 2 marked {orange} non-equivalent conditions; expected 11.")
    figure.tight_layout()
    _save(figure, path)


def figure_three(histograms: pd.DataFrame, path: Path) -> None:
    figure, axes = plt.subplots(2, 2, figsize=(7.16, 4.8), sharex=True, sharey=True)
    panels = [
        (0, 0, "ecapa2", "original", "none", "ECAPA2, original"),
        (0, 1, "ecapa2", "demand_all", "0.0", "ECAPA2, DEMAND 0 dB"),
        (1, 0, "ecapa_vox2", "original", "none", "ECAPA-TDNN, original"),
        (1, 1, "ecapa_vox2", "demand_all", "0.0", "ECAPA-TDNN, DEMAND 0 dB"),
    ]
    for row_index, column_index, encoder, pool, snr, title in panels:
        axis = axes[row_index, column_index]
        part = histograms[(histograms["encoder"] == encoder) & (histograms["noise_pool"] == pool) & (histograms["snr_db"] == snr)]
        for relation, color, label in (
            ("within_speaker", "#0072B2", "Same speaker"),
            ("between_speaker", "#D55E00", "Different speaker"),
        ):
            curve = part[part["relation"] == relation].sort_values("cosine_left")
            axis.step(curve["cosine_left"], curve["fraction"], where="post", color=color, label=label, linewidth=1)
        axis.set_xlim(-1, 1)
        axis.set_title(title, fontsize=9)
        if row_index == 1:
            axis.set_xlabel("Cosine similarity")
        if column_index == 0:
            axis.set_ylabel("Bin fraction")
    axes[0, 1].legend(fontsize=7, frameon=False, loc="upper left", bbox_to_anchor=(1.02, 1))
    figure.tight_layout()
    _save(figure, path)


def supplementary_histograms(histograms: pd.DataFrame, path: Path) -> None:
    panels = [("original", "none"), ("demand_all", "0.0"), ("demand_all", "20.0"), ("musan_noise", "0.0")]
    figure, axes = plt.subplots(2, 4, figsize=(12, 6), sharex=True, sharey=True)
    for row, encoder in enumerate(ENCODER_ORDER):
        for column, (pool, snr) in enumerate(panels):
            axis = axes[row, column]
            part = histograms[(histograms["encoder"] == encoder) & (histograms["noise_pool"] == pool) & (histograms["snr_db"] == snr)]
            for relation, color in (("within_speaker", "#0072B2"), ("between_speaker", "#D55E00")):
                curve = part[part["relation"] == relation].sort_values("cosine_left")
                centers = (curve["cosine_left"] + curve["cosine_right"]) / 2
                axis.plot(centers, curve["fraction"], color=color, label=relation.replace("_", " "))
            axis.set_title(f"{encoder}, {pool}, {snr}", fontsize=8)
    axes[0, 0].legend(fontsize=7)
    figure.suptitle("Supplementary: cosine histograms beyond Figure 3", fontsize=11)
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)


def render(results: Path, output: Path, timing_path: Path) -> list[dict]:
    if results.resolve() == output.resolve():
        raise ValueError("The output directory must be different from the saved results directory.")
    tables = load_tables(results)
    output.mkdir(parents=True, exist_ok=True)
    intervals = release_intervals(tables["speaker_counts.csv.gz"])
    table = assemble(tables, intervals)
    reference_path = results / "per_condition_results.csv"
    reference = pd.read_csv(reference_path, dtype={"snr_db": str}) if reference_path.is_file() else None
    if reference is not None:
        reference["budget"] = reference["budget"].astype(int)
        reference["snr_db"] = reference["snr_db"].map(lambda value: "none" if str(value) == "none" else f"{float(value):.1f}")
    checks: list[dict] = []
    check_intervals(table, intervals, reference, checks)
    check_table_two(intervals, tables["centroid_contrasts.csv"], checks)
    check_examples(tables["centroid_contrasts.csv"], tables["equivalence.csv"], intervals, checks)
    table_three = check_table_three(table, checks)
    check_timing(table, timing_path, checks)
    medians = check_geometry(tables["cosine_histograms.csv"], checks)
    write_table_one(table, output / "table1.tex")
    write_table_two(tables["centroid_contrasts.csv"], intervals, output / "table2.tex")
    write_table_three(table_three, output / "table3.tex")
    figure_one(table, output / "fig1_centroid_compact.pdf")
    figure_two(table, output / "fig2_equivalence.pdf")
    figure_three(tables["cosine_histograms.csv"], output / "fig3_geometry.pdf")
    supplementary_histograms(tables["cosine_histograms.csv"], output / "cosine_histograms_supplementary.png")
    table.to_csv(output / "per_condition_results.csv", index=False)
    medians.to_csv(output / "cosine_median_bins.csv", index=False)
    (output / "checks.json").write_text(json.dumps(checks, indent=2), encoding="utf-8")
    failed = [item for item in checks if item["status"] == "fail"]
    print(f"wrote {output} ({len(checks) - len(failed)} passed, {len(failed)} failed)", flush=True)
    for item in checks:
        print(f"{item['status'].upper()}: {item['name']}: {item['detail']}", flush=True)
    if failed:
        raise SystemExit(1)
    return checks


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", default="results/paper", help="Saved tables and speaker counts for this run")
    parser.add_argument("--output", default="results/reproduced", help="Directory for regenerated tables and figures")
    parser.add_argument("--embedding-timing", default="results/inputs/embedding_timing.csv")
    args = parser.parse_args()
    render(Path(args.results), Path(args.output), Path(args.embedding_timing))


if __name__ == "__main__":
    main()
