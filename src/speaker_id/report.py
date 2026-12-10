"""Aggregate development runs into tables and plots.

Synthetic checks and blocked runs are omitted from the metric tables.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from speaker_id.config import load_config, project_root, resolve_path
from speaker_id.integrity import verify_predictions


def _read_optional_csv(path: Path) -> pd.DataFrame:
    """Read a result table. A centroid-only run stores an empty paired-delta file."""
    if not path.exists() or path.stat().st_size == 0:
        return pd.DataFrame()
    try:
        return pd.read_csv(path)
    except pd.errors.EmptyDataError:
        return pd.DataFrame()


def _canonical_snr(value) -> str:
    text = str(value).strip()
    if text in {"none", "nan", "None", ""}:
        return "none"
    return f"{float(text):.1f}"


def _normalize_factors(frame: pd.DataFrame) -> pd.DataFrame:
    """Keep SNR and noise seed comparable after CSV round-trip."""
    if frame.empty:
        return frame
    frame = frame.copy()
    if "snr_db" in frame.columns:
        frame["snr_db"] = frame["snr_db"].map(_canonical_snr)
    if "noise_seed" in frame.columns:
        frame["noise_seed"] = pd.to_numeric(frame["noise_seed"], errors="coerce").astype("Int64")
    return frame


def _read_metrics(run_dir: Path) -> pd.DataFrame | None:
    metrics_path = run_dir / "metrics.csv"
    blocked = run_dir / "BLOCKED.json"
    if blocked.exists() or not metrics_path.exists():
        return None
    frame = pd.read_csv(metrics_path)
    if frame.empty:
        return None
    return frame


IDENTITY_COLUMNS = ("speaker_set_hash", "test_set_hash", "preprocess_id", "noise_protocol", "tuning_rule")


def identity_columns(frame: pd.DataFrame) -> list[str]:
    """Protocol identity, or nothing when any row is missing it.

    A missing column, a blank, or a null means the table is historical or mixed.
    Mixed tables are not averaged together.
    """
    found = []
    for column in IDENTITY_COLUMNS:
        if column not in frame.columns:
            return []
        values = frame[column]
        if values.isna().any() or (values.astype(str) == "").any():
            return []
        found.append(column)
    return found


def factor_columns(frame: pd.DataFrame) -> list[str]:
    """SNR and noise seed stay in the pool key when every row records them."""
    found = []
    for column in ("noise_seed", "snr_db"):
        if column not in frame.columns:
            continue
        values = frame[column]
        if values.isna().any() or (values.astype(str) == "").any():
            continue
        found.append(column)
    return found


def pool_keys(frame: pd.DataFrame, with_classifier: bool) -> list[str]:
    """Columns that must match before two scored rows can be averaged.

    Historical tables have no protocol identity. Those rows stay inside their
    own run and are not averaged with a later speaker set that reused a noise name.
    """
    identity = identity_columns(frame)
    tail = ["encoder", "noise", "budget"]
    if with_classifier:
        tail = ["encoder", "noise", "classifier", "budget"]
    factors = factor_columns(frame)
    if not identity:
        return ["run_id", *factors, *tail]
    return [*identity, *factors, *tail]


def reconcile_duplicate_cells(metrics: pd.DataFrame, predictions: pd.DataFrame) -> pd.DataFrame:
    """Two runs may claim one cell only when their predictions are the same."""
    identity = identity_columns(metrics)
    if not identity:
        return metrics
    cell = [*identity, "encoder", "noise", "classifier", "budget", "enrollment_seed"]
    missing = [column for column in cell if column not in predictions.columns]
    if missing:
        raise RuntimeError(f"Predictions are missing protocol identity columns: {missing}")
    counts = metrics.groupby(cell, dropna=False)["run_id"].nunique()
    if int(counts.max()) <= 1:
        return metrics
    duplicated = counts[counts > 1]
    for key in duplicated.index:
        values = key if isinstance(key, tuple) else (key,)
        mask = pd.Series(True, index=predictions.index)
        for column, value in zip(cell, values):
            mask &= predictions[column].astype(str) == str(value)
        subset = predictions.loc[mask]
        runs = sorted(subset["run_id"].astype(str).unique())
        base = subset[subset["run_id"].astype(str) == runs[0]].sort_values("utterance_id")
        for other in runs[1:]:
            alt = subset[subset["run_id"].astype(str) == other].sort_values("utterance_id")
            same_ids = base["utterance_id"].astype(str).tolist() == alt["utterance_id"].astype(str).tolist()
            same_pred = base["y_pred"].astype(str).tolist() == alt["y_pred"].astype(str).tolist()
            if not same_ids or not same_pred:
                raise RuntimeError(f"Runs {runs[0]} and {other} claim the same cell with different predictions: {dict(zip(cell, values))}")
    return metrics.sort_values("run_id").drop_duplicates(cell, keep="first")


def _summarize(metrics: pd.DataFrame) -> pd.DataFrame:
    keys = pool_keys(metrics, with_classifier=True)
    return (
        metrics.groupby(keys, as_index=False, dropna=False)
        .agg(
            mean_accuracy=("accuracy", "mean"),
            std_accuracy=("accuracy", "std"),
            mean_macro_f1=("macro_f1", "mean"),
            std_macro_f1=("macro_f1", "std"),
            mean_fit_seconds=("fit_seconds", "mean"),
            n_seeds=("enrollment_seed", "nunique"),
            n_speakers=("n_speakers", "max"),
            n_test=("n_test", "max"),
        )
        .sort_values(keys)
    )


def _summarize_deltas(deltas: pd.DataFrame) -> pd.DataFrame:
    if deltas.empty:
        return deltas
    keys = pool_keys(deltas, with_classifier=False)
    return (
        deltas.groupby(keys, as_index=False, dropna=False)
        .agg(
            mean_delta_accuracy=("delta_accuracy", "mean"),
            std_delta_accuracy=("delta_accuracy", "std"),
            mean_delta_macro_f1=("delta_macro_f1", "mean"),
            std_delta_macro_f1=("delta_macro_f1", "std"),
            n_seeds=("enrollment_seed", "nunique"),
        )
        .sort_values(keys)
    )


def _plot(summary: pd.DataFrame, value: str, error: str, ylabel: str, path: Path, source: str = "") -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if summary.empty:
        return
    noises = list(summary["noise"].unique())
    encoders = list(summary["encoder"].unique())
    fig, axes = plt.subplots(
        len(noises),
        len(encoders),
        figsize=(5.2 * len(encoders), 3.8 * len(noises)),
        squeeze=False,
        sharey=True,
    )
    for row, noise in enumerate(noises):
        for column, encoder in enumerate(encoders):
            axis = axes[row][column]
            part = summary[(summary["noise"] == noise) & (summary["encoder"] == encoder)]
            for classifier, group in part.groupby("classifier"):
                group = group.sort_values("budget")
                yerr = None
                if group["n_seeds"].max() > 1:
                    yerr = group[error].fillna(0.0).to_numpy()
                axis.errorbar(
                    group["budget"],
                    group[value],
                    yerr=yerr,
                    marker="o",
                    capsize=3,
                    label=str(classifier),
                )
            axis.set_title(f"{encoder} / {noise}")
            axis.set_xlabel("Enrollment crops per speaker")
            axis.set_ylabel(ylabel)
            axis.set_xticks(sorted(part["budget"].unique()) if not part.empty else [])
            axis.legend(fontsize=8)
    if source:
        fig.suptitle(source, fontsize=10)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _plot_deltas(summary: pd.DataFrame, path: Path, source: str = "") -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if summary.empty:
        return
    fig, axis = plt.subplots(figsize=(6.5, 4))
    for (encoder, noise), group in summary.groupby(["encoder", "noise"]):
        group = group.sort_values("budget")
        yerr = group["std_delta_accuracy"].fillna(0.0).to_numpy() if group["n_seeds"].max() > 1 else None
        axis.errorbar(
            group["budget"],
            group["mean_delta_accuracy"],
            yerr=yerr,
            marker="o",
            capsize=3,
            label=f"{encoder} / {noise}",
        )
    axis.axhline(0.0, color="black", linewidth=0.8)
    axis.set_xlabel("Enrollment crops per speaker")
    axis.set_ylabel("RBF accuracy minus linear SVM accuracy")
    axis.legend(fontsize=8)
    if source:
        fig.suptitle(source, fontsize=10)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _noise_seed_variation(metrics: pd.DataFrame) -> pd.DataFrame:
    """Spread across noise draws inside one enrollment list. Seed -1 is unmixed audio."""
    if "noise_seed" not in metrics.columns or "snr_db" not in metrics.columns:
        return pd.DataFrame()
    noisy = metrics[pd.to_numeric(metrics["noise_seed"], errors="coerce").fillna(-1).astype(int) != -1]
    if noisy.empty or noisy["noise_seed"].nunique() < 2:
        return pd.DataFrame()
    keys = [
        column
        for column in (*IDENTITY_COLUMNS, "run_id", "encoder", "snr_db", "enrollment_seed", "budget", "classifier")
        if column in noisy.columns
    ]
    return (
        noisy.groupby(keys, as_index=False, dropna=False)
        .agg(
            mean_accuracy=("accuracy", "mean"),
            std_accuracy_noise=("accuracy", "std"),
            mean_macro_f1=("macro_f1", "mean"),
            std_macro_f1_noise=("macro_f1", "std"),
            n_noise_seeds=("noise_seed", "nunique"),
        )
        .sort_values(keys)
    )


def _degradation(metrics: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Original-audio score minus the paired noisy score, one row per seed."""
    original_names = {"clean", "no_added_noise"}
    if "noise" not in metrics.columns or not metrics["noise"].astype(str).isin(original_names).any():
        return pd.DataFrame(), pd.DataFrame()
    noisy = metrics[~metrics["noise"].astype(str).isin(original_names)]
    if noisy.empty:
        return pd.DataFrame(), pd.DataFrame()
    keys = [
        column
        for column in (*IDENTITY_COLUMNS, "run_id", "encoder", "enrollment_seed", "budget", "classifier")
        if column in metrics.columns
    ]
    clean = metrics[metrics["noise"].astype(str).isin(original_names)]
    merged = clean.merge(noisy, on=keys, suffixes=("_original", "_noisy"))
    merged["degradation_accuracy"] = merged["accuracy_original"] - merged["accuracy_noisy"]
    merged["degradation_macro_f1"] = merged["macro_f1_original"] - merged["macro_f1_noisy"]
    per_seed = merged[
        [
            *keys,
            "noise_noisy",
            "accuracy_original",
            "accuracy_noisy",
            "degradation_accuracy",
            "macro_f1_original",
            "macro_f1_noisy",
            "degradation_macro_f1",
            "n_test_original",
        ]
    ].rename(columns={"noise_noisy": "noise", "n_test_original": "n_test"})
    group = [column for column in keys if column != "enrollment_seed"] + ["noise"]
    summary = (
        per_seed.groupby(group, as_index=False, dropna=False)
        .agg(
            mean_degradation_accuracy=("degradation_accuracy", "mean"),
            std_degradation_accuracy=("degradation_accuracy", "std"),
            mean_degradation_macro_f1=("degradation_macro_f1", "mean"),
            std_degradation_macro_f1=("degradation_macro_f1", "std"),
            n_seeds=("enrollment_seed", "nunique"),
        )
        .sort_values(group)
    )
    return per_seed, summary


def _tuning_counts(run_dir: Path) -> pd.DataFrame:
    """Crops used to choose settings. These are not the scored enrollment budget."""
    import json

    import yaml

    speakers_path = run_dir / "speakers.json"
    resolved_path = run_dir / "resolved_config.yaml"
    if not speakers_path.exists() or not resolved_path.exists():
        return pd.DataFrame()
    payload = json.loads(speakers_path.read_text(encoding="utf-8"))
    speaker_ids = [str(speaker) for speaker in payload.get("runnable", [])]
    resolved = yaml.safe_load(resolved_path.read_text(encoding="utf-8")) or {}
    protocol = resolved.get("protocol")
    if not speaker_ids or not isinstance(protocol, dict) or "split_seed" not in protocol:
        return pd.DataFrame()
    from speaker_id.config import paths_of, project_root, resolve_path
    from speaker_id.selection import selection_utterances
    from speaker_id.tables import read_table

    manifest_dir = resolve_path(paths_of(resolved)["manifest_dir"], project_root())
    utterances = read_table(manifest_dir / "utterances.csv")
    assignments = read_table(manifest_dir / "crop_assignments.csv")
    subsets = read_table(manifest_dir / "enrollment_subsets.csv")
    indexed = utterances.set_index("utterance_id")
    rows = []
    partition = str(resolved["partition"])
    for budget in [int(budget) for budget in resolved["budgets"]]:
        fit_ids, val_ids = selection_utterances(
            utterances, assignments, subsets, speaker_ids, budget, partition, protocol
        )
        fit_counts = indexed.loc[fit_ids, "speaker_id"].astype(str).value_counts()
        val_counts = indexed.loc[val_ids, "speaker_id"].astype(str).value_counts()
        rows.append(
            {
                "partition": partition,
                "budget": budget,
                "n_speakers": len(speaker_ids),
                "n_fit_crops": len(fit_ids),
                "n_validation_crops": len(val_ids),
                "fit_crops_per_speaker_min": int(fit_counts.min()),
                "fit_crops_per_speaker_max": int(fit_counts.max()),
                "validation_crops_per_speaker_min": int(val_counts.min()),
                "validation_crops_per_speaker_max": int(val_counts.max()),
            }
        )
    return pd.DataFrame(rows)


def _agreement(left: Path, right: Path) -> list[str]:
    left_path = left / "predictions.csv"
    right_path = right / "predictions.csv"
    if not left_path.exists() or not right_path.exists():
        return []
    left_frame = pd.read_csv(left_path)
    right_frame = pd.read_csv(right_path)
    keys = ["encoder", "noise", "enrollment_seed", "budget", "classifier", "utterance_id"]
    merged = left_frame.merge(right_frame, on=keys, suffixes=("_left", "_right"))
    if merged.empty:
        return []
    mismatch = merged[merged["y_pred_left"].astype(str) != merged["y_pred_right"].astype(str)]
    if mismatch.empty:
        return []
    return [f"{len(mismatch)} prediction mismatches between {left.name} and {right.name}"]


def run_report(config_path: str) -> None:
    config = load_config(config_path)
    root = project_root()
    output = resolve_path(config["output_dir"], root)
    output.mkdir(parents=True, exist_ok=True)
    notes = []
    frames = []
    delta_frames = []
    for relative in config["run_dirs"]:
        run_dir = resolve_path(relative, root)
        blocked = run_dir / "BLOCKED.json"
        if blocked.exists():
            notes.append(f"- `{relative}` is blocked. See `{relative}/BLOCKED.json`. It is not in the tables.")
            continue
        metrics = _read_metrics(run_dir)
        if metrics is None:
            notes.append(f"- `{relative}` has no metrics.")
            continue
        metrics = _normalize_factors(metrics)
        predictions = _normalize_factors(pd.read_csv(run_dir / "predictions.csv", low_memory=False))
        deltas = _normalize_factors(_read_optional_csv(run_dir / "paired_deltas.csv"))
        errors = verify_predictions(predictions, metrics, deltas)
        if errors:
            raise RuntimeError(f"Accounting failed for {relative}:\n" + "\n".join(errors[:20]))
        frames.append(metrics)
        if not deltas.empty:
            delta_frames.append(deltas)
        notes.append(
            f"- `{relative}`: {metrics['encoder'].nunique()} encoder(s), "
            f"{metrics['classifier'].nunique()} classifier(s), {len(metrics)} scored cells."
        )
    agreement_errors = []
    for pair in config.get("agreement_pairs", []):
        agreement_errors.extend(_agreement(resolve_path(pair[0], root), resolve_path(pair[1], root)))
    if agreement_errors:
        raise RuntimeError("Overlapping pilot runs disagree:\n" + "\n".join(agreement_errors))

    if not frames:
        text = ["# Development report", "", "No research metrics were produced.", ""] + notes + [""]
        (output / "summary.md").write_text("\n".join(text), encoding="utf-8")
        print(f"wrote {output / 'summary.md'} with no metric tables", flush=True)
        return

    metrics = pd.concat(frames, ignore_index=True)
    prediction_frames = []
    for relative in config["run_dirs"]:
        run_dir = resolve_path(relative, root)
        prediction_path = run_dir / "predictions.csv"
        if prediction_path.exists() and not (run_dir / "BLOCKED.json").exists():
            prediction_frames.append(_normalize_factors(pd.read_csv(prediction_path, low_memory=False)))
    predictions = pd.concat(prediction_frames, ignore_index=True) if prediction_frames else pd.DataFrame()
    metrics = reconcile_duplicate_cells(metrics, predictions)
    summary = _summarize(metrics)
    deltas = pd.concat(delta_frames, ignore_index=True) if delta_frames else pd.DataFrame()
    delta_summary = _summarize_deltas(deltas)
    metrics.to_csv(output / "metrics_long.csv", index=False)
    summary.to_csv(output / "metrics_by_budget.csv", index=False)
    deltas.to_csv(output / "paired_deltas_long.csv", index=False)
    delta_summary.to_csv(output / "paired_deltas_by_budget.csv", index=False)
    noise_variation = _noise_seed_variation(metrics)
    if not noise_variation.empty:
        noise_variation.to_csv(output / "metrics_noise_seed_variation.csv", index=False)
    from speaker_id.analysis import outcome_counts, paired_outcomes, speaker_cluster_bootstrap

    outcomes = paired_outcomes(predictions)
    if not outcomes.empty:
        outcome_counts(outcomes, "speaker_id").to_csv(output / "errors_by_speaker.csv", index=False)
        outcome_counts(outcomes, "video_id").to_csv(output / "errors_by_video.csv", index=False)
        speaker_cluster_bootstrap(outcomes).to_csv(output / "speaker_cluster_bootstrap.csv", index=False)
    per_seed_drop, drop_summary = _degradation(metrics)
    if not per_seed_drop.empty:
        per_seed_drop.to_csv(output / "noise_degradation.csv", index=False)
        drop_summary.to_csv(output / "noise_degradation_by_budget.csv", index=False)
    tuning_frames = []
    copied = []
    for relative in config["run_dirs"]:
        run_dir = resolve_path(relative, root)
        counts = _tuning_counts(run_dir)
        if not counts.empty:
            counts.insert(0, "run_dir", relative)
            tuning_frames.append(counts)
        for name in ("hyperparameters.csv", "selection_sensitivity.csv", "selection_summary.json", "cv_grid.csv"):
            source = run_dir / name
            if source.exists():
                target = output / name
                target.write_bytes(source.read_bytes())
                copied.append(name)
    if tuning_frames:
        pd.concat(tuning_frames, ignore_index=True).to_csv(output / "tuning_counts.csv", index=False)
    figure_dir = output / "figures"
    source = "source: " + ", ".join(config["run_dirs"])
    _plot(summary, "mean_accuracy", "std_accuracy", "Accuracy", figure_dir / "accuracy_vs_budget.png", source)
    _plot(summary, "mean_macro_f1", "std_macro_f1", "Macro-F1", figure_dir / "macro_f1_vs_budget.png", source)
    _plot_deltas(delta_summary, figure_dir / "rbf_minus_linear_accuracy.png", source)
    lines = [
        "# Development report",
        "",
        "These tables are development results. Final-evaluation speakers are not included.",
        "Rows are averaged only when they share a speaker set, test set, crop, noise protocol, tuning rule, and, when those columns are present, SNR and noise seed. Historical tables without the identity columns are kept inside their own run.",
        "The seed standard deviation is enrollment-sampling variation inside one source split. It is not an uncertainty across speakers or across recordings.",
        "Paired differences are RBF SVM accuracy minus linear SVM accuracy on the same enrollment list and the same test crops.",
        "",
        "## Runs",
        "",
        *notes,
        "",
        "Plots: `figures/accuracy_vs_budget.png`, `figures/macro_f1_vs_budget.png`, and `figures/rbf_minus_linear_accuracy.png` when both SVMs were scored.",
        "`std_accuracy` and `std_delta_accuracy` are enrollment-sampling variation inside one source split, one noise draw, and one shared test set.",
        "`metrics_noise_seed_variation.csv`, when present, is the spread across noise seeds inside one enrollment list. It is not an enrollment-seed standard deviation.",
        "`speaker_cluster_bootstrap.csv` resamples test speakers. It does not treat enrollment seeds or repeated crops as independent studies. No practical-equivalence margin is applied.",
        "`noise_degradation.csv` is original-audio accuracy minus paired-noise accuracy for each enrollment seed. Positive means the noisy condition scored lower.",
        "`tuning_counts.csv` counts the clean fit and validation crops used to choose settings. Scored models are fit on the enrollment-budget prefix, which is a different set.",
        "Selected settings, convergence counts, and the 0 dB sensitivity search are copied beside this report when the run stored them. Per-crop predictions stay in the run directory.",
        "",
    ]
    (output / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"wrote {output}", flush=True)
