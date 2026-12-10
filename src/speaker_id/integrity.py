"""Checks for split construction and for scores recomputed from predictions."""

from __future__ import annotations

import pandas as pd

from speaker_id.metrics import paired_svm_deltas, score_predictions


def verify_protocol(speakers: pd.DataFrame, assignments: pd.DataFrame, subsets: pd.DataFrame, config: dict) -> list[str]:
    errors = []
    dev = set(speakers.loc[speakers["partition"] == "dev", "speaker_id"].astype(str))
    final = set(speakers.loc[speakers["partition"] == "final", "speaker_id"].astype(str))
    unused = set(speakers.loc[speakers["partition"] == "unused", "speaker_id"].astype(str))
    if dev & final:
        errors.append("development and final speakers overlap")
    if dev & unused or final & unused:
        errors.append("unused speakers overlap an experimental partition")
    if len(dev) > int(config["n_dev_speakers"]):
        errors.append("development partition is larger than requested")
    if len(final) > int(config["n_final_speakers"]):
        errors.append("final partition is larger than requested")

    eligible = set(speakers.loc[speakers["protocol_eligible"].astype(bool), "speaker_id"].astype(str))
    if (dev | final | unused) != eligible:
        errors.append("partitioned speakers are not exactly the protocol-eligible speakers")

    pool = int(config["enrollment_pool_size"])
    seeds = [int(seed) for seed in config["enrollment_seeds"]]
    for partition, identities in (("dev", dev), ("final", final)):
        part_assign = assignments[assignments["partition"] == partition]
        for speaker_id in sorted(identities):
            rows = part_assign[part_assign["speaker_id"] == speaker_id]
            enroll_videos = set(rows.loc[rows["role"] == "enrollment_pool", "video_id"].astype(str))
            test_videos = set(rows.loc[rows["role"] == "test", "video_id"].astype(str))
            if enroll_videos & test_videos:
                errors.append(f"{speaker_id}: a video is in both enrollment and test")
            if len(test_videos) < int(config["min_test_videos"]):
                errors.append(f"{speaker_id}: fewer than the minimum test videos")
            if len(enroll_videos) < int(config["min_enroll_videos"]):
                errors.append(f"{speaker_id}: fewer than the minimum enrollment videos")
            n_test = int((rows["role"] == "test").sum())
            n_enroll = int((rows["role"] == "enrollment_pool").sum())
            if n_test < int(config["min_test_utts"]):
                errors.append(f"{speaker_id}: fewer than the minimum test crops")
            if n_enroll < int(config["min_enroll_utts"]):
                errors.append(f"{speaker_id}: fewer than the minimum enrollment crops")
            if set(rows.loc[rows["role"] == "test", "speaker_id"].astype(str)) != {speaker_id}:
                errors.append(f"{speaker_id}: test rows have another speaker")
            for seed in seeds:
                subset = subsets[
                    (subsets["partition"] == partition)
                    & (subsets["speaker_id"] == speaker_id)
                    & (subsets["enrollment_seed"].astype(int) == seed)
                ].sort_values("rank")
                ranks = subset["rank"].astype(int).tolist()
                if ranks != list(range(pool)):
                    errors.append(f"{speaker_id} seed {seed}: enrollment ranks are not 0..{pool - 1}")
                    continue
                enroll_ids = set(rows.loc[rows["role"] == "enrollment_pool", "utterance_id"].astype(str))
                test_ids = set(rows.loc[rows["role"] == "test", "utterance_id"].astype(str))
                chosen = subset["utterance_id"].astype(str).tolist()
                if len(chosen) != len(set(chosen)):
                    errors.append(f"{speaker_id} seed {seed}: enrollment list repeats a crop")
                if set(chosen) - enroll_ids:
                    errors.append(f"{speaker_id} seed {seed}: enrollment list leaves the enrollment pool")
                if set(chosen) & test_ids:
                    errors.append(f"{speaker_id} seed {seed}: enrollment list includes a test crop")
                if (
                    len(subset) >= 2
                    and len(enroll_videos) >= 2
                    and subset.iloc[0]["video_id"] == subset.iloc[1]["video_id"]
                ):
                    errors.append(f"{speaker_id} seed {seed}: first two enrollment crops share a video")

    if not subsets.empty:
        for (partition, speaker_id, seed), group in subsets.groupby(["partition", "speaker_id", "enrollment_seed"]):
            if speaker_id not in dev | final:
                errors.append(f"enrollment subset for non-experimental speaker {speaker_id}")
            if str(partition) not in {"dev", "final"}:
                errors.append(f"enrollment subset has partition {partition}")

    assigned_dev = set(assignments.loc[assignments["partition"] == "dev", "speaker_id"].astype(str))
    if dev and not dev.issubset(assigned_dev):
        errors.append("some development speakers have no assignment rows")
    return errors


def verify_predictions(predictions: pd.DataFrame, metrics: pd.DataFrame, deltas: pd.DataFrame) -> list[str]:
    errors = []
    if predictions.empty:
        return ["predictions table is empty"]
    factors = [
        column
        for column in ("tuning_rule", "noise_pool", "snr_db", "noise_seed")
        if column in predictions.columns and column in metrics.columns
    ]
    group_cols = ["run_id", "encoder", "noise", "enrollment_seed", "budget", "classifier", *factors]
    for key, group in predictions.groupby(group_cols, sort=False):
        labels = sorted(group["y_true"].astype(str).unique())
        scores = score_predictions(group["y_true"].astype(str), group["y_pred"].astype(str), labels)
        metric_row = metrics
        for column, value in zip(group_cols, key):
            metric_row = metric_row[metric_row[column].astype(str) == str(value)]
        if len(metric_row) != 1:
            errors.append(f"expected one metric row for {key}, found {len(metric_row)}")
            continue
        stored = metric_row.iloc[0]
        if abs(float(stored["accuracy"]) - scores["accuracy"]) > 1e-9:
            errors.append(f"accuracy mismatch for {key}")
        if abs(float(stored["macro_f1"]) - scores["macro_f1"]) > 1e-9:
            errors.append(f"macro-F1 mismatch for {key}")
        if int(stored["n_test"]) != len(group):
            errors.append(f"n_test mismatch for {key}")

    identity_cols = ["run_id", "encoder", "noise", "enrollment_seed", "budget", *factors]
    for key, group in predictions.groupby(identity_cols, sort=False):
        classifiers = list(group.groupby("classifier"))
        reference_ids = None
        reference_truth = None
        for _name, subset in classifiers:
            ordered = subset.sort_values("utterance_id")
            ids = ordered["utterance_id"].astype(str).tolist()
            truth = ordered["y_true"].astype(str).tolist()
            if reference_ids is None:
                reference_ids = ids
                reference_truth = truth
            elif ids != reference_ids or truth != reference_truth:
                errors.append(f"classifiers do not share test rows for {key}")
                break

    budget_cols = ["run_id", "encoder", "noise", "enrollment_seed", *factors]
    for key, group in predictions.groupby(budget_cols, sort=False):
        budgets = []
        id_sets = []
        speaker_sets = []
        for budget, subset in group.groupby("budget"):
            budgets.append(int(budget))
            one = subset[subset["classifier"] == subset["classifier"].iloc[0]]
            id_sets.append(set(one["utterance_id"].astype(str)))
            speaker_sets.append(set(one["y_true"].astype(str)))
        if id_sets and any(ids != id_sets[0] for ids in id_sets):
            errors.append(f"test utterances change with budget for {key}")
        if speaker_sets and any(speakers != speaker_sets[0] for speakers in speaker_sets):
            errors.append(f"speaker set changes with budget for {key}")

    recomputed = paired_svm_deltas(metrics)
    if deltas.empty and recomputed.empty:
        return errors
    if len(deltas) != len(recomputed):
        errors.append(f"paired-delta row count {len(deltas)} != {len(recomputed)}")
        return errors
    if not deltas.empty:
        keys = ["run_id", "encoder", "noise", "enrollment_seed", "budget"]
        left = deltas.copy()
        right = recomputed.copy()
        for frame in (left, right):
            frame["enrollment_seed"] = frame["enrollment_seed"].astype(int)
            frame["budget"] = frame["budget"].astype(int)
        merged = left.merge(right, on=keys, suffixes=("_stored", "_fresh"))
        if len(merged) != len(left):
            errors.append("paired deltas do not match the metric keys")
        else:
            drift = (merged["delta_accuracy_stored"] - merged["delta_accuracy_fresh"]).abs().max()
            if drift > 1e-9:
                errors.append("stored RBF-minus-linear accuracy delta does not match the metrics")
    return errors
