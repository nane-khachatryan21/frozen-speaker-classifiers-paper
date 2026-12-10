"""Fit enrollment classifiers and score held-out recordings.

Final-evaluation speakers are refused unless a config sets
``allow_final_eval``. Learned preprocessing, when the unused standardizer
flag is on, is fit inside ``fit_and_predict`` on enrollment rows only.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from speaker_id.audio import relocate_audio_paths, sha256_file
from speaker_id.classifiers import fit_and_predict
from speaker_id.config import dump_config, load_config, paths_of, project_root, protocol_config, require_dev_partition, resolve_path
from speaker_id.embed import corpus_fingerprint, extract_embeddings, noise_condition_id
from speaker_id.encoders import FrozenEncoder
from speaker_id.environment import write_environment
from speaker_id.integrity import verify_predictions
from speaker_id.metrics import paired_svm_deltas, score_predictions
from speaker_id.noise import list_noise_files
from speaker_id.tables import read_table


def require_declared_speakers(skipped: list[str], run_id: str, partition: str) -> None:
    """A missing file is an error. The run does not continue with a smaller speaker set."""
    if skipped:
        raise RuntimeError(
            f"{run_id} requires every declared {partition} speaker. "
            f"Missing playable enrollment or test audio for: {skipped}"
        )


def _write_blocked(output: Path, payload: dict) -> None:
    output.mkdir(parents=True, exist_ok=True)
    (output / "BLOCKED.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(payload["detail"], flush=True)


def _required_ids(speaker_ids: list[str], assignments: pd.DataFrame, subsets: pd.DataFrame, seeds: list[int], max_budget: int) -> tuple[set[str], set[str]]:
    enroll_ids: set[str] = set()
    test_ids: set[str] = set()
    for speaker_id in speaker_ids:
        test_rows = assignments[(assignments["speaker_id"] == speaker_id) & (assignments["role"] == "test")]
        test_ids.update(test_rows["utterance_id"].astype(str))
        speaker_subsets = subsets[subsets["speaker_id"] == speaker_id]
        chosen = speaker_subsets[
            speaker_subsets["enrollment_seed"].astype(int).isin(seeds)
            & (speaker_subsets["rank"].astype(int) < max_budget)
        ]
        enroll_ids.update(chosen["utterance_id"].astype(str))
    return enroll_ids, test_ids


def _ready(utterance_id: str, table: pd.DataFrame) -> bool:
    if utterance_id not in table.index:
        return False
    row = table.loc[utterance_id]
    if isinstance(row, pd.DataFrame):
        row = row.iloc[0]
    if str(row["audio_status"]) != "present":
        return False
    path = Path(str(row["audio_path"]))
    return path.exists() and path.is_file()


def run_evaluation(config_path: str, fit: bool = True, preflight: bool = False) -> str:
    config = load_config(config_path)
    final_v3 = config.get("partition") == "final" and config.get("experiment") == "protocol_score"
    if preflight and not final_v3:
        raise ValueError("--preflight requires the final protocol_score config.")
    if final_v3 and config.get("cache_version") != "v2":
        raise ValueError("Final protocol_score requires the v2 preprocessing and cache.")
    if not preflight:
        require_dev_partition(config)
    protocol = protocol_config(config)
    paths = paths_of(config)
    root = project_root()
    manifest_dir = resolve_path(paths["manifest_dir"], root)
    output = resolve_path(config["output_dir"], root)
    speakers = read_table(manifest_dir / "speakers.csv")
    assignments = read_table(manifest_dir / "crop_assignments.csv")
    subsets = read_table(manifest_dir / "enrollment_subsets.csv")
    utterances = read_table(manifest_dir / "utterances.csv").set_index("utterance_id", drop=False)

    utterances = relocate_audio_paths(utterances, resolve_path(paths["audio_root"], root))
    partition = config["partition"]
    if final_v3:
        from speaker_id.content_checks import require_final_content_clearance
        from speaker_id.integrity import verify_protocol

        require_final_content_clearance(manifest_dir)
        if not preflight and (output / "predictions").exists():
            raise FileExistsError(f"Final predictions already exist in {output}. Use a fresh output directory for a documented rerun.")
        errors = verify_protocol(speakers, assignments, subsets, protocol)
        if errors:
            raise RuntimeError("Final manifest integrity failed:\n" + "\n".join(errors[:20]))
    requested = (
        speakers[speakers["partition"] == partition]
        .sort_values(["partition_order", "speaker_id"])
        .head(int(config["max_speakers"]))["speaker_id"]
        .astype(str)
        .tolist()
    )
    seeds = [int(seed) for seed in config["enrollment_seeds"]]
    budgets = [int(budget) for budget in config["budgets"]]
    protocol_seeds = {int(seed) for seed in protocol["enrollment_seeds"]}
    unknown_seeds = [seed for seed in seeds if seed not in protocol_seeds]
    if unknown_seeds:
        raise ValueError(f"Enrollment seeds {unknown_seeds} were not generated in the protocol")
    if max(budgets) > int(protocol["enrollment_pool_size"]):
        raise ValueError("A requested budget is larger than the enrollment pool")

    runnable = []
    skipped = []
    for speaker_id in requested:
        enroll_ids, test_ids = _required_ids([speaker_id], assignments, subsets, seeds, max(budgets))
        needed = enroll_ids | test_ids
        if needed and all(_ready(utterance_id, utterances) for utterance_id in needed):
            runnable.append(speaker_id)
        else:
            skipped.append(speaker_id)

    if bool(config.get("require_all_speakers", False)):
        require_declared_speakers(skipped, config["run_id"], partition)
    minimum = int(config.get("min_runnable_speakers", 1))
    if len(runnable) < minimum:
        _write_blocked(
            output,
            {
                "blocked": True,
                "reason": "playable_audio",
                "synthetic": False,
                "run_id": config["run_id"],
                "partition": partition,
                "requested_speakers": requested,
                "runnable_speakers": runnable,
                "skipped_speakers": skipped,
                "n_requested": len(requested),
                "n_runnable": len(runnable),
                "min_runnable_speakers": minimum,
                "detail": (
                    f"{config['run_id']} is blocked: {len(runnable)} of the first "
                    f"{len(requested)} {partition} speakers have playable audio for the "
                    f"assigned enrollment and test crops (need at least {minimum})."
                ),
            },
        )
        return "blocked"

    if str(config.get("cache_version", "")) == "v2":
        from speaker_id.corrected import run_corrected

        return run_corrected(
            config,
            protocol,
            paths,
            root,
            output,
            speakers,
            assignments,
            subsets,
            utterances,
            runnable,
            skipped,
            seeds,
            budgets,
            partition,
            preflight=preflight,
        )

    noise_root = resolve_path(paths["noise_root"], root)
    noise_files = list_noise_files(noise_root)
    conditions = config["noise_conditions"]
    needs_noise = [condition for condition in conditions if condition["name"] != "clean"]
    if needs_noise and not noise_files and all(condition["name"] != "clean" for condition in conditions):
        _write_blocked(
            output,
            {
                "blocked": True,
                "reason": "missing_noise_corpus",
                "synthetic": False,
                "run_id": config["run_id"],
                "noise_root": str(noise_root),
                "detail": (
                    f"{config['run_id']} is blocked: no research noise files were found in "
                    f"{noise_root}. MUSAN is not assumed, because both encoders were trained "
                    "with MUSAN. Set NOISE_ROOT to a held-out noise corpus to run this condition. "
                    "The clean-audio pilot does not depend on it."
                ),
            },
        )
        return "blocked"

    fingerprint = corpus_fingerprint(noise_files) if noise_files else "none"
    sample_rate = int(config.get("target_sample_rate", 16000))
    noise_seed = int(config.get("noise_seed", 0))
    enroll_ids, test_ids = _required_ids(runnable, assignments, subsets, seeds, max(budgets))
    by_id = utterances
    for utterance_id in enroll_ids | test_ids:
        if not str(by_id.loc[utterance_id, "sha256"]):
            digest = sha256_file(Path(str(by_id.loc[utterance_id, "audio_path"])))
            by_id.loc[utterance_id, "sha256"] = digest

    def jobs_for(utterance_ids: set[str]) -> list[dict]:
        rows = []
        for utterance_id in sorted(utterance_ids):
            row = by_id.loc[utterance_id]
            rows.append(
                {
                    "utterance_id": utterance_id,
                    "speaker_id": str(row["speaker_id"]),
                    "audio_path": str(row["audio_path"]),
                    "sha256": str(row["sha256"]),
                }
            )
        return rows

    output.mkdir(parents=True, exist_ok=True)
    dump_config(config, output / "resolved_config.yaml")
    if skipped:
        (output / "partial.json").write_text(
            json.dumps({"runnable_speakers": runnable, "skipped_speakers": skipped}, indent=2),
            encoding="utf-8",
        )

    prediction_rows = []
    metric_rows = []
    hyper_rows = []
    grid_rows = []
    timing_rows = []
    encoder_records = []
    clean_condition = {"name": "clean"}
    cache_root = resolve_path(paths["cache_root"], root)

    for encoder_name in config["encoders"]:
        encoder = FrozenEncoder(encoder_name, cache_root)
        print(f"loading {encoder_name}", flush=True)
        encoder.load()
        enroll_vectors, enroll_timing = extract_embeddings(
            jobs_for(enroll_ids),
            encoder,
            cache_root,
            "clean",
            clean_condition,
            [],
            noise_seed,
            sample_rate,
        )
        timing_rows.append(enroll_timing)
        if enroll_vectors:
            first_vector = next(iter(enroll_vectors.values()))
            encoder_records.append(
                encoder.record(
                    "ok",
                    f"verified on a real enrollment waveform; embedding dim {first_vector.shape[0]}",
                    synthetic=False,
                ).__dict__
            )
        for condition in conditions:
            if condition["name"] != "clean" and not noise_files:
                continue
            noise_id = noise_condition_id(condition, fingerprint)
            if condition["name"] == "clean":
                test_vectors, test_timing = extract_embeddings(
                    jobs_for(test_ids),
                    encoder,
                    cache_root,
                    "clean",
                    clean_condition,
                    [],
                    noise_seed,
                    sample_rate,
                )
            else:
                test_vectors, test_timing = extract_embeddings(
                    jobs_for(test_ids),
                    encoder,
                    cache_root,
                    noise_id,
                    condition,
                    noise_files,
                    noise_seed,
                    sample_rate,
                )
            timing_rows.append(test_timing)
            if not fit:
                continue
            labels = sorted(runnable)
            for seed in seeds:
                for budget in budgets:
                    train_rows = subsets[
                        (subsets["speaker_id"].isin(runnable))
                        & (subsets["enrollment_seed"].astype(int) == seed)
                        & (subsets["rank"].astype(int) < budget)
                        & (subsets["partition"] == partition)
                    ].sort_values(["speaker_id", "rank"])
                    train_ids = train_rows["utterance_id"].astype(str).tolist()
                    test_frame = assignments[
                        (assignments["speaker_id"].isin(runnable))
                        & (assignments["role"] == "test")
                        & (assignments["partition"] == partition)
                    ].sort_values("utterance_id")
                    heldout_ids = test_frame["utterance_id"].astype(str).tolist()
                    y_train = np.array([str(by_id.loc[item, "speaker_id"]) for item in train_ids])
                    y_test = np.array([str(by_id.loc[item, "speaker_id"]) for item in heldout_ids])
                    if set(y_train) != set(y_test) or set(y_train) != set(runnable):
                        raise RuntimeError("Closed-set check failed: enrollment and test speakers differ")
                    x_train = np.stack([enroll_vectors[item] for item in train_ids])
                    x_test = np.stack([test_vectors[item] for item in heldout_ids])
                    groups = train_rows["video_id"].astype(str).to_numpy()
                    for classifier in config["classifiers"]:
                        result = fit_and_predict(
                            x_train,
                            y_train,
                            groups,
                            x_test,
                            classifier,
                            standardize=bool(config.get("standardize", False)),
                            seed=seed,
                        )
                        scores = score_predictions(y_test, result.y_pred.astype(str), labels)
                        metric_rows.append(
                            {
                                "run_id": config["run_id"],
                                "encoder": encoder_name,
                                "encoder_revision": encoder.revision,
                                "noise": noise_id,
                                "enrollment_seed": seed,
                                "budget": budget,
                                "classifier": classifier,
                                "accuracy": scores["accuracy"],
                                "macro_f1": scores["macro_f1"],
                                "n_train": len(train_ids),
                                "n_test": len(heldout_ids),
                                "n_speakers": len(runnable),
                                "fit_seconds": result.fit_seconds,
                                "predict_seconds": result.predict_seconds,
                                "standardize": bool(config.get("standardize", False)),
                            }
                        )
                        hyper_rows.append(
                            {
                                "run_id": config["run_id"],
                                "encoder": encoder_name,
                                "noise": noise_id,
                                "enrollment_seed": seed,
                                "budget": budget,
                                "classifier": classifier,
                                "selected_C": result.selected_c if result.selected_c is not None else "",
                                "selected_gamma": result.selected_gamma if result.selected_gamma is not None else "",
                                "cv_macro_f1": result.cv_macro_f1 if result.cv_macro_f1 is not None else "",
                                "tuning_skipped": result.tuning_skipped,
                                "n_splits": result.n_splits,
                                "selection_rule": result.selection_rule,
                            }
                        )
                        for grid in result.grid_rows:
                            grid_rows.append(
                                {
                                    "run_id": config["run_id"],
                                    "encoder": encoder_name,
                                    "noise": noise_id,
                                    "enrollment_seed": seed,
                                    "budget": budget,
                                    "classifier": classifier,
                                    "C": grid["C"],
                                    "gamma": grid["gamma"],
                                    "mean_macro_f1": grid["mean_macro_f1"],
                                    "selected": bool(grid.get("selected", False)),
                                }
                            )
                        for utterance_id, truth, prediction in zip(heldout_ids, y_test, result.y_pred.astype(str)):
                            prediction_rows.append(
                                {
                                    "run_id": config["run_id"],
                                    "encoder": encoder_name,
                                    "noise": noise_id,
                                    "enrollment_seed": seed,
                                    "budget": budget,
                                    "classifier": classifier,
                                    "utterance_id": utterance_id,
                                    "speaker_id": truth,
                                    "video_id": str(by_id.loc[utterance_id, "video_id"]),
                                    "y_true": truth,
                                    "y_pred": prediction,
                                }
                            )

    if not fit:
        pd.DataFrame(timing_rows).to_csv(output / "timing.csv", index=False)
        (output / "encoders.json").write_text(json.dumps(encoder_records, indent=2), encoding="utf-8")
        (output / "EMBED_ONLY.json").write_text(
            json.dumps({"run_id": config["run_id"], "runnable": runnable, "synthetic": False}, indent=2),
            encoding="utf-8",
        )
        write_environment(output / "environment.json", {"run_id": config["run_id"], "synthetic": False, "stage": "embed"})
        print(f"wrote embeddings for {output}", flush=True)
        return "embedded"
    predictions = pd.DataFrame(prediction_rows)
    metrics = pd.DataFrame(metric_rows)
    deltas = paired_svm_deltas(metrics) if not metrics.empty else pd.DataFrame()
    if predictions.empty:
        _write_blocked(
            output,
            {
                "blocked": True,
                "reason": "no_scored_conditions",
                "synthetic": False,
                "run_id": config["run_id"],
                "detail": f"{config['run_id']} produced no scored conditions.",
            },
        )
        return "blocked"
    errors = verify_predictions(predictions, metrics, deltas)
    if errors:
        raise RuntimeError("Result accounting failed:\n" + "\n".join(errors))
    predictions.to_csv(output / "predictions.csv", index=False)
    metrics.to_csv(output / "metrics.csv", index=False)
    deltas.to_csv(output / "paired_deltas.csv", index=False)
    pd.DataFrame(hyper_rows).to_csv(output / "hyperparameters.csv", index=False)
    pd.DataFrame(grid_rows).to_csv(output / "cv_grid.csv", index=False)
    pd.DataFrame(timing_rows).to_csv(output / "timing.csv", index=False)
    (output / "speakers.json").write_text(json.dumps({"runnable": runnable, "skipped": skipped}, indent=2), encoding="utf-8")
    (output / "encoders.json").write_text(json.dumps(encoder_records, indent=2), encoding="utf-8")
    write_environment(
        output / "environment.json",
        {"run_id": config["run_id"], "synthetic": False, "encoders": encoder_records},
    )
    print(f"wrote {output}", flush=True)
    return "ok"


def run_embedding_only(config_path: str) -> str:
    """Extract the cache used by evaluation, then stop before classifier fitting."""
    return run_evaluation(config_path, fit=False)
