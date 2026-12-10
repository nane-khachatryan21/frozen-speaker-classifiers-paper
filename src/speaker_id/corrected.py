"""Corrected development evaluation.

Crops are a fixed prefix. Noise draws are paired across SNR and restricted to
DEMAND channel 01. Classifier settings are chosen once, on clean enrollment
recordings, and reused for every enrollment seed and every noise condition.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from speaker_id.audio import sha256_file
from speaker_id.classifiers import RBF_C_GRID, fit_and_predict, select_hyperparameters
from speaker_id.config import dump_config, resolve_path
from speaker_id.embed import cache_noise_id, extract_embeddings_v2, preprocess_id, preprocess_spec
from speaker_id.encoders import FrozenEncoder
from speaker_id.environment import write_environment
from speaker_id.integrity import verify_predictions
from speaker_id.metrics import paired_svm_deltas, score_predictions
from speaker_id.noise import manifest_content_hash, noise_manifest_rows, protocol_noise_rows
from speaker_id.selection import selection_utterances

TUNING_RULE = "clean_enrollment_video_holdout_frozen_v1"
NOISE_PROTOCOL = "demand_ch01_paired"
SNR_TOLERANCE_DB = 0.5


def _stable_hash(values) -> str:
    payload = "\n".join(sorted({str(value) for value in values}))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def _jobs(ids: set[str] | list[str], by_id: pd.DataFrame) -> list[dict]:
    rows = []
    for utterance_id in sorted(set(ids)):
        row = by_id.loc[utterance_id]
        if isinstance(row, pd.DataFrame):
            row = row.iloc[0]
        digest = str(row["sha256"])
        if not digest or digest == "nan":
            digest = sha256_file(Path(str(row["audio_path"])))
            by_id.loc[utterance_id, "sha256"] = digest
        rows.append(
            {
                "utterance_id": str(utterance_id),
                "speaker_id": str(row["speaker_id"]),
                "audio_path": str(row["audio_path"]),
                "sha256": digest,
            }
        )
    return rows


def _vectors(ids: list[str], store: dict[str, np.ndarray]) -> np.ndarray:
    return np.stack([store[item] for item in ids])


def _labels(ids: list[str], by_id: pd.DataFrame) -> np.ndarray:
    return np.array([str(by_id.loc[item, "speaker_id"]) for item in ids])


def run_corrected(
    config: dict,
    protocol: dict,
    paths: dict,
    root: Path,
    output: Path,
    speakers: pd.DataFrame,
    assignments: pd.DataFrame,
    subsets: pd.DataFrame,
    by_id: pd.DataFrame,
    runnable: list[str],
    skipped: list[str],
    seeds: list[int],
    budgets: list[int],
    partition: str,
    preflight: bool = False,
) -> str:
    del speakers
    if skipped:
        raise RuntimeError(f"{config['run_id']} is missing declared speakers: {skipped}")
    crop_seconds = config.get("crop_seconds")
    if crop_seconds is None:
        raise ValueError("The corrected protocol requires crop_seconds")
    spec = preprocess_spec(float(crop_seconds))
    if spec.get("crop") != "from_start":
        raise ValueError("The corrected crop is the prefix of the waveform")
    prepared = preprocess_id(spec)
    sample_rate = int(config.get("target_sample_rate", 16000))
    noise_seed = int(config.get("noise_seed", 0))
    noise_protocol = str(config.get("noise_protocol", NOISE_PROTOCOL))
    if noise_protocol != NOISE_PROTOCOL:
        raise ValueError(f"Unsupported noise protocol: {noise_protocol}")
    tuning_rule = str(config.get("tuning_rule", TUNING_RULE))

    manifest_dir = resolve_path(paths["manifest_dir"], root)
    noise_root = resolve_path(paths["noise_root"], root)
    manifest_rows = noise_manifest_rows(noise_root)
    if not manifest_rows:
        raise FileNotFoundError(f"No noise recordings were found in {noise_root}")
    if config.get("experiment") != "protocol_score":
        pd.DataFrame(manifest_rows).to_csv(manifest_dir / "noise_recordings.csv", index=False)
    protocol_rows = protocol_noise_rows(manifest_rows)
    if any(row["channel"] != "ch01" for row in protocol_rows):
        raise RuntimeError("The mono protocol channel is ch01")
    content_hash = manifest_content_hash(protocol_rows)
    conditions = list(config["noise_conditions"])
    noisy = [condition for condition in conditions if condition["name"] != "clean"]

    utterances = by_id.reset_index(drop=True)
    selection = {}
    selection_ids: set[str] = set()
    experiment = str(config.get("experiment", "score"))
    tuning_budgets = [] if experiment == "protocol_score" else budgets
    for budget in tuning_budgets:
        fit_ids, val_ids = selection_utterances(
            utterances, assignments, subsets, runnable, budget, partition, protocol
        )
        if set(fit_ids) & set(val_ids):
            raise RuntimeError(f"Budget {budget} uses one crop as both fit and validation")
        fit_speakers = set(_labels(fit_ids, by_id))
        val_speakers = set(_labels(val_ids, by_id))
        if val_speakers - fit_speakers:
            raise RuntimeError(f"Budget {budget} validation identities missing from the fit: {sorted(val_speakers - fit_speakers)}")
        if fit_speakers != set(runnable) or val_speakers != set(runnable):
            raise RuntimeError(f"Budget {budget} selection does not cover every declared speaker")
        selection[budget] = (fit_ids, val_ids)
        selection_ids.update(fit_ids)
        selection_ids.update(val_ids)

    enroll_ids: set[str] = set()
    for speaker_id in runnable:
        speaker_subsets = subsets[subsets["speaker_id"].astype(str) == speaker_id]
        chosen = speaker_subsets[
            speaker_subsets["enrollment_seed"].astype(int).isin(seeds)
            & (speaker_subsets["rank"].astype(int) < max(budgets))
            & (speaker_subsets["partition"] == partition)
        ]
        enroll_ids.update(chosen["utterance_id"].astype(str))
    test_frame = assignments[
        (assignments["speaker_id"].astype(str).isin(runnable))
        & (assignments["role"] == "test")
        & (assignments["partition"] == partition)
    ].sort_values("utterance_id")
    test_ids = test_frame["utterance_id"].astype(str).tolist()
    if set(test_ids) & (enroll_ids | selection_ids):
        raise RuntimeError("A test crop is also an enrollment or selection crop")

    checked = sorted(enroll_ids | selection_ids | set(test_ids))
    short = []
    if "duration_audio_sec" in by_id.columns:
        for utterance_id in checked:
            duration = float(by_id.loc[utterance_id, "duration_audio_sec"])
            if duration + 1e-3 < float(crop_seconds):
                short.append(utterance_id)
    if short:
        raise RuntimeError(
            f"{len(short)} assigned crops are shorter than the {crop_seconds}s prefix and were not dropped: {short[:8]}"
        )

    final_score = partition == "final" and experiment == "protocol_score"
    if final_score:
        for utterance_id in checked:
            row = by_id.loc[utterance_id]
            if sha256_file(Path(str(row["audio_path"]))) != str(row["sha256"]):
                raise RuntimeError(f"Audio differs from reviewed manifest: {utterance_id}")
    if not preflight:
        output.mkdir(parents=True, exist_ok=not final_score)
        dump_config(config, output / "resolved_config.yaml")
        (output / "crop_report.json").write_text(
            json.dumps(
                {
                    "crop_rule": "from_start",
                    "crop_seconds": float(crop_seconds),
                    "sample_rate": sample_rate,
                    "n_assigned_checked": len(checked),
                    "n_shorter_than_crop": 0,
                    "excluded_utterance_ids": [],
                    "preprocess_id": prepared,
                },
                indent=2,
            ),
            encoding="utf-8",
        )

    speaker_hash = _stable_hash(runnable)
    test_hash = _stable_hash(test_ids)
    identity = {
        "speaker_set_hash": speaker_hash,
        "test_set_hash": test_hash,
        "preprocess_id": prepared,
        "noise_protocol": noise_protocol,
        "tuning_rule": tuning_rule,
    }
    from speaker_id.settings import load_frozen_settings, refuse_final_retune

    if not preflight:
        refuse_final_retune(config)
    imported = load_frozen_settings(resolve_path(config["frozen_settings_path"], root)) if config.get("frozen_settings_path") else None
    if imported is not None:
        tuning_rule = str(config.get("tuning_rule", "frozen_from_development_search"))
        identity["tuning_rule"] = tuning_rule
    search_version = str(config.get("search_version", "v1"))
    cache_root = resolve_path(paths["cache_root"], root)
    clean_id = cache_noise_id(noise_seed, None, content_hash)
    if experiment in {"search_v2", "fit_clean_val_noisy", "noise_factors", "secondary_tune", "protocol_score"}:
        from speaker_id.followup import run_followup

        return run_followup(
            experiment,
            config=config,
            protocol=protocol,
            output=output,
            by_id=by_id,
            runnable=runnable,
            seeds=seeds,
            budgets=budgets,
            selection=selection,
            selection_ids=selection_ids,
            enroll_ids=enroll_ids,
            test_ids=test_ids,
            spec=spec,
            sample_rate=sample_rate,
            protocol_rows=protocol_rows,
            content_hash=content_hash,
            cache_root=cache_root,
            identity=identity,
            search_version=search_version,
            **({"preflight": True} if preflight else {}),
        )
    prediction_rows = []
    metric_rows = []
    hyper_rows = []
    grid_rows = []
    timing_rows = []
    encoder_records = []
    sensitivity_rows = []
    snr_checks = []
    selected_summary = []

    for encoder_name in config["encoders"]:
        encoder = FrozenEncoder(encoder_name, cache_root)
        print(f"loading {encoder_name}", flush=True)
        encoder.load()
        clean_jobs = _jobs(enroll_ids | selection_ids | set(test_ids), by_id)
        clean_vectors, clean_timing, _unused = extract_embeddings_v2(
            clean_jobs, encoder, cache_root, spec, clean_id, protocol_rows, None, noise_seed, sample_rate, False
        )
        timing_rows.append(clean_timing)
        encoder_records.append(
            encoder.record(
                "ok",
                f"verified on a cropped enrollment waveform; embedding dim {next(iter(clean_vectors.values())).shape[0]}",
                synthetic=False,
            ).__dict__
        )
        frozen = {}
        for budget in budgets:
            fit_ids, val_ids = selection[budget]
            x_fit = _vectors(fit_ids, clean_vectors)
            y_fit = _labels(fit_ids, by_id)
            x_val = _vectors(val_ids, clean_vectors)
            y_val = _labels(val_ids, by_id)
            for classifier in config["classifiers"]:
                if classifier == "centroid":
                    frozen[(budget, classifier)] = (None, None, None)
                    continue
                if imported is not None:
                    if (encoder_name, budget, classifier) not in imported:
                        raise KeyError(f"Imported settings have no row for {encoder_name}, budget {budget}, {classifier}")
                    frozen[(budget, classifier)] = imported[(encoder_name, budget, classifier)]
                    selected_c, selected_gamma, validation_score = imported[(encoder_name, budget, classifier)]
                    selected_summary.append(
                        {
                            "encoder": encoder_name,
                            "budget": budget,
                            "classifier": classifier,
                            "noise": "clean",
                            "selected_C": "" if selected_c is None else selected_c,
                            "selected_gamma": "" if selected_gamma is None else selected_gamma,
                            "validation_macro_f1": "" if validation_score is None else validation_score,
                            "convergence_warnings": 0,
                            "at_rbf_upper_boundary": False,
                            "selection_rule": "frozen_from_clean_enrollment_holdout",
                            "imported": True,
                        }
                    )
                    continue
                chosen = select_hyperparameters(
                    x_fit,
                    y_fit,
                    x_val,
                    y_val,
                    classifier,
                    standardize=bool(config.get("standardize", False)),
                    search_version=search_version,
                )
                frozen[(budget, classifier)] = (chosen.selected_c, chosen.selected_gamma, chosen.cv_macro_f1)
                at_boundary = bool(classifier == "rbf_svm" and float(chosen.selected_c) == max(RBF_C_GRID))
                selected_summary.append(
                    {
                        "encoder": encoder_name,
                        "budget": budget,
                        "classifier": classifier,
                        "noise": "clean",
                        "selected_C": chosen.selected_c,
                        "selected_gamma": chosen.selected_gamma if chosen.selected_gamma is not None else "",
                        "validation_macro_f1": chosen.cv_macro_f1,
                        "convergence_warnings": chosen.convergence_warnings,
                        "at_rbf_upper_boundary": at_boundary,
                        "selection_rule": chosen.selection_rule,
                    }
                )
                for grid in chosen.grid_rows:
                    grid_rows.append(
                        {
                            "run_id": config["run_id"],
                            "encoder": encoder_name,
                            "noise": "clean",
                            "stage": "clean_selection",
                            "enrollment_seed": -1,
                            "budget": budget,
                            "classifier": classifier,
                            **identity,
                            "C": grid["C"],
                            "gamma": grid["gamma"],
                            "gamma_numeric": grid.get("gamma_numeric", ""),
                            "mean_macro_f1": grid["mean_macro_f1"],
                            "convergence_warnings": grid["convergence_warnings"],
                            "n_iter": grid["n_iter"],
                            "selected": bool(grid.get("selected", False)),
                            "at_rbf_upper_boundary": bool(grid.get("at_rbf_upper_boundary", False)),
                        }
                    )

        for condition in noisy:
            snr_db = float(condition["snr_db"])
            noise_id = cache_noise_id(noise_seed, snr_db, content_hash)
            if config.get("run_noisy_selection", True) and imported is None and "rbf_svm" in config["classifiers"] and abs(snr_db - 0.0) < 1e-9:
                sensitive_jobs = _jobs(selection_ids, by_id)
                sensitivity_vectors, sensitive_timing, _sensitive_checks = extract_embeddings_v2(
                    sensitive_jobs,
                    encoder,
                    cache_root,
                    spec,
                    noise_id,
                    protocol_rows,
                    snr_db,
                    noise_seed,
                    sample_rate,
                    False,
                )
                timing_rows.append(sensitive_timing)
                for budget in budgets:
                    fit_ids, val_ids = selection[budget]
                    noisy_choice = select_hyperparameters(
                        _vectors(fit_ids, sensitivity_vectors),
                        _labels(fit_ids, by_id),
                        _vectors(val_ids, sensitivity_vectors),
                        _labels(val_ids, by_id),
                        "rbf_svm",
                        standardize=bool(config.get("standardize", False)),
                        search_version=search_version,
                    )
                    if (budget, "rbf_svm") not in frozen:
                        continue
                    clean_c, clean_gamma, _score = frozen[(budget, "rbf_svm")]
                    changed = float(noisy_choice.selected_c) != float(clean_c) or str(noisy_choice.selected_gamma) != str(clean_gamma)
                    sensitivity_rows.append(
                        {
                            "encoder": encoder_name,
                            "budget": budget,
                            "classifier": "rbf_svm",
                            "clean_C": clean_c,
                            "clean_gamma": clean_gamma if clean_gamma is not None else "",
                            "snr0_C": noisy_choice.selected_c,
                            "snr0_gamma": noisy_choice.selected_gamma if noisy_choice.selected_gamma is not None else "",
                            "cell_changed": changed,
                            "snr0_at_rbf_upper_boundary": bool(float(noisy_choice.selected_c) == max(RBF_C_GRID)),
                            "regime": "both_noisy_fit_and_validate",
                            "used_for_official_scores": False,
                        }
                    )
                    for grid in noisy_choice.grid_rows:
                        grid_rows.append(
                            {
                                "run_id": config["run_id"],
                                "encoder": encoder_name,
                                "noise": noise_id,
                                "stage": "snr0_sensitivity",
                                "enrollment_seed": -1,
                                "budget": budget,
                                "classifier": "rbf_svm",
                                **identity,
                                "C": grid["C"],
                                "gamma": grid["gamma"],
                                "gamma_numeric": grid.get("gamma_numeric", ""),
                                "mean_macro_f1": grid["mean_macro_f1"],
                                "convergence_warnings": grid["convergence_warnings"],
                                "n_iter": grid["n_iter"],
                                "selected": bool(grid.get("selected", False)),
                                "at_rbf_upper_boundary": bool(grid.get("at_rbf_upper_boundary", False)),
                            }
                        )

        condition_vectors = {"clean": clean_vectors}
        condition_names = {"clean": "clean"}
        for condition in conditions:
            if condition["name"] == "clean":
                continue
            snr_db = float(condition["snr_db"])
            noise_id = cache_noise_id(noise_seed, snr_db, content_hash)
            condition_names[condition["name"]] = noise_id
            vectors, timing, checks = extract_embeddings_v2(
                _jobs(test_ids, by_id),
                encoder,
                cache_root,
                spec,
                noise_id,
                protocol_rows,
                snr_db,
                noise_seed,
                sample_rate,
                measure_snr=bool(config.get("verify_snr", False)),
            )
            timing_rows.append(timing)
            condition_vectors[condition["name"]] = vectors
            for check in checks:
                check["target_snr_db"] = snr_db
                check["abs_error_db"] = abs(float(check["measured_snr_db"]) - snr_db)
                snr_checks.append(check)

        labels = sorted(runnable)
        for condition in conditions:
            noise_name = condition_names[condition["name"]]
            test_vectors = condition_vectors[condition["name"]]
            for seed in seeds:
                for budget in budgets:
                    train_rows = subsets[
                        (subsets["speaker_id"].astype(str).isin(runnable))
                        & (subsets["enrollment_seed"].astype(int) == seed)
                        & (subsets["rank"].astype(int) < budget)
                        & (subsets["partition"] == partition)
                    ].sort_values(["speaker_id", "rank"])
                    train_ids = train_rows["utterance_id"].astype(str).tolist()
                    y_train = _labels(train_ids, by_id)
                    y_test = _labels(test_ids, by_id)
                    if set(y_train) != set(y_test) or set(y_train) != set(runnable):
                        raise RuntimeError("Closed-set check failed: enrollment and test speakers differ")
                    x_train = _vectors(train_ids, clean_vectors)
                    x_test = _vectors(test_ids, test_vectors)
                    groups = train_rows["video_id"].astype(str).to_numpy()
                    for classifier in config["classifiers"]:
                        selected_c, selected_gamma, validation_score = frozen[(budget, classifier)]
                        frozen_value = None if classifier == "centroid" else (selected_c, selected_gamma)
                        result = fit_and_predict(
                            x_train,
                            y_train,
                            groups,
                            x_test,
                            classifier,
                            standardize=bool(config.get("standardize", False)),
                            seed=seed,
                            frozen=frozen_value,
                        )
                        if classifier != "centroid" and result.selection_rule != "frozen_from_clean_enrollment_holdout":
                            raise RuntimeError("A scored cell searched for settings again")
                        scores = score_predictions(y_test, result.y_pred.astype(str), labels)
                        metric_rows.append(
                            {
                                "run_id": config["run_id"],
                                **identity,
                                "encoder": encoder_name,
                                "encoder_revision": encoder.revision,
                                "noise": noise_name,
                                "enrollment_seed": seed,
                                "budget": budget,
                                "classifier": classifier,
                                "accuracy": scores["accuracy"],
                                "macro_f1": scores["macro_f1"],
                                "n_train": len(train_ids),
                                "n_test": len(test_ids),
                                "n_speakers": len(runnable),
                                "fit_seconds": result.fit_seconds,
                                "predict_seconds": result.predict_seconds,
                                "standardize": bool(config.get("standardize", False)),
                            }
                        )
                        hyper_rows.append(
                            {
                                "run_id": config["run_id"],
                                **identity,
                                "encoder": encoder_name,
                                "noise": noise_name,
                                "enrollment_seed": seed,
                                "budget": budget,
                                "classifier": classifier,
                                "selected_C": "" if selected_c is None else selected_c,
                                "selected_gamma": "" if selected_gamma is None else selected_gamma,
                                "validation_macro_f1": "" if validation_score is None else validation_score,
                                "cv_macro_f1": "" if validation_score is None else validation_score,
                                "tuning_skipped": False,
                                "n_splits": 0 if classifier == "centroid" else 1,
                                "selection_rule": result.selection_rule,
                                "convergence_warnings": result.convergence_warnings,
                                "n_iter": "" if result.n_iter is None else result.n_iter,
                                "settings_frozen_across_seeds": True,
                            }
                        )
                        for utterance_id, truth, prediction in zip(test_ids, y_test, result.y_pred.astype(str)):
                            prediction_rows.append(
                                {
                                    "run_id": config["run_id"],
                                    **identity,
                                    "encoder": encoder_name,
                                    "noise": noise_name,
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

    if snr_checks:
        worst = max(float(row["abs_error_db"]) for row in snr_checks)
        if worst > SNR_TOLERANCE_DB:
            raise RuntimeError(f"Measured SNR missed the target by {worst:.3f} dB (tolerance {SNR_TOLERANCE_DB} dB)")
        (output / "snr_check.json").write_text(
            json.dumps(
                {
                    "tolerance_db": SNR_TOLERANCE_DB,
                    "n_measured": len(snr_checks),
                    "max_abs_error_db": worst,
                    "sample": snr_checks[:8],
                },
                indent=2,
            ),
            encoding="utf-8",
        )
    (output / "selection_summary.json").write_text(
        json.dumps(
            {
                "tuning_rule": tuning_rule,
                "rbf_C_grid": list(RBF_C_GRID),
                "any_selected_rbf_C_is_100": any(bool(row["at_rbf_upper_boundary"]) for row in selected_summary),
                "selected": selected_summary,
                "sensitivity": sensitivity_rows,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    predictions = pd.DataFrame(prediction_rows)
    metrics = pd.DataFrame(metric_rows)
    deltas = paired_svm_deltas(metrics) if not metrics.empty else pd.DataFrame()
    errors = verify_predictions(predictions, metrics, deltas)
    if errors:
        raise RuntimeError("Result accounting failed:\n" + "\n".join(errors))
    predictions.to_csv(output / "predictions.csv", index=False)
    metrics.to_csv(output / "metrics.csv", index=False)
    deltas.to_csv(output / "paired_deltas.csv", index=False)
    pd.DataFrame(hyper_rows).to_csv(output / "hyperparameters.csv", index=False)
    pd.DataFrame(grid_rows).to_csv(output / "cv_grid.csv", index=False)
    pd.DataFrame(timing_rows).to_csv(output / "timing.csv", index=False)
    pd.DataFrame(sensitivity_rows).to_csv(output / "selection_sensitivity.csv", index=False)
    (output / "speakers.json").write_text(json.dumps({"runnable": runnable, "skipped": skipped}, indent=2), encoding="utf-8")
    (output / "encoders.json").write_text(json.dumps(encoder_records, indent=2), encoding="utf-8")
    write_environment(
        output / "environment.json",
        {"run_id": config["run_id"], "synthetic": False, "cache_version": "v2", "encoders": encoder_records},
    )
    print(f"wrote {output}", flush=True)
    return "ok"
