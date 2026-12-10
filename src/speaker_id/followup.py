"""Follow-up development runs. They do not rewrite the completed grid."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from speaker_id.classifiers import (
    fit_frozen_model,
    predict_fitted,
    select_hyperparameters,
)
from speaker_id.corrected import SNR_TOLERANCE_DB, _jobs, _labels, _vectors
from speaker_id.embed import cache_noise_id, extract_embeddings_v2, realize_paired
from speaker_id.encoders import FrozenEncoder
from speaker_id.environment import write_environment
from speaker_id.integrity import verify_predictions
from speaker_id.metrics import paired_svm_deltas, score_predictions
from speaker_id.settings import load_frozen_settings, settings_equal


def _reference_settings(path: str | Path) -> dict[tuple[str, int, str], tuple]:
    return load_frozen_settings(path)


def _write_settings(path: Path, tuning_rule: str, rows: list[dict], any_changed: bool) -> None:
    payload = {
        "tuning_rule": tuning_rule,
        "search_version": "v2",
        "any_changed_from_reference": any_changed,
        "primary_regime": "original_audio_fit_and_validate",
        "settings": rows,
    }
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _tuning_rows(selection: dict, by_id: pd.DataFrame) -> list[dict]:
    indexed = by_id
    rows = []
    for budget, (fit_ids, val_ids) in selection.items():
        fit_counts = pd.Series(_labels(fit_ids, indexed)).value_counts()
        val_counts = pd.Series(_labels(val_ids, indexed)).value_counts()
        rows.append(
            {
                "budget": int(budget),
                "n_fit_crops": len(fit_ids),
                "n_validation_crops": len(val_ids),
                "fit_crops_per_speaker_min": int(fit_counts.min()),
                "fit_crops_per_speaker_max": int(fit_counts.max()),
                "validation_crops_per_speaker_min": int(val_counts.min()),
                "validation_crops_per_speaker_max": int(val_counts.max()),
                "scored_enrollment_uses_budget_prefix": True,
            }
        )
    return rows


def _select_clean(encoder_name, budgets, selection, clean_vectors, by_id, classifiers, standardize, search_version):
    rows = []
    grid_rows = []
    chosen_map = {}
    for budget in budgets:
        fit_ids, val_ids = selection[budget]
        x_fit = _vectors(fit_ids, clean_vectors)
        y_fit = _labels(fit_ids, by_id)
        x_val = _vectors(val_ids, clean_vectors)
        y_val = _labels(val_ids, by_id)
        for classifier in classifiers:
            if classifier == "centroid":
                continue
            print(f"select {encoder_name} budget {budget} {classifier} {search_version}", flush=True)
            chosen = select_hyperparameters(
                x_fit, y_fit, x_val, y_val, classifier, standardize=standardize, search_version=search_version
            )
            chosen_map[(budget, classifier)] = chosen
            rows.append(
                {
                    "encoder": encoder_name,
                    "budget": budget,
                    "classifier": classifier,
                    "selected_C": chosen.selected_c,
                    "selected_gamma": "" if chosen.selected_gamma is None else chosen.selected_gamma,
                    "gamma_numeric": "" if chosen.gamma_numeric is None else chosen.gamma_numeric,
                    "validation_macro_f1": chosen.cv_macro_f1,
                    "convergence_warnings": chosen.convergence_warnings,
                    "boundary_unresolved": chosen.boundary_unresolved,
                    "selection_rule": chosen.selection_rule,
                    "regime": "original_audio_fit_and_validate",
                }
            )
            for grid in chosen.grid_rows:
                grid_rows.append(
                    {
                        "encoder": encoder_name,
                        "budget": budget,
                        "classifier": classifier,
                        "stage": "clean_selection_v2",
                        **grid,
                    }
                )
    return rows, grid_rows, chosen_map


def _score_with_frozen(
    output: Path,
    config: dict,
    by_id: pd.DataFrame,
    runnable: list[str],
    seeds: list[int],
    budgets: list[int],
    subsets_train,
    test_ids: list[str],
    clean_vectors: dict,
    condition_vectors: dict[str, dict],
    condition_names: dict[str, tuple],
    settings: dict,
    identity: dict,
    encoder_name: str,
    standardize: bool,
    prediction_sink=None,
) -> tuple[list[dict], list[dict], list[dict]]:
    """Fit each enrollment list once and apply it to every listed test condition."""
    prediction_rows = []
    metric_rows = []
    hyper_rows = []
    labels = sorted(runnable)
    for seed in seeds:
        for budget in budgets:
            train_rows = subsets_train[
                (subsets_train["enrollment_seed"].astype(int) == seed) & (subsets_train["rank"].astype(int) < budget)
            ].sort_values(["speaker_id", "rank"])
            train_ids = train_rows["utterance_id"].astype(str).tolist()
            y_train = _labels(train_ids, by_id)
            y_test = _labels(test_ids, by_id)
            if set(y_train) != set(runnable) or set(y_test) != set(runnable):
                raise RuntimeError("Closed-set check failed: enrollment and test speakers differ")
            x_train = _vectors(train_ids, clean_vectors)
            fitted = {}
            fit_seconds = {}
            for classifier in config["classifiers"]:
                frozen = None if classifier == "centroid" else settings[(encoder_name, budget, classifier)][:2]
                started = time.perf_counter()
                fitted[classifier] = fit_frozen_model(x_train, y_train, classifier, frozen, standardize=standardize)
                fit_seconds[classifier] = time.perf_counter() - started
            for condition_name, vectors in condition_vectors.items():
                label = condition_names[condition_name]
                noise_name, noise_seed, snr_db = label[0], label[1], label[2]
                noise_pool = label[3] if len(label) > 3 else identity.get("noise_pool", "")
                x_test = _vectors(test_ids, vectors)
                if not np.isfinite(x_test).all():
                    raise RuntimeError(f"Non-finite embeddings for {encoder_name} {condition_name}")
                condition_predictions = [] if prediction_sink else prediction_rows
                for classifier in config["classifiers"]:
                    model = fitted[classifier]
                    started = time.perf_counter()
                    predicted = predict_fitted(model, x_test).astype(str)
                    predict_seconds = time.perf_counter() - started
                    scores = score_predictions(y_test, predicted, labels)
                    metric_rows.append(
                        {
                            "run_id": config["run_id"],
                            **identity,
                            "encoder": encoder_name,
                            "noise": noise_name,
                            "noise_seed": -1 if noise_seed is None else int(noise_seed),
                            "snr_db": "none" if snr_db is None else float(snr_db),
                            "enrollment_seed": seed,
                            "budget": budget,
                            "classifier": classifier,
                            "accuracy": scores["accuracy"],
                            "macro_f1": scores["macro_f1"],
                            "n_train": len(train_ids),
                            "n_test": len(test_ids),
                            "n_speakers": len(runnable),
                            "noise_pool": noise_pool,
                            "fit_seconds": fit_seconds[classifier],
                            "predict_seconds": predict_seconds,
                            "fit_seconds_per_crop": fit_seconds[classifier] / max(len(train_ids), 1),
                            "predict_seconds_per_crop": predict_seconds / max(len(test_ids), 1),
                            "standardize": standardize,
                        }
                    )
                    selected_c = "" if classifier == "centroid" else settings[(encoder_name, budget, classifier)][0]
                    selected_gamma = "" if classifier == "centroid" else settings[(encoder_name, budget, classifier)][1]
                    hyper_rows.append(
                        {
                            "run_id": config["run_id"],
                            **identity,
                            "encoder": encoder_name,
                            "noise": noise_name,
                            "noise_seed": -1 if noise_seed is None else int(noise_seed),
                            "snr_db": "none" if snr_db is None else float(snr_db),
                            "enrollment_seed": seed,
                            "budget": budget,
                            "classifier": classifier,
                            "selected_C": "" if selected_c is None else selected_c,
                            "selected_gamma": "" if selected_gamma is None else selected_gamma,
                            "selection_rule": (
                                "cosine_to_l2_centroid"
                                if classifier == "centroid"
                                else (
                                    str(identity.get("tuning_rule", "frozen_from_clean_enrollment_holdout"))
                                    if config.get("experiment") == "protocol_score"
                                    else "frozen_from_clean_enrollment_holdout"
                                )
                            ),
                            "settings_frozen_across_seeds": True,
                            "convergence_warnings": model["warnings"],
                            "n_iter": "" if model["n_iter"] is None else model["n_iter"],
                        }
                    )
                    for utterance_id, truth, prediction in zip(test_ids, y_test, predicted):
                        condition_predictions.append(
                            {
                                "run_id": config["run_id"],
                                **identity,
                                "encoder": encoder_name,
                                "noise": noise_name,
                                "noise_pool": noise_pool,
                                "noise_seed": -1 if noise_seed is None else int(noise_seed),
                                "snr_db": "none" if snr_db is None else float(snr_db),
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
                if prediction_sink:
                    prediction_sink(condition_predictions)
    return prediction_rows, metric_rows, hyper_rows


def _finite_check(vectors: dict, label: str) -> None:
    for utterance_id, vector in vectors.items():
        if not np.isfinite(vector).all():
            raise RuntimeError(f"Non-finite embedding for {label} {utterance_id}")


def _pairing_records(protocol_rows, test_ids, noise_seeds, n_samples, sample_rate) -> list[dict]:
    rows = []
    for utterance_id in list(test_ids)[:4]:
        for noise_seed in noise_seeds:
            first, segment, start = realize_paired(protocol_rows, int(noise_seed), utterance_id, n_samples, sample_rate)
            second, segment_again, start_again = realize_paired(protocol_rows, int(noise_seed), utterance_id, n_samples, sample_rate)
            if start != start_again or first["sha256"] != second["sha256"] or not np.allclose(segment, segment_again):
                raise RuntimeError(f"Paired draw was not stable for {utterance_id} seed {noise_seed}")
            rows.append(
                {
                    "utterance_id": utterance_id,
                    "noise_seed": int(noise_seed),
                    "noise_sha256": first["sha256"],
                    "noise_environment": first["environment"],
                    "noise_channel": first["channel"],
                    "noise_start": int(start),
                    "noise_length": int(segment.size),
                }
            )
    return rows


def run_followup(experiment: str, **context) -> str:
    if experiment == "search_v2":
        return _run_search(**context)
    if experiment == "fit_clean_val_noisy":
        return _run_diagnostic(**context)
    if experiment == "noise_factors":
        return _run_noise(**context)
    if experiment == "secondary_tune":
        from speaker_id.protocol_v3 import run_secondary_tune

        return run_secondary_tune(**context)
    if experiment == "protocol_score":
        from speaker_id.protocol_v3 import run_protocol_score

        return run_protocol_score(**context)
    raise ValueError(f"Unknown experiment {experiment}")


def _run_search(**context) -> str:
    config = context["config"]
    output: Path = context["output"]
    by_id = context["by_id"]
    runnable = context["runnable"]
    budgets = context["budgets"]
    selection = context["selection"]
    selection_ids = context["selection_ids"]
    test_ids = context["test_ids"]
    spec = context["spec"]
    sample_rate = context["sample_rate"]
    protocol_rows = context["protocol_rows"]
    content_hash = context["content_hash"]
    cache_root = context["cache_root"]
    identity = context["identity"]
    search_version = context["search_version"]
    reference = _reference_settings(config["reference_settings"])
    standardize = bool(config.get("standardize", False))
    clean_id = cache_noise_id(0, None, content_hash)
    selected_rows = []
    grid_rows = []
    comparisons = []
    any_changed = False
    for encoder_name in config["encoders"]:
        encoder = FrozenEncoder(encoder_name, cache_root)
        print(f"loading {encoder_name}", flush=True)
        encoder.load()
        vectors, timing, _checks = extract_embeddings_v2(
            _jobs(selection_ids, by_id),
            encoder,
            cache_root,
            spec,
            clean_id,
            protocol_rows,
            None,
            0,
            sample_rate,
            False,
        )
        _finite_check(vectors, encoder_name)
        print(f"search {encoder_name}: cache hits {timing['cache_hits']} misses {timing['cache_misses']}", flush=True)
        rows, grids, _chosen = _select_clean(
            encoder_name, budgets, selection, vectors, by_id, config["classifiers"], standardize, search_version
        )
        selected_rows.extend(rows)
        grid_rows.extend(grids)
        for row in rows:
            key = (row["encoder"], int(row["budget"]), row["classifier"])
            previous = reference[key]
            current = (row["selected_C"], None if row["selected_gamma"] == "" else row["selected_gamma"])
            changed = not settings_equal(current, previous)
            any_changed = any_changed or changed
            comparisons.append({**row, "reference_C": previous[0], "reference_gamma": "" if previous[1] is None else previous[1], "changed": changed})
    tuning_rule = "clean_enrollment_video_holdout_frozen_v2" if any_changed else "clean_enrollment_video_holdout_frozen_v1"
    for row in selected_rows:
        row["tuning_rule"] = tuning_rule
    _write_settings(output / "frozen_settings.json", tuning_rule, selected_rows, any_changed)
    pd.DataFrame(selected_rows).to_csv(output / "selected_settings.csv", index=False)
    pd.DataFrame(grid_rows).to_csv(output / "cv_grid.csv", index=False)
    pd.DataFrame(comparisons).to_csv(output / "setting_changes.csv", index=False)
    pd.DataFrame(_tuning_rows(selection, by_id)).to_csv(output / "tuning_counts.csv", index=False)
    (output / "speakers.json").write_text(json.dumps({"runnable": runnable, "skipped": []}, indent=2), encoding="utf-8")
    decision = {
        "any_changed": any_changed,
        "tuning_rule": tuning_rule,
        "boundary_unresolved": any(bool(row["boundary_unresolved"]) for row in selected_rows),
        "stopping_rule": "One extension only. A selected C of 1000 or 10000, or gamma 0.001, is recorded and not extended again.",
        "test_predictions_written": False,
        "refit_written": False,
    }
    print(f"search complete, settings changed: {any_changed}", flush=True)
    if any_changed and bool(config.get("refit_if_changed", True)):
        refit_dir = Path(config["refit_output_dir"])
        if not refit_dir.is_absolute():
            from speaker_id.config import project_root

            refit_dir = project_root() / refit_dir
        print(f"refitting scored cells into {refit_dir}", flush=True)
        _refit_primary(context, refit_dir, tuning_rule, selected_rows)
        decision["refit_written"] = True
        decision["refit_output"] = str(refit_dir)
    elif not any_changed:
        print("selected settings match the completed grid; scored cells were not duplicated", flush=True)
    (output / "search_decision.json").write_text(json.dumps(decision, indent=2), encoding="utf-8")
    del test_ids, identity
    return "ok"


def _refit_primary(context: dict, output: Path, tuning_rule: str, selected_rows: list[dict]) -> None:
    config = dict(context["config"])
    config["run_id"] = config.get("refit_run_id", "dev_grid_v2")
    output.mkdir(parents=True, exist_ok=True)
    identity = dict(context["identity"])
    identity["tuning_rule"] = tuning_rule
    settings = {}
    for row in selected_rows:
        gamma = None if row["selected_gamma"] == "" else row["selected_gamma"]
        settings[(row["encoder"], int(row["budget"]), row["classifier"])] = (
            float(row["selected_C"]),
            gamma,
            float(row["validation_macro_f1"]),
        )
    _write_scored_conditions(
        output,
        config,
        context,
        settings,
        identity,
        noise_seeds=[0],
        snrs=[0.0],
        include_original=True,
    )


def _run_diagnostic(**context) -> str:
    config = context["config"]
    output: Path = context["output"]
    by_id = context["by_id"]
    budgets = context["budgets"]
    selection = context["selection"]
    spec = context["spec"]
    sample_rate = context["sample_rate"]
    protocol_rows = context["protocol_rows"]
    content_hash = context["content_hash"]
    cache_root = context["cache_root"]
    search_version = context["search_version"]
    reference = _reference_settings(config["reference_settings"])
    standardize = bool(config.get("standardize", False))
    snr_db = float(config.get("diagnostic_snr_db", 0))
    noise_seed = int(config.get("noise_seed", 0))
    clean_id = cache_noise_id(noise_seed, None, content_hash)
    noise_id = cache_noise_id(noise_seed, snr_db, content_hash)
    comparisons = []
    grid_rows = []
    for encoder_name in config["encoders"]:
        encoder = FrozenEncoder(encoder_name, cache_root)
        print(f"loading {encoder_name}", flush=True)
        encoder.load()
        fit_ids = sorted({utterance for budget in budgets for utterance in selection[budget][0]})
        val_ids = sorted({utterance for budget in budgets for utterance in selection[budget][1]})
        clean_vectors, _timing, _checks = extract_embeddings_v2(
            _jobs(fit_ids, by_id), encoder, cache_root, spec, clean_id, protocol_rows, None, noise_seed, sample_rate, False
        )
        noisy_vectors, _timing, _checks = extract_embeddings_v2(
            _jobs(val_ids, by_id),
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
        _finite_check(clean_vectors, encoder_name)
        _finite_check(noisy_vectors, encoder_name)
        for budget in budgets:
            budget_fit, budget_val = selection[budget]
            for classifier in config["classifiers"]:
                if classifier == "centroid":
                    continue
                print(f"diagnostic {encoder_name} budget {budget} {classifier}", flush=True)
                chosen = select_hyperparameters(
                    _vectors(budget_fit, clean_vectors),
                    _labels(budget_fit, by_id),
                    _vectors(budget_val, noisy_vectors),
                    _labels(budget_val, by_id),
                    classifier,
                    standardize=standardize,
                    search_version=search_version,
                )
                key = (encoder_name, int(budget), classifier)
                previous = reference[key]
                current = (chosen.selected_c, chosen.selected_gamma)
                changed = not settings_equal(current, previous)
                comparisons.append(
                    {
                        "encoder": encoder_name,
                        "budget": budget,
                        "classifier": classifier,
                        "regime": "fit_original_validate_added_noise",
                        "validation_snr_db": snr_db,
                        "noise_seed": noise_seed,
                        "selected_C": chosen.selected_c,
                        "selected_gamma": "" if chosen.selected_gamma is None else chosen.selected_gamma,
                        "gamma_numeric": "" if chosen.gamma_numeric is None else chosen.gamma_numeric,
                        "validation_macro_f1": chosen.cv_macro_f1,
                        "convergence_warnings": chosen.convergence_warnings,
                        "boundary_unresolved": chosen.boundary_unresolved,
                        "reference_C": previous[0],
                        "reference_gamma": "" if previous[1] is None else previous[1],
                        "changed_from_primary": changed,
                        "used_for_official_scores": False,
                    }
                )
                for grid in chosen.grid_rows:
                    grid_rows.append({"encoder": encoder_name, "budget": budget, "classifier": classifier, "stage": "fit_original_validate_noise", **grid})
    pd.DataFrame(comparisons).to_csv(output / "diagnostic_settings.csv", index=False)
    pd.DataFrame(grid_rows).to_csv(output / "cv_grid.csv", index=False)
    (output / "README.json").write_text(
        json.dumps(
            {
                "regime": "fit_original_validate_added_noise",
                "test_predictions_written": False,
                "promoted_to_primary": False,
                "note": "The both-noisy diagnostic in the completed grid fits and validates on added noise. This file fits on original audio and validates on paired noise from the same held-out enrollment videos.",
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"wrote {output}", flush=True)
    return "ok"


def _run_noise(**context) -> str:
    config = context["config"]
    output: Path = context["output"]
    settings_payload_path = Path(config["frozen_settings_path"])
    if not settings_payload_path.is_absolute():
        from speaker_id.config import project_root

        settings_payload_path = project_root() / settings_payload_path
    payload = json.loads(settings_payload_path.read_text(encoding="utf-8"))
    identity = dict(context["identity"])
    identity["tuning_rule"] = str(payload.get("tuning_rule", identity["tuning_rule"]))
    settings = load_frozen_settings(settings_payload_path)
    snrs = [float(condition["snr_db"]) for condition in config["noise_conditions"] if condition["name"] != "clean"]
    noise_seeds = [int(seed) for seed in config["noise_seeds"]]
    _write_scored_conditions(
        output,
        config,
        context,
        settings,
        identity,
        noise_seeds=noise_seeds,
        snrs=snrs,
        include_original=True,
    )
    return "ok"


def same_membership(reference_ids, scored_ids) -> bool:
    """Scored crops must be exactly the assigned test crops, with no extras and no gaps."""
    return {str(item) for item in reference_ids} == {str(item) for item in scored_ids}


def _write_scored_conditions(output, config, context, settings, identity, noise_seeds, snrs, include_original) -> None:
    from speaker_id.config import project_root

    output.mkdir(parents=True, exist_ok=True)
    by_id = context["by_id"]
    runnable = context["runnable"]
    seeds = context["seeds"]
    budgets = context["budgets"]
    enroll_ids = context["enroll_ids"]
    test_ids = context["test_ids"]
    spec = context["spec"]
    sample_rate = context["sample_rate"]
    protocol_rows = context["protocol_rows"]
    content_hash = context["content_hash"]
    cache_root = context["cache_root"]
    reference = config.get("membership_reference")
    if reference:
        reference_path = Path(reference)
        if not reference_path.is_absolute():
            reference_path = project_root() / reference_path
        previous_ids = set(pd.read_csv(reference_path, usecols=["utterance_id"])["utterance_id"].astype(str))
        if not same_membership(previous_ids, test_ids):
            raise RuntimeError("Scored test crops do not match the completed development grid")
    pairing = _pairing_records(protocol_rows, test_ids, noise_seeds, int(round(float(spec["crop_seconds"]) * sample_rate)), sample_rate)
    (output / "pairing_check.json").write_text(json.dumps(pairing, indent=2), encoding="utf-8")
    prediction_rows = []
    metric_rows = []
    hyper_rows = []
    timing_rows = []
    snr_checks = []
    encoder_records = []
    subsets = _enrollment_frame(context, runnable)
    for encoder_name in config["encoders"]:
        encoder = FrozenEncoder(encoder_name, cache_root)
        print(f"loading {encoder_name}", flush=True)
        encoder.load()
        clean_vectors, clean_timing, _unused = extract_embeddings_v2(
            _jobs(set(enroll_ids) | set(test_ids), by_id),
            encoder,
            cache_root,
            spec,
            cache_noise_id(0, None, content_hash),
            protocol_rows,
            None,
            0,
            sample_rate,
            False,
        )
        timing_rows.append(clean_timing)
        _finite_check(clean_vectors, f"{encoder_name} original")
        encoder_records.append(encoder.record("ok", f"embedding dim {next(iter(clean_vectors.values())).shape[0]}", synthetic=False).__dict__)
        condition_vectors = {}
        condition_names = {}
        if include_original:
            condition_vectors["original"] = clean_vectors
            condition_names["original"] = ("no_added_noise", None, None)
        for noise_seed in noise_seeds:
            for snr_db in snrs:
                noise_id = cache_noise_id(noise_seed, snr_db, content_hash)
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
                    measure_snr=bool(config.get("verify_snr", True)),
                )
                timing_rows.append(timing)
                _finite_check(vectors, noise_id)
                key = f"s{noise_seed}_{snr_db}"
                condition_vectors[key] = vectors
                condition_names[key] = (noise_id, noise_seed, snr_db)
                for check in checks:
                    measured = float(check["measured_snr_db"])
                    if measured < 0:
                        continue
                    error = abs(measured - float(snr_db))
                    if error > SNR_TOLERANCE_DB:
                        raise RuntimeError(f"Measured SNR missed {snr_db} dB by {error:.3f} dB")
                    snr_checks.append({**check, "target_snr_db": snr_db, "noise_seed": noise_seed, "abs_error_db": error})
        predictions, metrics, hypers = _score_with_frozen(
            output,
            config,
            by_id,
            runnable,
            seeds,
            budgets,
            subsets,
            test_ids,
            clean_vectors,
            condition_vectors,
            condition_names,
            settings,
            identity,
            encoder_name,
            bool(config.get("standardize", False)),
        )
        prediction_rows.extend(predictions)
        metric_rows.extend(metrics)
        hyper_rows.extend(hypers)
    predictions = pd.DataFrame(prediction_rows)
    metrics = pd.DataFrame(metric_rows)
    deltas = paired_svm_deltas(metrics)
    errors = verify_predictions(predictions, metrics, deltas)
    if errors:
        raise RuntimeError("Result accounting failed:\n" + "\n".join(errors[:20]))
    if snr_checks:
        worst = max(float(row["abs_error_db"]) for row in snr_checks)
        (output / "snr_check.json").write_text(
            json.dumps({"tolerance_db": SNR_TOLERANCE_DB, "n_measured": len(snr_checks), "max_abs_error_db": worst, "sample": snr_checks[:8]}, indent=2),
            encoding="utf-8",
        )
    predictions.to_csv(output / "predictions.csv", index=False)
    metrics.to_csv(output / "metrics.csv", index=False)
    deltas.to_csv(output / "paired_deltas.csv", index=False)
    pd.DataFrame(hyper_rows).to_csv(output / "hyperparameters.csv", index=False)
    pd.DataFrame(timing_rows).to_csv(output / "timing.csv", index=False)
    pd.DataFrame(_tuning_rows(context["selection"], by_id)).to_csv(output / "tuning_counts.csv", index=False)
    (output / "speakers.json").write_text(json.dumps({"runnable": runnable, "n_test": len(test_ids)}, indent=2), encoding="utf-8")
    (output / "encoders.json").write_text(json.dumps(encoder_records, indent=2), encoding="utf-8")
    write_environment(output / "environment.json", {"run_id": config["run_id"], "synthetic": False, "cache_version": "v2"})
    print(f"wrote {output}", flush=True)


def _enrollment_frame(context: dict, runnable: list[str]) -> pd.DataFrame:
    """The caller does not pass enrollment_subsets. Rebuild the needed rows from the manifest."""
    from speaker_id.config import paths_of, project_root, resolve_path
    from speaker_id.tables import read_table

    manifest_dir = resolve_path(paths_of(context["config"])["manifest_dir"], project_root())
    subsets = read_table(manifest_dir / "enrollment_subsets.csv")
    partition = context["config"]["partition"]
    return subsets[
        subsets["speaker_id"].astype(str).isin(runnable)
        & (subsets["partition"] == partition)
        & subsets["enrollment_seed"].astype(int).isin(context["seeds"])
    ].copy()
