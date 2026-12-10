"""Secondary DEMAND tuning and the development scoring rehearsal.

Primary settings are imported. This module does not retune them. Secondary
settings are selected on original-audio fit embeddings and noisy validation
from the odd DEMAND environments only. MUSAN is never used for selection.
"""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd

from speaker_id.audio import sha256_file
from speaker_id.classifiers import select_averaged_macro_f1
from speaker_id.config import resolve_path
from speaker_id.corrected import SNR_TOLERANCE_DB, _jobs, _labels, _vectors
from speaker_id.embed import cache_noise_id, extract_embeddings_v2
from speaker_id.encoders import FrozenEncoder
from speaker_id.environment import write_environment
from speaker_id.followup import _finite_check, _score_with_frozen
from speaker_id.noise import manifest_content_hash
from speaker_id.paper import assert_method_alignment
from speaker_id.pools import musan_noise_rows, split_demand
from speaker_id.settings import load_frozen_settings

FINAL_BLOCKS = ["primary_familiar", "primary_heldout", "secondary_heldout", "musan_primary", "musan_secondary"]


def _settings_cover(settings: dict, encoders: list[str], budgets: list[int], classifiers: list[str]) -> list[str]:
    missing = []
    for encoder in encoders:
        for budget in budgets:
            for classifier in classifiers:
                if classifier == "centroid":
                    continue
                if (encoder, int(budget), classifier) not in settings:
                    missing.append(f"{encoder} budget {budget} {classifier}")
    return missing


def run_secondary_tune(**context) -> str:
    """Fit on original audio and select at 0, 10, and 20 dB on the tuning pool."""
    config = context["config"]
    output: Path = context["output"]
    output.mkdir(parents=True, exist_ok=True)
    split = split_demand(context["protocol_rows"])
    tune_rows = split["tune_rows"]
    tune_hash = manifest_content_hash(tune_rows)
    (output / "demand_pools.json").write_text(
        json.dumps(
            {
                "tune_environments": split["tune_environments"],
                "test_environments": split["test_environments"],
                "tune_content_hash": tune_hash,
                "musan_used_for_selection": False,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    by_id = context["by_id"]
    selection = context["selection"]
    budgets = context["budgets"]
    sample_rate = context["sample_rate"]
    spec = context["spec"]
    cache_root = context["cache_root"]
    snrs = [float(value) for value in config.get("secondary_snrs", [0, 10, 20])]
    noise_seeds = [int(value) for value in config.get("noise_seeds", [0, 1, 2])]
    rows = []
    grid_rows = []
    snr_rows = []
    for encoder_name in config["encoders"]:
        encoder = FrozenEncoder(encoder_name, cache_root)
        print(f"loading {encoder_name}", flush=True)
        encoder.load()
        fit_ids = sorted({utterance for budget in budgets for utterance in selection[budget][0]})
        val_ids = sorted({utterance for budget in budgets for utterance in selection[budget][1]})
        clean, _timing, _checks = extract_embeddings_v2(
            _jobs(fit_ids + val_ids, by_id),
            encoder,
            cache_root,
            spec,
            "clean",
            tune_rows,
            None,
            0,
            sample_rate,
            False,
        )
        _finite_check(clean, f"{encoder_name} secondary fit")
        noisy = {}
        for noise_seed in noise_seeds:
            for snr in snrs:
                noise_id = cache_noise_id(noise_seed, snr, tune_hash, pool="demand_tune")
                vectors, _timing, checks = extract_embeddings_v2(
                    _jobs(val_ids, by_id),
                    encoder,
                    cache_root,
                    spec,
                    noise_id,
                    tune_rows,
                    snr,
                    noise_seed,
                    sample_rate,
                    measure_snr=bool(config.get("verify_snr", True)),
                )
                _finite_check(vectors, noise_id)
                if config.get("verify_snr", True):
                    _check_snr(checks, len(val_ids), encoder_name, noise_id, snr, snr_rows)
                noisy[(noise_seed, snr)] = vectors
        for budget in budgets:
            fit_list, val_list = selection[budget]
            x_fit = _vectors(fit_list, clean)
            y_fit = _labels(fit_list, by_id)
            for classifier in config["classifiers"]:
                if classifier == "centroid":
                    continue
                for snr in snrs:
                    validations = []
                    for noise_seed in noise_seeds:
                        validations.append((_vectors(val_list, noisy[(noise_seed, snr)]), _labels(val_list, by_id)))
                    print(f"secondary select {encoder_name} budget {budget} {classifier} {snr} dB", flush=True)
                    chosen = select_averaged_macro_f1(
                        x_fit,
                        y_fit,
                        validations,
                        classifier,
                        standardize=bool(config.get("standardize", False)),
                        search_version=str(config.get("search_version", "v2")),
                    )
                    rows.append(
                        {
                            "encoder": encoder_name,
                            "budget": int(budget),
                            "classifier": classifier,
                            "snr_db": snr,
                            "selected_C": chosen.selected_c,
                            "selected_gamma": "" if chosen.selected_gamma is None else chosen.selected_gamma,
                            "validation_macro_f1": chosen.cv_macro_f1,
                            "n_assignments": len(noise_seeds),
                            "boundary_unresolved": chosen.boundary_unresolved,
                            "selection_rule": chosen.selection_rule,
                            "noise_pool": "demand_tune",
                        }
                    )
                    for grid in chosen.grid_rows:
                        grid_rows.append({"encoder": encoder_name, "budget": int(budget), "classifier": classifier, "snr_db": snr, **grid})
    payload = {
        "tuning_rule": "original_fit_noisy_validation_demand_tune_pool",
        "search_version": str(config.get("search_version", "v2")),
        "noise_pool": "demand_tune",
        "snrs": snrs,
        "noise_seeds": noise_seeds,
        "settings": rows,
        "test_predictions_written": False,
    }
    (output / "frozen_settings_secondary.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    pd.DataFrame(rows).to_csv(output / "selected_settings.csv", index=False)
    pd.DataFrame(grid_rows).to_csv(output / "cv_grid.csv", index=False)
    pd.DataFrame(snr_rows).to_csv(output / "snr_check.csv", index=False)
    print(f"secondary tuning wrote {output / 'frozen_settings_secondary.json'}", flush=True)
    return "ok"


def _load_secondary(path: Path) -> dict[tuple, tuple]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    found = {}
    for row in payload["settings"]:
        gamma = row["selected_gamma"]
        found[(str(row["encoder"]), int(row["budget"]), str(row["classifier"]), float(row["snr_db"]))] = (
            float(row["selected_C"]),
            None if gamma in ("", None) else gamma,
            float(row["validation_macro_f1"]),
        )
    return found


def run_protocol_score(**context) -> str:
    """Score imported settings. Primary settings are not selected again."""
    config = context["config"]
    output: Path = context["output"]
    primary_path = resolve_path(config["frozen_settings_path"])
    primary = load_frozen_settings(primary_path)
    missing = _settings_cover(primary, config["encoders"], context["budgets"], config["classifiers"])
    if missing:
        raise RuntimeError("Primary frozen settings are missing cells:\n" + "\n".join(missing))
    blocks = list(config.get("score_blocks", ["primary_familiar"]))
    final = config["partition"] == "final"
    snrs = [float(value) for value in config.get("score_snrs", [0, 10, 20])]
    noise_seeds = [int(value) for value in config.get("noise_seeds", [0, 1, 2])]
    if final and (
        len(context["runnable"]) != int(context["protocol"]["n_final_speakers"])
        or blocks != FINAL_BLOCKS
        or snrs != [0, 10, 20]
        or noise_seeds != [0, 1, 2]
        or context["seeds"] != context["protocol"]["enrollment_seeds"]
        or context["budgets"] != context["protocol"]["budgets"]
        or set(config["classifiers"]) != {"centroid", "logistic_regression", "linear_svm", "rbf_svm"}
        or config.get("standardize", False)
        or config.get("crop_seconds") != 2.0
        or context["sample_rate"] != 16000
        or not config.get("verify_snr", True)
    ):
        raise RuntimeError("Final scoring config differs from the frozen experimental matrix.")
    secondary = None
    secondary_path = None
    if any(block in {"secondary_heldout", "musan_secondary"} for block in blocks):
        secondary_path = resolve_path(config["secondary_settings_path"])
        secondary = _load_secondary(secondary_path)
        for block in blocks:
            for encoder_name in config["encoders"]:
                _setting_passes(block, primary, secondary, encoder_name, context["budgets"], config["classifiers"], snrs)
    split = split_demand(context["protocol_rows"])
    pools = {
        "demand_all": (split["all_rows"], manifest_content_hash(split["all_rows"])),
        "demand_test": (split["test_rows"], manifest_content_hash(split["test_rows"])),
    }
    if any(block.startswith("musan") for block in blocks):
        musan_rows = _hash_ready(resolve_path(config["musan_root"]))
        pools["musan_noise"] = (musan_rows, manifest_content_hash(musan_rows))
    by_id = context["by_id"]
    test_ids = context["test_ids"]
    enroll_ids = context["enroll_ids"]
    sample_rate = context["sample_rate"]
    spec = context["spec"]
    cache_root = context["cache_root"]
    from speaker_id.followup import _enrollment_frame

    subsets = _enrollment_frame(context, context["runnable"])
    test_jobs = _jobs(test_ids, by_id)
    prediction_rows = []
    metric_rows = []
    hyper_rows = []
    extraction_rows = []
    snr_rows = []
    encoder_records = []
    encoder_reference = {}
    preflight = context.get("preflight", False)
    loaded_encoders = {}
    if final:
        encoder_file = resolve_path(config["development_encoder_records"])
        encoder_reference = {row["name"]: row for row in json.loads(encoder_file.read_text(encoding="utf-8"))}
        if set(encoder_reference) != set(config["encoders"]):
            raise RuntimeError("Final encoder names differ from development checkpoints.")
        reference_path = resolve_path(config["development_noise_pools"])
        reference_hashes = json.loads(reference_path.read_text(encoding="utf-8"))["content_hashes"]
        actual_tune_hash = manifest_content_hash(split["tune_rows"])
        if (
            len(split["environments"]) != 17
            or any(reference_hashes[name] != pools[name][1] for name in ("demand_all", "demand_test"))
            or reference_hashes["demand_tune"] != actual_tune_hash
        ):
            raise RuntimeError("Final DEMAND recordings differ from the development rehearsal.")
        for encoder_name, expected in encoder_reference.items():
            encoder = FrozenEncoder(encoder_name, cache_root)
            print(f"checking frozen checkpoint {encoder_name}", flush=True)
            encoder.load(revision=expected["revision"])
            if encoder.spec["hf_id"] != expected["hf_id"] or encoder.weight_sha256 != expected["weight_sha256"]:
                raise RuntimeError(f"Encoder checkpoint differs from development: {encoder_name}")
            loaded_encoders[encoder_name] = encoder
        if preflight:
            print(f"Final preflight passed: {len(context['runnable'])} speakers, {len(test_ids)} test crops, "
                  f"{len(pools['musan_noise'][0])} MUSAN noise files and {len(loaded_encoders)} frozen checkpoints.",
                  flush=True)
            return "ok"
        predictions_dir = output / "predictions"
        predictions_dir.mkdir(exist_ok=False)
        provenance = {
            "primary_settings_sha256": sha256_file(primary_path),
            "secondary_settings_sha256": sha256_file(secondary_path),
            "noise_pool_hashes": {name: entry[1] for name, entry in pools.items()},
            "demand_tune_hash": actual_tune_hash,
            "demand_tune_environments": split["tune_environments"],
            "demand_test_environments": split["test_environments"],
            "n_musan_noise_files": len(pools["musan_noise"][0]),
            "content_clearance": json.loads(
                (resolve_path(config["paths"]["manifest_dir"]) / "final_content_clearance.json").read_text(encoding="utf-8")
            ),
        }
        (output / "provenance.json").write_text(json.dumps(provenance, indent=2), encoding="utf-8")

    def save_predictions(rows):
        frame = pd.DataFrame(rows)
        assert_method_alignment(frame)
        first = rows[0]
        suffix = f"{first['encoder']}__{first['tuning_rule']}__{first['noise_pool']}__{first['snr_db']}"
        path = predictions_dir / f"{suffix}.csv.gz"
        frame.to_csv(path, mode="a", header=not path.exists(), index=False,
                     compression={"method": "gzip", "compresslevel": 1})

    def save_geometry(frame):
        compression = {"method": "gzip", "compresslevel": 1} if final else None
        frame.to_csv(geometry_path, mode="a", index=False, header=not geometry_path.exists(), compression=compression)

    geometry_path = output / ("cosine_pairs.csv.gz" if final else "cosine_pairs.csv")
    if not final:
        geometry_path.unlink(missing_ok=True)
    for encoder_name in config["encoders"]:
        if final:
            encoder = loaded_encoders.pop(encoder_name)
        else:
            encoder = FrozenEncoder(encoder_name, cache_root)
            print(f"loading {encoder_name}", flush=True)
            encoder.load()
        clean, _timing, _checks = extract_embeddings_v2(
            _jobs(set(enroll_ids) | set(test_ids), by_id),
            encoder,
            cache_root,
            spec,
            "clean",
            split["all_rows"],
            None,
            0,
            sample_rate,
            False,
        )
        _finite_check(clean, encoder_name)
        extraction_rows.append(_timing)
        encoder_records.append(asdict(encoder.record("ok", "embedded fixed crops", synthetic=False)))
        noisy_cache = {}
        for block in blocks:
            pool_name, regime = _block_pool(block)
            rows, content_hash = pools[pool_name]
            passes = _setting_passes(block, primary, secondary, encoder_name, context["budgets"], config["classifiers"], snrs)
            for pass_settings, pass_snrs, include_original in passes:
                condition_vectors = {}
                condition_names = {}
                if include_original:
                    condition_vectors["original"] = clean
                    condition_names["original"] = ("no_added_noise", None, None, "original")
                for noise_seed in noise_seeds:
                    for snr in pass_snrs:
                        noise_id = cache_noise_id(noise_seed, snr, content_hash, pool=pool_name)
                        if noise_id not in noisy_cache:
                            vectors, timing, checks = extract_embeddings_v2(
                                test_jobs,
                                encoder,
                                cache_root,
                                spec,
                                noise_id,
                                rows,
                                snr,
                                noise_seed,
                                sample_rate,
                                measure_snr=bool(config.get("verify_snr", True)),
                            )
                            noisy_cache[noise_id] = vectors
                            extraction_rows.append(timing)
                            if config.get("verify_snr", True):
                                _check_snr(checks, len(test_ids), encoder_name, noise_id, snr, snr_rows)
                            save_geometry(_geometry(encoder_name, pool_name, noise_seed, snr, enroll_ids, test_ids, clean, vectors, by_id))
                        vectors = noisy_cache[noise_id]
                        key = f"{pool_name}_s{noise_seed}_{snr}"
                        condition_vectors[key] = vectors
                        condition_names[key] = (noise_id, noise_seed, snr, pool_name)
                if include_original:
                    save_geometry(_geometry(encoder_name, "original", -1, None, enroll_ids, test_ids, clean, clean, by_id))
                identity = dict(context["identity"])
                identity["tuning_rule"] = regime
                identity["noise_pool"] = pool_name
                predictions, metrics, hyperparameters = _score_with_frozen(
                    output,
                    config,
                    by_id,
                    context["runnable"],
                    context["seeds"],
                    context["budgets"],
                    subsets,
                    test_ids,
                    clean,
                    condition_vectors,
                    condition_names,
                    pass_settings,
                    identity,
                    encoder_name,
                    bool(config.get("standardize", False)),
                    prediction_sink=save_predictions if final else None,
                )
                prediction_rows.extend(predictions)
                metric_rows.extend(metrics)
                hyper_rows.extend(hyperparameters)
    if not final:
        predictions = pd.DataFrame(prediction_rows)
        assert_method_alignment(predictions)
        predictions.to_csv(output / "predictions.csv", index=False)
    metrics = pd.DataFrame(metric_rows)
    from speaker_id.metrics import paired_svm_deltas

    metrics.to_csv(output / "metrics.csv", index=False)
    paired_svm_deltas(metrics).to_csv(output / "paired_deltas.csv", index=False)
    pd.DataFrame(hyper_rows).to_csv(output / "hyperparameters.csv", index=False)
    pd.DataFrame(extraction_rows).to_csv(output / "embedding_timing.csv", index=False)
    pd.DataFrame(snr_rows).to_csv(output / "snr_check.csv", index=False)
    write_environment(output / "environment.json", {"run_id": config["run_id"], "encoders": encoder_records})
    if final:
        expected_shards = len(config["encoders"]) * (1 + len(blocks) * len(snrs))
        if len(list(predictions_dir.glob("*.csv.gz"))) != expected_shards:
            raise RuntimeError("The final output is missing prediction files.")
        (predictions_dir / "COMPLETE.json").write_text(
            json.dumps({"prediction_files": expected_shards, "n_test_crops": len(test_ids)}, indent=2),
            encoding="utf-8",
        )
    print(f"protocol score wrote {output}", flush=True)
    return "ok"



def _check_snr(checks, n_test, encoder_name, noise_id, snr, summary):
    errors = [abs(float(row["measured_snr_db"]) - snr) for row in checks]
    if len(errors) != n_test or not np.isfinite(errors).all() or max(errors) > SNR_TOLERANCE_DB:
        raise RuntimeError(f"SNR check failed for {encoder_name} {noise_id}")
    summary.append({
        "encoder": encoder_name,
        "noise_id": noise_id,
        "snr_db": snr,
        "n_measured": len(errors),
        "max_abs_error_db": max(errors),
        "tolerance_db": SNR_TOLERANCE_DB,
    })


def _geometry(encoder_name, pool_name, noise_seed, snr, enroll_ids, test_ids, enrollment_vectors, test_vectors, by_id) -> pd.DataFrame:
    from speaker_id.paper import geometry_frame

    speakers = by_id["speaker_id"].astype(str).to_dict()
    videos = by_id["video_id"].astype(str).to_dict()
    frame = geometry_frame(sorted(enroll_ids), list(test_ids), enrollment_vectors, test_vectors, speakers.__getitem__, videos.__getitem__)
    frame.insert(0, "encoder", encoder_name)
    frame.insert(1, "noise_pool", pool_name)
    frame.insert(2, "noise_seed", -1 if noise_seed is None else int(noise_seed))
    frame.insert(3, "snr_db", "none" if snr is None else float(snr))
    return frame


def _hash_ready(musan_root: Path) -> list[dict]:
    rows = musan_noise_rows(musan_root)
    for row in rows:
        row["sha256"] = sha256_file(Path(row["path"]))
        row["channel"] = "noise"
    return rows


def _block_pool(block: str) -> tuple[str, str]:
    if block == "primary_familiar":
        return "demand_all", "primary_familiar_demand"
    if block == "primary_heldout":
        return "demand_test", "primary_settings_on_heldout_demand"
    if block == "secondary_heldout":
        return "demand_test", "secondary_noisy_validation"
    if block in {"musan_primary", "musan_secondary"}:
        return "musan_noise", block
    raise ValueError(f"Unknown score block {block}")


def _setting_passes(block, primary, secondary, encoder_name, budgets, classifiers, snrs):
    """One pass uses one frozen setting for every condition in that pass."""
    if block in {"primary_familiar", "primary_heldout", "musan_primary"}:
        return [(primary, snrs, block == "primary_familiar")]
    if secondary is None:
        raise RuntimeError(f"{block} needs the secondary frozen settings")
    passes = []
    for snr in snrs:
        mapped = {}
        for budget in budgets:
            for classifier in classifiers:
                if classifier == "centroid":
                    continue
                key = (encoder_name, int(budget), classifier, float(snr))
                if key not in secondary:
                    raise KeyError(f"Secondary settings have no row for {key}")
                mapped[(encoder_name, int(budget), classifier)] = secondary[key]
        passes.append((mapped, [snr], False))
    return passes
