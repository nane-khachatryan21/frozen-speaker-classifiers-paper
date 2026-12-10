"""DEMAND and MUSAN pools for the 18 November protocol.

Odd alphabetical DEMAND environments, 1-based, are the secondary tuning pool.
Even environments are the secondary test pool. The primary familiar pool is
all 17. MUSAN is never a tuning pool.
"""

from __future__ import annotations

from pathlib import Path

from speaker_id.noise import list_noise_files, noise_manifest_rows, protocol_noise_rows


def split_demand(rows: list[dict]) -> dict[str, list[dict]]:
    """Split protocol-channel rows. The two groups are disjoint and exhaustive."""
    environments = sorted({str(row["environment"]) for row in rows})
    tune_names = {name for index, name in enumerate(environments, start=1) if index % 2 == 1}
    test_names = {name for index, name in enumerate(environments, start=1) if index % 2 == 0}
    if tune_names & test_names:
        raise ValueError("DEMAND tuning and test environments overlap")
    if tune_names | test_names != set(environments):
        raise ValueError("DEMAND split dropped an environment")
    tune = [row for row in rows if str(row["environment"]) in tune_names]
    test = [row for row in rows if str(row["environment"]) in test_names]
    return {
        "environments": environments,
        "tune_environments": sorted(tune_names),
        "test_environments": sorted(test_names),
        "tune_rows": tune,
        "test_rows": test,
        "all_rows": list(rows),
    }


def musan_noise_rows(musan_root: Path) -> list[dict]:
    """MUSAN noise subset only. Speech and music files are not protocol noise."""
    if not musan_root.exists():
        raise FileNotFoundError(f"MUSAN root is not available: {musan_root}")
    rows = []
    for path in list_noise_files(musan_root):
        parts = {part.lower() for part in path.parts}
        if "speech" in parts or "music" in parts:
            continue
        if "noise" not in parts:
            continue
        rows.append(
            {
                "environment": path.parent.name,
                "channel": "noise",
                "path": str(path),
                "sha256": "",
                "partition": "musan_noise_subset",
                "protocol_use": "held_out_from_tuning",
            }
        )
    if not rows:
        raise FileNotFoundError(f"No MUSAN noise files were found under {musan_root}")
    return rows


def cache_identity_report(rows: list[dict]) -> dict:
    """Cache ids for one seed and SNR. Named pools cannot share a directory."""
    from speaker_id.embed import cache_noise_id
    from speaker_id.noise import manifest_content_hash

    split = split_demand(rows)
    hashes = {
        "demand_all": manifest_content_hash(split["all_rows"]),
        "demand_tune": manifest_content_hash(split["tune_rows"]),
        "demand_test": manifest_content_hash(split["test_rows"]),
    }
    examples = {name: cache_noise_id(0, 0.0, digest, pool=name) for name, digest in hashes.items()}
    if len(set(examples.values())) != len(examples):
        raise RuntimeError("Noise-pool cache ids are not distinct")
    if examples["demand_all"] != cache_noise_id(0, 0.0, hashes["demand_all"]):
        raise RuntimeError("The full DEMAND pool no longer uses the historical cache id")
    return {
        "content_hashes": hashes,
        "cache_id_seed0_snr0": examples,
        "pools_cannot_share_a_cache": True,
        "historical_demand_all_id_preserved": True,
    }


def pool_report(noise_root: Path, musan_root: Path | None) -> dict:
    rows = protocol_noise_rows(noise_manifest_rows(noise_root))
    split = split_demand(rows)
    musan_status = "missing"
    musan_count = 0
    if musan_root is not None and musan_root.exists():
        musan = musan_noise_rows(musan_root)
        musan_status = "present"
        musan_count = len(musan)
    return {
        "n_demand_environments": len(split["environments"]),
        "tune_environments": split["tune_environments"],
        "test_environments": split["test_environments"],
        "pools_disjoint": True,
        "noise_added_to": "test_recordings_only",
        "enrollment_audio": "original",
        "musan_status": musan_status,
        "n_musan_noise_files": musan_count,
        "musan_in_hyperparameter_selection": False,
        "musan_description": "Held out from back-end tuning. Both retained encoder training recipes used MUSAN.",
    }
