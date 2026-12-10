"""Score-free checks for the overlap correction and the final partition."""

from __future__ import annotations

import json
from itertools import product
from shutil import copy2
from pathlib import Path

import pandas as pd

from speaker_id.audio import crop_from_start, load_audio, relocate_audio_paths, sha256_file
from speaker_id.config import load_config, paths_of, project_root, protocol_config, resolve_path
from speaker_id.integrity import verify_protocol
from speaker_id.overlap_expanded import (
    CROP_SECONDS,
    SAMPLE_RATE,
    measure_windows,
    model_input_sha256,
    rules_for,
    scope_ids,
)
from speaker_id.overlap_correction import boundary_actions, corrected_tables
from speaker_id.selection import selection_utterances
from speaker_id.tables import read_table

BUDGETS = (2, 5, 10, 20)


def _load(path: str) -> tuple[object, str]:
    waveform = crop_from_start(load_audio(Path(path), SAMPLE_RATE), SAMPLE_RATE, CROP_SECONDS)
    return waveform, model_input_sha256(waveform)


def verify_corrected_manifests(manifest_dir: Path, original_dir: Path, protocol: dict) -> dict:
    speakers = read_table(manifest_dir / "speakers.csv")
    assignments = read_table(manifest_dir / "crop_assignments.csv")
    subsets = read_table(manifest_dir / "enrollment_subsets.csv")
    original_assignments = read_table(original_dir / "crop_assignments.csv")
    errors = verify_protocol(speakers, assignments, subsets, protocol)
    if errors:
        raise RuntimeError("Corrected protocol check failed:\n" + "\n".join(errors[:20]))
    dev = set(speakers.loc[speakers["partition"].astype(str) == "dev", "speaker_id"].astype(str))
    if len(dev) != int(protocol["n_dev_speakers"]):
        raise RuntimeError(f"Development cohort is {len(dev)}, expected {protocol['n_dev_speakers']}")
    test_ids = set(
        assignments.loc[
            (assignments["partition"].astype(str) == "dev") & (assignments["role"].astype(str) == "test"),
            "utterance_id",
        ].astype(str)
    )
    original_test = set(
        original_assignments.loc[
            (original_assignments["partition"].astype(str) == "dev") & (original_assignments["role"].astype(str) == "test"),
            "utterance_id",
        ].astype(str)
    )
    if test_ids != original_test:
        raise RuntimeError("Corrected development test ids differ from the original test ids")
    seeds = [int(seed) for seed in protocol["enrollment_seeds"]]
    for speaker_id in sorted(dev):
        for seed in seeds:
            rows = subsets[
                (subsets["partition"].astype(str) == "dev")
                & (subsets["speaker_id"].astype(str) == speaker_id)
                & (subsets["enrollment_seed"].astype(int) == seed)
            ].sort_values("rank")
            ids = rows["utterance_id"].astype(str).tolist()
            if len(ids) != int(protocol["enrollment_pool_size"]) or len(set(ids)) != len(ids):
                raise RuntimeError(f"{speaker_id} seed {seed} enrollment list is not {protocol['enrollment_pool_size']} distinct crops")
            for budget in BUDGETS:
                prefix = ids[:budget]
                if len(set(prefix)) != budget:
                    raise RuntimeError(f"{speaker_id} seed {seed} budget {budget} is not distinct")
    pair = {"id10510/k-ns_KNyvc8/00006", "id10510/k-ns_KNyvc8/00007"}
    for seed in seeds:
        chosen = set(
            subsets.loc[
                (subsets["speaker_id"].astype(str) == "id10510") & (subsets["enrollment_seed"].astype(int) == seed),
                "utterance_id",
            ].astype(str)
        )
        if pair <= chosen:
            raise RuntimeError(f"id10510 seed {seed} still contains both identical inputs")
    return {
        "n_dev_speakers": len(dev),
        "n_final_speakers": int((speakers["partition"].astype(str) == "final").sum()),
        "n_test_ids": len(test_ids),
        "test_ids_match_original": True,
        "enrollment_inputs_distinct": True,
        "identical_pair_separated": True,
    }


def _pair_key(left: str, right: str) -> tuple[str, str]:
    return (left, right) if left <= right else (right, left)


def run_replacement_screen(config_path: str) -> None:
    """Compare replacement crops that the previous development screen did not cover."""
    config = load_config(config_path)
    root = project_root()
    protocol = protocol_config(config)
    corrected = resolve_path(paths_of(config)["manifest_dir"], root)
    original = resolve_path(config.get("original_manifest_dir", "manifests"), root)
    output = resolve_path(config["output_dir"], root)
    output.mkdir(parents=True, exist_ok=True)
    summary = verify_corrected_manifests(corrected, original, protocol)
    speakers = read_table(corrected / "speakers.csv")
    assignments = read_table(corrected / "crop_assignments.csv")
    subsets = read_table(corrected / "enrollment_subsets.csv")
    utterances = read_table(corrected / "utterances.csv")
    original_speakers = read_table(original / "speakers.csv")
    original_assignments = read_table(original / "crop_assignments.csv")
    original_subsets = read_table(original / "enrollment_subsets.csv")
    original_utterances = read_table(original / "utterances.csv")
    old_scope = scope_ids(original_utterances, original_speakers, original_assignments, original_subsets, protocol)
    changes = pd.read_csv(corrected / "enrollment_changes.csv")
    added = sorted(set(changes["added_utterance_id"].astype(str)))
    dev = sorted(speakers.loc[speakers["partition"].astype(str) == "dev", "speaker_id"].astype(str))
    paths = utterances.set_index(utterances["utterance_id"].astype(str))["audio_path"].astype(str).to_dict()
    roles = assignments.set_index(assignments["utterance_id"].astype(str))["role"].astype(str).to_dict()
    videos = utterances.set_index(utterances["utterance_id"].astype(str))["video_id"].astype(str).to_dict()
    test_by_speaker: dict[str, list[str]] = {}
    for utterance_id, role in roles.items():
        if role == "test":
            test_by_speaker.setdefault(utterance_id.split("/")[0], []).append(utterance_id)
    tuning: dict[str, set[str]] = {speaker: set() for speaker in dev}
    for budget in BUDGETS:
        fit_ids, val_ids = selection_utterances(utterances, assignments, subsets, dev, budget, "dev", protocol)
        for utterance_id in fit_ids + val_ids:
            tuning.setdefault(utterance_id.split("/")[0], set()).add(utterance_id)
    rows = []
    cache: dict[str, tuple] = {}

    def waveform(utterance_id: str):
        if utterance_id not in cache:
            cache[utterance_id] = _load(paths[utterance_id])
        return cache[utterance_id]

    n_covered = 0
    n_screened = 0
    for utterance_id in added:
        speaker_id = utterance_id.split("/")[0]
        partners = set(test_by_speaker.get(speaker_id, [])) | tuning.get(speaker_id, set())
        partners.discard(utterance_id)
        for other in sorted(partners):
            if videos.get(utterance_id) == videos.get(other):
                continue
            covered = utterance_id in old_scope["scope_ids"] and other in old_scope["scope_ids"]
            if covered:
                n_covered += 1
                rows.append(
                    {
                        "left_utterance_id": utterance_id,
                        "right_utterance_id": other,
                        "relation": "previously_in_scope",
                        "rules": "",
                        "screened_now": False,
                    }
                )
                continue
            left, left_hash = waveform(utterance_id)
            right, right_hash = waveform(other)
            windows = measure_windows(left, right)
            rules = rules_for(windows, exact_hash=left_hash == right_hash)
            chosen = windows["short"] if "short_lag" in rules else windows["broad"]
            relation = "replacement_vs_test" if roles.get(other) == "test" else "replacement_vs_tuning"
            rows.append(
                {
                    "left_utterance_id": utterance_id,
                    "right_utterance_id": other,
                    "relation": relation,
                    "rules": ";".join(rules),
                    "screened_now": True,
                    "abs_correlation": chosen["abs_correlation"],
                    "lag_sec": chosen["lag_sec"],
                    "overlap_sec": chosen["overlap_sec"],
                    "exact_hash": left_hash == right_hash,
                }
            )
            n_screened += 1
    flagged = [row for row in rows if row.get("rules")]
    pd.DataFrame(rows).to_csv(output / "replacement_pairs.csv", index=False)
    pd.DataFrame(flagged).to_csv(output / "replacement_candidates.csv", index=False)
    summary.update(
        {
            "n_replacement_crops": len(added),
            "n_pairs_already_in_previous_scope": n_covered,
            "n_pairs_screened_now": n_screened,
            "n_flagged": len(flagged),
            "manifests_modified": False,
        }
    )
    (output / "replacement_screen.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(
        f"replacement screen: {len(added)} crops, {n_covered} pairs already covered, {n_screened} screened, {len(flagged)} flagged",
        flush=True,
    )


def run_final_content_screen(config_path: str) -> None:
    """Exact and offset-aware screen of final enrollment lists against final test crops."""
    config = load_config(config_path)
    root = project_root()
    protocol = protocol_config(config)
    manifest_dir = resolve_path(paths_of(config)["manifest_dir"], root)
    output = resolve_path(config["output_dir"], root)
    output.mkdir(parents=True, exist_ok=True)
    speakers = read_table(manifest_dir / "speakers.csv")
    assignments = read_table(manifest_dir / "crop_assignments.csv")
    subsets = read_table(manifest_dir / "enrollment_subsets.csv")
    utterances = read_table(manifest_dir / "utterances.csv")
    final = set(speakers.loc[speakers["partition"].astype(str) == "final", "speaker_id"].astype(str))
    if len(final) != int(protocol["n_final_speakers"]):
        raise RuntimeError(f"Expected {protocol['n_final_speakers']} final speakers, found {len(final)}")
    errors = verify_protocol(speakers, assignments, subsets, protocol)
    if errors:
        raise RuntimeError("Final manifest integrity failed:\n" + "\n".join(errors[:20]))
    utterances = relocate_audio_paths(utterances, resolve_path(paths_of(config)["audio_root"], root))
    utterances = utterances.set_index("utterance_id")
    paths = utterances["audio_path"].astype(str).to_dict()
    enroll = subsets[(subsets["partition"].astype(str) == "final") & subsets["speaker_id"].astype(str).isin(final)]
    enroll_ids = sorted(set(enroll["utterance_id"].astype(str)))
    test_rows = assignments[
        (assignments["partition"].astype(str) == "final")
        & (assignments["role"].astype(str) == "test")
        & assignments["speaker_id"].astype(str).isin(final)
    ]
    test_ids = sorted(set(test_rows["utterance_id"].astype(str)))
    by_speaker_enroll: dict[str, list[str]] = {}
    by_speaker_test: dict[str, list[str]] = {}
    for utterance_id in enroll_ids:
        by_speaker_enroll.setdefault(utterance_id.split("/")[0], []).append(utterance_id)
    for utterance_id in test_ids:
        by_speaker_test.setdefault(utterance_id.split("/")[0], []).append(utterance_id)
    hashes: dict[str, str] = {}
    flagged = []
    n_pairs = 0
    for index, speaker_id in enumerate(sorted(final), start=1):
        if index == 1 or index % 20 == 0:
            print(f"final content speaker {index}/{len(final)}", flush=True)
        waves = {}
        for utterance_id in by_speaker_enroll.get(speaker_id, []) + by_speaker_test.get(speaker_id, []):
            path = Path(paths[utterance_id])
            if sha256_file(path) != str(utterances.at[utterance_id, "sha256"]):
                raise RuntimeError(f"Audio does not match the manifest: {utterance_id}")
            waveform, digest = _load(str(path))
            waves[utterance_id] = waveform
            hashes[utterance_id] = digest
        for left_id in by_speaker_enroll.get(speaker_id, []):
            for right_id in by_speaker_test.get(speaker_id, []):
                if left_id.split("/")[1] == right_id.split("/")[1]:
                    continue
                n_pairs += 1
                windows = measure_windows(waves[left_id], waves[right_id])
                exact = hashes[left_id] == hashes[right_id]
                rules = rules_for(windows, exact_hash=exact)
                if not rules:
                    continue
                chosen = windows["short"] if "short_lag" in rules else windows["broad"]
                flagged.append(
                    {
                        "speaker_id": speaker_id,
                        "left_utterance_id": left_id,
                        "right_utterance_id": right_id,
                        "rules": ";".join(rules),
                        "abs_correlation": chosen["abs_correlation"],
                        "lag_sec": chosen["lag_sec"],
                        "overlap_sec": chosen["overlap_sec"],
                        "exact_hash": exact,
                    }
                )
        del waves
    buckets: dict[str, list[str]] = {}
    for utterance_id, digest in hashes.items():
        buckets.setdefault(digest, []).append(utterance_id)
    exact_rows = []
    enroll_set = set(enroll_ids)
    test_set = set(test_ids)
    flagged_pairs = {(row["left_utterance_id"], row["right_utterance_id"]) for row in flagged}
    n_correlation_flags = len(flagged)
    for digest, ids in buckets.items():
        left = sorted(set(ids) & enroll_set)
        right = sorted(set(ids) & test_set)
        if not left or not right:
            continue
        exact_rows.append({"sha256": digest, "utterance_ids": ";".join(sorted(ids))})
        for left_id, right_id in product(left, right):
            if (left_id, right_id) not in flagged_pairs:
                flagged.append(
                    {
                        "speaker_id": left_id.split("/")[0],
                        "left_utterance_id": left_id,
                        "right_utterance_id": right_id,
                        "rules": "exact_hash",
                        "abs_correlation": 1.0,
                        "lag_sec": 0.0,
                        "overlap_sec": CROP_SECONDS,
                        "exact_hash": True,
                    }
                )
    columns = ["speaker_id", "left_utterance_id", "right_utterance_id", "rules", "abs_correlation",
               "lag_sec", "overlap_sec", "exact_hash"]
    candidates = pd.DataFrame(flagged, columns=columns)
    candidate_path = output / "final_content_candidates.csv"
    candidates.to_csv(candidate_path, index=False)
    pd.DataFrame(exact_rows, columns=["sha256", "utterance_ids"]).to_csv(output / "final_exact_hash_matches.csv", index=False)
    # Keep manually entered decisions intact when rerunning the same screen.
    from speaker_id.review_package import _aligned_stereo, _back_to_back, _peak_normalize, _write_pcm

    review_rows = []
    review_audio = output / "listening"
    for index, row in enumerate(candidates.itertuples(index=False), start=1):
        candidate_id = f"F{index:03d}"
        left, _ = _load(paths[row.left_utterance_id])
        right, _ = _load(paths[row.right_utterance_id])
        left, right = _peak_normalize(left), _peak_normalize(right)
        comparison = review_audio / f"{candidate_id}_A_B.wav"
        aligned = review_audio / f"{candidate_id}_aligned.wav"
        _write_pcm(comparison, _back_to_back(left, right))
        _write_pcm(aligned, _aligned_stereo(left, right, round(row.lag_sec * SAMPLE_RATE)))
        review_rows.append({
            "candidate_id": candidate_id,
            "comparison": str(comparison.relative_to(output)),
            "aligned": str(aligned.relative_to(output)),
        })
    listening = pd.DataFrame(review_rows, columns=["candidate_id", "comparison", "aligned"])
    review_path = output / "final_content_review_template.csv"
    pd.concat([listening, candidates], axis=1).assign(decision="", notes="").to_csv(review_path, index=False)
    report = {
        "n_final_speakers": len(final),
        "n_enrollment_list_crops": len(enroll_ids),
        "n_test_crops": len(test_ids),
        "n_correlation_pairs": n_pairs,
        "n_flagged_correlation": n_correlation_flags,
        "n_exact_hash_groups": len(exact_rows),
        "manifests_modified": False,
        "classifiers_fit": False,
        "review_required_before_manifest_changes": bool(flagged),
        "manifest_sha256": _manifest_hashes(manifest_dir),
        "candidates_sha256": sha256_file(candidate_path),
    }
    (output / "final_content_screen.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(
        f"final content screen: {n_pairs} pairs, {n_correlation_flags} correlation flags, {len(exact_rows)} exact groups",
        flush=True,
    )


CONTENT_MANIFESTS = ("speakers.csv", "utterances.csv", "crop_assignments.csv", "enrollment_subsets.csv")
PAIR_COLUMNS = ["left_utterance_id", "right_utterance_id"]
REVIEW_CHOICES = {"same recorded event", "different recorded event"}


def _manifest_hashes(manifest_dir: Path) -> dict:
    return {name: sha256_file(manifest_dir / name) for name in CONTENT_MANIFESTS}


def require_final_content_clearance(manifest_dir: Path) -> None:
    path = manifest_dir / "final_content_clearance.json"
    if not path.is_file():
        raise RuntimeError("Final audio content review is open. Run screen-final-content and close-final-content first.")
    receipt = json.loads(path.read_text(encoding="utf-8"))
    if receipt.get("manifest_sha256") != _manifest_hashes(manifest_dir):
        raise RuntimeError("Final manifests changed after content review. Rescreen and close the current version.")


def close_final_content(config_path: str, decisions_path: str, next_manifest_dir: str | None) -> None:
    """Apply complete listening decisions or clear the screened version for scoring."""
    config = load_config(config_path)
    protocol = protocol_config(config)
    manifest_dir = resolve_path(paths_of(config)["manifest_dir"])
    screen_dir = resolve_path(config["output_dir"])
    report = json.loads((screen_dir / "final_content_screen.json").read_text(encoding="utf-8"))
    candidate_path = screen_dir / "final_content_candidates.csv"
    if report.get("manifest_sha256") != _manifest_hashes(manifest_dir) or report.get("candidates_sha256") != sha256_file(candidate_path):
        raise RuntimeError("The screen does not match the current manifests and candidates. Rescreen the current version.")
    candidates = pd.read_csv(candidate_path, keep_default_na=False)
    decision_file = resolve_path(decisions_path)
    decisions = pd.read_csv(decision_file, keep_default_na=False)
    if candidates.duplicated(PAIR_COLUMNS).any() or decisions.duplicated(PAIR_COLUMNS).any():
        raise ValueError("Each pair must appear exactly once in the screen and listening decisions.")
    actual = set(decisions[PAIR_COLUMNS].itertuples(index=False, name=None))
    expected = set(candidates[PAIR_COLUMNS].itertuples(index=False, name=None))
    if actual != expected:
        raise ValueError("Listening decisions must cover exactly the pairs from this screen.")
    decisions["decision"] = decisions["decision"].str.strip()
    if not decisions["decision"].isin(REVIEW_CHOICES).all():
        raise ValueError("Every pair needs a listening decision: same recorded event or different recorded event.")
    paired = candidates.merge(decisions[PAIR_COLUMNS + ["decision"]], on=PAIR_COLUMNS, validate="one_to_one")
    if (paired["exact_hash"].eq(True) & paired["decision"].ne("same recorded event")).any():
        raise ValueError("Identical model inputs require an overlap correction.")
    confirmed = paired[paired["decision"] == "same recorded event"]
    receipt = {
        "manifest_sha256": report["manifest_sha256"],
        "candidates_sha256": report["candidates_sha256"],
        "decisions_sha256": sha256_file(decision_file),
        "n_pairs_reviewed": len(paired),
        "n_confirmed": len(confirmed),
    }
    if confirmed.empty:
        (manifest_dir / "final_content_clearance.json").write_text(json.dumps(receipt, indent=2), encoding="utf-8")
        print(f"Final content review closed for {manifest_dir}", flush=True)
        return

    if not next_manifest_dir:
        raise ValueError("Provide --next-manifest-dir for a new version when any pair is confirmed.")
    destination = resolve_path(next_manifest_dir)
    assignments = read_table(manifest_dir / "crop_assignments.csv")
    subsets = read_table(manifest_dir / "enrollment_subsets.csv")
    speakers = read_table(manifest_dir / "speakers.csv")
    pairs = [(str(index), row.left_utterance_id, row.right_utterance_id) for index, row in enumerate(confirmed.itertuples())]
    withheld, exclusive = boundary_actions(pairs, assignments)
    updated, rebuilt, blocked, edits = corrected_tables(
        assignments, subsets, withheld, exclusive, int(protocol["enrollment_pool_size"]), partition="final"
    )
    if blocked:
        raise RuntimeError("Confirmed overlaps leave too few independent enrollment crops for: " + ", ".join(blocked))
    errors = verify_protocol(speakers, updated, rebuilt, protocol)
    if errors:
        raise RuntimeError("Corrected final manifests failed integrity:\n" + "\n".join(errors[:20]))
    destination.mkdir(parents=True, exist_ok=False)
    for name in ("speakers.csv", "utterances.csv"):
        copy2(manifest_dir / name, destination / name)
    updated.to_csv(destination / "crop_assignments.csv", index=False)
    rebuilt.to_csv(destination / "enrollment_subsets.csv", index=False)
    pd.DataFrame(edits).to_csv(destination / "enrollment_changes.csv", index=False)
    receipt["withheld_utterance_ids"] = sorted(withheld)
    (destination / "final_content_correction.json").write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    print(f"Withheld {len(withheld)} crops and edited {len(edits)} enrollment slots. Rescreen {destination}.", flush=True)
