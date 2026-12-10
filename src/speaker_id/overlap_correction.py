"""Versioned manifest correction from the overlap review.

Confirmed same-event pairs that cross an enrollment/test boundary are removed
from enrollment and tuning. The test crop stays, so every classifier scores
the same test set. A same-event pair whose members are both enrollment crops
may remain in the pool, but a single enrollment list holds at most one of them.
Audio files and the original manifests are not modified.
"""

from __future__ import annotations

import csv
import json
import shutil
from pathlib import Path

import pandas as pd

from speaker_id.integrity import verify_protocol
from speaker_id.selection import selection_utterances

WITHHELD_ROLE = "overlap_withheld"
POOL_SIZE = 20
BUDGETS = (2, 5, 10, 20)
DECISION = "same recorded event"


class CorrectionBlocked(RuntimeError):
    """A speaker cannot fill an enrollment budget. The cohort is unchanged."""


def read_decisions(path: Path) -> pd.DataFrame:
    """Read the review table. A trailing comma in a comment is ignored."""
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.reader(handle))
    header, body = rows[0], rows[1:]
    width = len(header)
    frame = pd.DataFrame([{header[i]: (record[i] if i < len(record) else "") for i in range(width)} for record in body])
    return frame


def confirmed_pairs(decisions: pd.DataFrame) -> list[tuple[str, str, str]]:
    pairs = []
    for row in decisions.itertuples(index=False):
        if str(row.decision).strip() != DECISION:
            continue
        pairs.append((str(row.candidate_id), str(row.left_utterance_id), str(row.right_utterance_id)))
    return pairs


def _roles(assignments: pd.DataFrame) -> dict[str, str]:
    frame = assignments.copy()
    frame["utterance_id"] = frame["utterance_id"].astype(str)
    return dict(zip(frame["utterance_id"], frame["role"].astype(str)))


def boundary_actions(pairs: list[tuple[str, str, str]], assignments: pd.DataFrame) -> tuple[set[str], list[tuple[str, str]]]:
    """Enrollment ids to withhold, and enrollment pairs that cannot share a list."""
    roles = _roles(assignments)
    withheld: set[str] = set()
    same_list: list[tuple[str, str]] = []
    for candidate_id, left_id, right_id in pairs:
        left_role = roles.get(left_id, "")
        right_role = roles.get(right_id, "")
        if {left_role, right_role} == {"enrollment_pool", "test"}:
            withheld.add(left_id if left_role == "enrollment_pool" else right_id)
        elif left_role == "enrollment_pool" and right_role == "enrollment_pool":
            same_list.append((left_id, right_id))
        else:
            raise CorrectionBlocked(
                f"{candidate_id} has roles {left_role} and {right_role}; "
                "the correction only covers enrollment/test and enrollment/enrollment pairs"
            )
    return withheld, same_list


def _exclusive_lookup(pairs: list[tuple[str, str]]) -> dict[str, str]:
    lookup = {}
    for left_id, right_id in pairs:
        lookup[left_id] = right_id
        lookup[right_id] = left_id
    return lookup


def fill_enrollment_list(
    current: list[str],
    videos: dict[str, str],
    withheld: set[str],
    exclusive: dict[str, str],
    pool: list[str],
    pool_size: int,
) -> list[str] | None:
    """Keep surviving crops at their ranks and fill holes from the pool."""
    slots: list[str | None] = [utterance_id if utterance_id not in withheld else None for utterance_id in current]
    occupied: set[str] = set()
    for index, utterance_id in enumerate(slots):
        if utterance_id is None:
            continue
        other = exclusive.get(utterance_id)
        if other is not None and other in occupied:
            slots[index] = None
            continue
        occupied.add(utterance_id)
    candidates = [utterance_id for utterance_id in pool if utterance_id not in withheld and utterance_id not in occupied]
    for index, utterance_id in enumerate(slots):
        if utterance_id is not None:
            continue
        chosen = None
        for candidate in candidates:
            other = exclusive.get(candidate)
            if other is not None and other in occupied:
                continue
            if index < 2:
                partner = slots[1 - index]
                if partner is not None and videos.get(partner) == videos.get(candidate):
                    continue
            chosen = candidate
            break
        if chosen is None:
            return None
        slots[index] = chosen
        occupied.add(chosen)
        candidates.remove(chosen)
    if len(slots) != pool_size or any(item is None for item in slots) or len(set(slots)) != pool_size:
        return None
    return [str(item) for item in slots]


def _pool_for(assignments: pd.DataFrame, speaker_id: str, partition: str = "dev") -> list[str]:
    rows = assignments[
        (assignments["speaker_id"].astype(str) == speaker_id)
        & (assignments["partition"].astype(str) == partition)
        & (assignments["role"].astype(str) == "enrollment_pool")
    ]
    return sorted(rows["utterance_id"].astype(str).unique())


def _videos(assignments: pd.DataFrame) -> dict[str, str]:
    frame = assignments.copy()
    frame["utterance_id"] = frame["utterance_id"].astype(str)
    return dict(zip(frame["utterance_id"], frame["video_id"].astype(str)))


def corrected_tables(
    assignments: pd.DataFrame,
    subsets: pd.DataFrame,
    withheld: set[str],
    same_list: list[tuple[str, str]],
    pool_size: int = POOL_SIZE,
    partition: str = "dev",
) -> tuple[pd.DataFrame, pd.DataFrame, list[str], list[dict]]:
    """Return corrected tables, speakers that cannot fill a list, and slot edits."""
    updated = assignments.copy()
    updated["utterance_id"] = updated["utterance_id"].astype(str)
    updated["speaker_id"] = updated["speaker_id"].astype(str)
    updated["role"] = [
        WITHHELD_ROLE if utterance_id in withheld and str(role) == "enrollment_pool" else str(role)
        for utterance_id, role in zip(updated["utterance_id"], updated["role"].astype(str))
    ]
    videos = _videos(updated)
    exclusive = _exclusive_lookup(same_list)
    touched = {utterance_id.split("/")[0] for utterance_id in withheld}
    touched.update(utterance_id.split("/")[0] for pair in same_list for utterance_id in pair)
    blocked: list[str] = []
    edits: list[dict] = []
    rebuilt: dict[tuple[str, str, int], list[str]] = {}
    partition_subsets = subsets[subsets["partition"].astype(str) == partition]
    for speaker_id in sorted(touched):
        pool = _pool_for(updated, speaker_id, partition)
        speaker_rows = partition_subsets[partition_subsets["speaker_id"].astype(str) == speaker_id]
        for seed, group in speaker_rows.groupby(speaker_rows["enrollment_seed"].astype(int)):
            ordered = group.sort_values("rank")
            current = ordered["utterance_id"].astype(str).tolist()
            filled = fill_enrollment_list(current, videos, withheld, exclusive, pool, pool_size)
            if filled is None:
                blocked.append(f"{speaker_id} seed {int(seed)}")
                continue
            rebuilt[(partition, speaker_id, int(seed))] = filled
            for rank, (old_id, new_id) in enumerate(zip(current, filled)):
                if old_id != new_id:
                    edits.append(
                        {
                            "speaker_id": speaker_id,
                            "enrollment_seed": int(seed),
                            "rank": rank,
                            "removed_utterance_id": old_id,
                            "added_utterance_id": new_id,
                        }
                    )
    if blocked:
        return updated, subsets, blocked, edits
    emitted: set[tuple[str, str, int]] = set()
    rows = []
    for record in subsets.itertuples(index=False):
        key = (str(record.partition), str(record.speaker_id), int(record.enrollment_seed))
        filled = rebuilt.get(key)
        if filled is None:
            rows.append(
                {
                    "partition": str(record.partition),
                    "enrollment_seed": int(record.enrollment_seed),
                    "speaker_id": str(record.speaker_id),
                    "rank": int(record.rank),
                    "utterance_id": str(record.utterance_id),
                    "video_id": str(record.video_id),
                }
            )
            continue
        if key in emitted:
            continue
        emitted.add(key)
        for rank, utterance_id in enumerate(filled):
            rows.append(
                {
                    "partition": key[0],
                    "enrollment_seed": key[2],
                    "speaker_id": key[1],
                    "rank": rank,
                    "utterance_id": utterance_id,
                    "video_id": videos[utterance_id],
                }
            )
    return updated, pd.DataFrame(rows), [], edits


def _test_ids(assignments: pd.DataFrame) -> set[str]:
    rows = assignments[(assignments["partition"].astype(str) == "dev") & (assignments["role"].astype(str) == "test")]
    return set(rows["utterance_id"].astype(str))


def _prefix_ids(subsets: pd.DataFrame, speaker_id: str, seed: int, budget: int) -> list[str]:
    rows = subsets[
        (subsets["partition"].astype(str) == "dev")
        & (subsets["speaker_id"].astype(str) == speaker_id)
        & (subsets["enrollment_seed"].astype(int) == seed)
        & (subsets["rank"].astype(int) < budget)
    ].sort_values("rank")
    return rows["utterance_id"].astype(str).tolist()


def assert_lists_distinct(subsets: pd.DataFrame, exclusive: dict[str, str], speakers: list[str], seeds: list[int]) -> None:
    for speaker_id in speakers:
        for seed in seeds:
            for budget in BUDGETS:
                chosen = _prefix_ids(subsets, speaker_id, seed, budget)
                if len(chosen) != budget or len(set(chosen)) != budget:
                    raise CorrectionBlocked(f"{speaker_id} seed {seed} budget {budget} does not have {budget} distinct crops")
                occupied = set(chosen)
                for utterance_id in chosen:
                    other = exclusive.get(utterance_id)
                    if other is not None and other in occupied:
                        raise CorrectionBlocked(
                            f"{speaker_id} seed {seed} budget {budget} contains both {utterance_id} and {other}"
                        )


def tuning_changes(
    utterances: pd.DataFrame,
    before_assignments: pd.DataFrame,
    before_subsets: pd.DataFrame,
    after_assignments: pd.DataFrame,
    after_subsets: pd.DataFrame,
    speakers: list[str],
    protocol: dict,
) -> list[dict]:
    changes = []
    for budget in BUDGETS:
        old_fit, old_val = selection_utterances(utterances, before_assignments, before_subsets, speakers, budget, "dev", protocol)
        new_fit, new_val = selection_utterances(utterances, after_assignments, after_subsets, speakers, budget, "dev", protocol)
        for side, old_ids, new_ids in (("fit", old_fit, new_fit), ("validation", old_val, new_val)):
            removed = sorted(set(old_ids) - set(new_ids))
            added = sorted(set(new_ids) - set(old_ids))
            for utterance_id in removed:
                changes.append({"budget": budget, "side": side, "action": "removed", "utterance_id": utterance_id})
            for utterance_id in added:
                changes.append({"budget": budget, "side": side, "action": "added", "utterance_id": utterance_id})
    return changes


def prepare_correction(
    speakers: pd.DataFrame,
    assignments: pd.DataFrame,
    subsets: pd.DataFrame,
    utterances: pd.DataFrame,
    decisions: pd.DataFrame,
    protocol: dict,
) -> dict:
    """Plan the correction in memory. A budget failure raises before any file is written."""
    pairs = confirmed_pairs(decisions)
    withheld, same_list = boundary_actions(pairs, assignments)
    updated, rebuilt, blocked, edits = corrected_tables(assignments, subsets, withheld, same_list)
    if blocked:
        raise CorrectionBlocked(
            "These enrollment lists cannot be filled without shrinking the cohort: " + ", ".join(blocked)
        )
    dev_speakers = sorted(speakers.loc[speakers["partition"].astype(str) == "dev", "speaker_id"].astype(str))
    seeds = [int(seed) for seed in protocol["enrollment_seeds"]]
    assert_lists_distinct(rebuilt, _exclusive_lookup(same_list), dev_speakers, seeds)
    if _test_ids(assignments) != _test_ids(updated):
        raise CorrectionBlocked("The corrected test set differs across the assignment tables")
    errors = verify_protocol(speakers, updated, rebuilt, protocol)
    if errors:
        raise CorrectionBlocked("Corrected manifests fail the protocol check:\n" + "\n".join(errors[:20]))
    changes = tuning_changes(utterances, assignments, subsets, updated, rebuilt, dev_speakers, protocol)
    return {
        "assignments": updated,
        "subsets": rebuilt,
        "withheld": sorted(withheld),
        "same_list": same_list,
        "enrollment_edits": edits,
        "tuning_changes": changes,
        "test_ids": sorted(_test_ids(updated)),
        "blocked": blocked,
    }


def write_versioned_manifests(source: Path, destination: Path, decisions_path: Path, protocol: dict) -> dict:
    """Copy the manifests, then replace only the corrected assignment tables."""
    from speaker_id.tables import read_table

    speakers = read_table(source / "speakers.csv")
    assignments = read_table(source / "crop_assignments.csv")
    subsets = read_table(source / "enrollment_subsets.csv")
    utterances = read_table(source / "utterances.csv")
    decisions = read_decisions(decisions_path)
    prepared = prepare_correction(speakers, assignments, subsets, utterances, decisions, protocol)
    destination.mkdir(parents=True, exist_ok=True)
    for name in ("speakers.csv", "utterances.csv"):
        shutil.copy2(source / name, destination / name)
    if (source / "noise_recordings.csv").exists():
        shutil.copy2(source / "noise_recordings.csv", destination / "noise_recordings.csv")
    prepared["assignments"].to_csv(destination / "crop_assignments.csv", index=False)
    prepared["subsets"].to_csv(destination / "enrollment_subsets.csv", index=False)
    report = {
        "source": str(source),
        "destination": str(destination),
        "decisions": str(decisions_path),
        "rule": (
            "A confirmed same-event enrollment crop paired with a test crop is withheld from "
            "enrollment and tuning. The test crop stays. Two confirmed same-event enrollment "
            "crops cannot occupy the same enrollment list."
        ),
        "n_withheld_enrollment_crops": len(prepared["withheld"]),
        "withheld_utterance_ids": prepared["withheld"],
        "n_enrollment_slots_changed": len(prepared["enrollment_edits"]),
        "n_tuning_rows_changed": len(prepared["tuning_changes"]),
        "n_test_rows_changed": 0,
        "n_test_crops": len(prepared["test_ids"]),
        "blocked_speakers": prepared["blocked"],
        "cohort_changed": False,
    }
    (destination / "correction_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    pd.DataFrame(prepared["enrollment_edits"]).to_csv(destination / "enrollment_changes.csv", index=False)
    pd.DataFrame(prepared["tuning_changes"]).to_csv(destination / "tuning_changes.csv", index=False)
    pd.DataFrame(columns=["utterance_id", "action"]).to_csv(destination / "test_changes.csv", index=False)
    return report
