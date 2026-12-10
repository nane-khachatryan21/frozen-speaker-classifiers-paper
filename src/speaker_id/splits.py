"""Speaker partitions, recording-level roles, and nested enrollment lists.

Development identities and final-evaluation identities are disjoint. Within
either group the same identities appear in enrollment and test, while their
YouTube recordings do not. Enrollment budgets are prefixes of one ordered
list, so speaker identities stay fixed as the budget grows.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

import numpy as np
import pandas as pd

from speaker_id.rngutil import make_rng


@dataclass(frozen=True)
class SplitMinimums:
    min_enroll_videos: int
    min_enroll_utts: int
    min_test_videos: int
    min_test_utts: int


def minimums_from_config(config: dict) -> SplitMinimums:
    return SplitMinimums(
        min_enroll_videos=int(config["min_enroll_videos"]),
        min_enroll_utts=int(config["min_enroll_utts"]),
        min_test_videos=int(config["min_test_videos"]),
        min_test_utts=int(config["min_test_utts"]),
    )


def _meets(videos: list[dict], min_videos: int, min_utts: int) -> bool:
    return len(videos) >= min_videos and sum(video["n_utts"] for video in videos) >= min_utts


def _try_order(order: list[dict], rules: SplitMinimums) -> tuple[list[dict], list[dict]] | None:
    enroll = list(order)
    test: list[dict] = []
    for video in order:
        if _meets(test, rules.min_test_videos, rules.min_test_utts):
            break
        remaining = [item for item in enroll if item["video_id"] != video["video_id"]]
        if _meets(remaining, rules.min_enroll_videos, rules.min_enroll_utts):
            test.append(video)
            enroll = remaining
    if _meets(test, rules.min_test_videos, rules.min_test_utts) and _meets(
        enroll, rules.min_enroll_videos, rules.min_enroll_utts
    ):
        return enroll, test
    return None


def _shuffled(items: list, rng: np.random.Generator) -> list:
    if len(items) <= 1:
        return list(items)
    order = rng.permutation(len(items))
    return [items[int(index)] for index in order]


def assign_videos(
    videos: list[dict],
    rng: np.random.Generator,
    rules: SplitMinimums,
) -> tuple[list[dict], list[dict], str] | None:
    """Move shuffled videos into test until the test minimum is met.

    If that order cannot keep the enrollment minimum, try the smallest videos
    as test recordings and then the largest. The fallback is recorded in the
    speaker table so an unlucky shuffle does not drop a speaker who has the
    required recordings.
    """
    if not videos:
        return None
    found = _try_order(_shuffled(videos, rng), rules)
    if found is not None:
        return found[0], found[1], "shuffle_greedy"
    smallest = sorted(videos, key=lambda video: (video["n_utts"], video["video_id"]))
    found = _try_order(smallest, rules)
    if found is not None:
        return found[0], found[1], "smallest_test_fallback"
    found = _try_order(list(reversed(smallest)), rules)
    if found is not None:
        return found[0], found[1], "largest_test_fallback"
    return None


def round_robin_enrollment(utterances_by_video: dict[str, list[str]], rng: np.random.Generator, pool_size: int) -> list[str]:
    """One crop from each shuffled video before taking a second crop."""
    videos = _shuffled(list(utterances_by_video), rng)
    queues: dict[str, list[str]] = {}
    for video_id in videos:
        queues[video_id] = _shuffled(list(utterances_by_video[video_id]), rng)
    ordered: list[str] = []
    while len(ordered) < pool_size:
        progressed = False
        for video_id in videos:
            if queues[video_id]:
                ordered.append(queues[video_id].pop(0))
                progressed = True
                if len(ordered) >= pool_size:
                    break
        if not progressed:
            break
    return ordered


def allocate_slots(counts: dict[str, int], slots: int) -> dict[str, int]:
    keys = sorted(counts)
    total = sum(counts[key] for key in keys)
    allocation = {key: 0 for key in keys}
    if total == 0 or slots <= 0:
        return allocation
    if slots >= total:
        return {key: counts[key] for key in keys}
    raw = {key: slots * counts[key] / total for key in keys}
    allocation = {key: min(counts[key], int(np.floor(raw[key]))) for key in keys}
    remainder = slots - sum(allocation.values())
    order = sorted(keys, key=lambda key: (-(raw[key] - np.floor(raw[key])), key))
    for key in order:
        if remainder <= 0:
            break
        if allocation[key] < counts[key]:
            allocation[key] += 1
            remainder -= 1
    for key in keys:
        if remainder <= 0:
            break
        if allocation[key] < counts[key]:
            allocation[key] += 1
            remainder -= 1
    return allocation


def _interleave(groups: dict[str, list[str]]) -> list[str]:
    keys = sorted(groups)
    queues = {key: list(groups[key]) for key in keys}
    ordered: list[str] = []
    while any(queues[key] for key in keys):
        for key in keys:
            if queues[key]:
                ordered.append(queues[key].pop(0))
    return ordered


def partition_speakers(
    speaker_ids: list[str],
    genders: dict[str, str] | None,
    seed: int,
    n_dev: int,
    n_final: int,
) -> tuple[list[str], list[str], list[str], str]:
    """Return development, final, and unused speakers in stored order."""
    speakers = sorted(set(speaker_ids))
    complete_gender = bool(genders) and all(genders.get(speaker_id, "") for speaker_id in speakers)
    if not complete_gender:
        order = _shuffled(speakers, make_rng(seed, "speakers"))
        reason = "unstratified" if not genders else "unstratified_incomplete_gender"
        dev = order[: min(n_dev, len(order))]
        final = order[len(dev) : len(dev) + n_final]
        unused = order[len(dev) + len(final) :]
        return dev, final, unused, reason

    grouped: dict[str, list[str]] = defaultdict(list)
    for speaker_id in speakers:
        grouped[str(genders[speaker_id])].append(speaker_id)
    for gender, ids in grouped.items():
        grouped[gender] = _shuffled(ids, make_rng(seed, "speakers", gender))
    counts = {gender: len(ids) for gender, ids in grouped.items()}
    dev_counts = allocate_slots(counts, min(n_dev, len(speakers)))
    remaining = {gender: counts[gender] - dev_counts[gender] for gender in counts}
    final_counts = allocate_slots(remaining, min(n_final, sum(remaining.values())))
    dev_groups = {gender: ids[: dev_counts[gender]] for gender, ids in grouped.items()}
    final_groups = {
        gender: ids[dev_counts[gender] : dev_counts[gender] + final_counts[gender]]
        for gender, ids in grouped.items()
    }
    unused_groups = {
        gender: ids[dev_counts[gender] + final_counts[gender] :] for gender, ids in grouped.items()
    }
    return _interleave(dev_groups), _interleave(final_groups), _interleave(unused_groups), "stratified_gender"


def _video_records(frame: pd.DataFrame) -> list[dict]:
    records = []
    for video_id, video_rows in frame.groupby("video_id", sort=True):
        records.append({"video_id": str(video_id), "n_utts": int(len(video_rows))})
    return records


def _eligible_plan(
    frame: pd.DataFrame,
    speaker_id: str,
    split_seed: int,
    rules: SplitMinimums,
) -> tuple[list[dict], list[dict], str] | None:
    videos = _video_records(frame)
    rng = make_rng(split_seed, speaker_id, "videos")
    return assign_videos(videos, rng, rules)


def build_protocol(
    utterances: pd.DataFrame,
    config: dict,
    genders: dict[str, str] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Assign partitions from crops that are not protocol-excluded.

    Missing audio does not remove a crop from this assignment. It is recorded
    on the speaker row so a later run can see which assigned recordings are
    actually playable. Exact-duplicate exclusions are already columns on the
    utterance table and do change the assignment.
    """
    required = {"utterance_id", "speaker_id", "video_id", "crop_id", "protocol_exclude_reason", "audio_status"}
    missing = required.difference(utterances.columns)
    if missing:
        raise ValueError(f"Utterance table is missing columns: {sorted(missing)}")

    rules = minimums_from_config(config)
    split_seed = int(config["split_seed"])
    pool_size = int(config["enrollment_pool_size"])
    enrollment_seeds = [int(seed) for seed in config["enrollment_seeds"]]
    genders = genders or {}

    speaker_rows: list[dict] = []
    assignment_rows: list[dict] = []
    subset_rows: list[dict] = []
    plans: dict[str, tuple[set[str], set[str], str]] = {}

    for speaker_id, speaker_frame in utterances.groupby("speaker_id", sort=True):
        speaker_id = str(speaker_id)
        kept = speaker_frame[speaker_frame["protocol_exclude_reason"] == ""].copy()
        ready = kept[kept["audio_status"] == "present"]
        raw_videos = speaker_frame["video_id"].nunique()
        plan = _eligible_plan(kept, speaker_id, split_seed, rules) if not kept.empty else None
        audio_plan = _eligible_plan(ready, speaker_id, split_seed, rules) if not ready.empty else None
        row = {
            "speaker_id": speaker_id,
            "gender": genders.get(speaker_id, ""),
            "n_videos_raw": int(raw_videos),
            "n_crops_raw": int(len(speaker_frame)),
            "n_videos_after_exclusion": int(kept["video_id"].nunique()) if not kept.empty else 0,
            "n_crops_after_exclusion": int(len(kept)),
            "n_ready_crops": int(len(ready)),
            "protocol_eligible": plan is not None,
            "audio_eligible": audio_plan is not None,
            "partition": "ineligible",
            "partition_order": -1,
            "n_enroll_videos": 0,
            "n_enroll_crops": 0,
            "n_test_videos": 0,
            "n_test_crops": 0,
            "split_method": "",
            "ineligible_reason": "" if plan is not None else "could_not_meet_enrollment_and_test_minimums",
        }
        if plan is not None:
            enroll, test, method = plan
            plans[speaker_id] = ({video["video_id"] for video in enroll}, {video["video_id"] for video in test}, method)
            row["split_method"] = method
            row["n_enroll_videos"] = len(enroll)
            row["n_enroll_crops"] = sum(video["n_utts"] for video in enroll)
            row["n_test_videos"] = len(test)
            row["n_test_crops"] = sum(video["n_utts"] for video in test)
        speaker_rows.append(row)

    speakers = pd.DataFrame(speaker_rows)
    eligible_ids = speakers.loc[speakers["protocol_eligible"], "speaker_id"].tolist()
    dev, final, unused, stratification = partition_speakers(
        eligible_ids,
        genders,
        int(config["speaker_partition_seed"]),
        int(config["n_dev_speakers"]),
        int(config["n_final_speakers"]),
    )
    partition_of = {}
    order_of = {}
    for partition, ordered in (("dev", dev), ("final", final), ("unused", unused)):
        for index, speaker_id in enumerate(ordered):
            partition_of[speaker_id] = partition
            order_of[speaker_id] = index
    speakers["partition"] = speakers["speaker_id"].map(lambda speaker_id: partition_of.get(speaker_id, "ineligible"))
    speakers["partition_order"] = speakers["speaker_id"].map(lambda speaker_id: order_of.get(speaker_id, -1)).astype(int)
    speakers["stratification"] = stratification

    id_to_video = dict(zip(utterances["utterance_id"], utterances["video_id"]))
    for speaker_id, speaker_frame in utterances.groupby("speaker_id", sort=True):
        speaker_id = str(speaker_id)
        partition = partition_of.get(speaker_id, "ineligible")
        enroll_ids, test_ids, _method = plans.get(speaker_id, (set(), set(), ""))
        by_video: dict[str, list[str]] = defaultdict(list)
        for record in speaker_frame.itertuples(index=False):
            reason = record.protocol_exclude_reason
            video_id = str(record.video_id)
            if reason or partition == "ineligible":
                role = "excluded"
            elif partition not in {"dev", "final"}:
                role = "not_assigned"
            elif video_id in test_ids:
                role = "test"
            elif video_id in enroll_ids:
                role = "enrollment_pool"
            else:
                role = "excluded"
            assignment_rows.append(
                {
                    "utterance_id": record.utterance_id,
                    "speaker_id": speaker_id,
                    "video_id": video_id,
                    "partition": partition,
                    "role": role,
                }
            )
            if role == "enrollment_pool":
                by_video[video_id].append(str(record.utterance_id))
        if partition not in {"dev", "final"}:
            continue
        for enrollment_seed in enrollment_seeds:
            rng = make_rng(enrollment_seed, speaker_id, "enrollment")
            ordered = round_robin_enrollment(by_video, rng, pool_size)
            for rank, utterance_id in enumerate(ordered):
                subset_rows.append(
                    {
                        "partition": partition,
                        "enrollment_seed": enrollment_seed,
                        "speaker_id": speaker_id,
                        "rank": rank,
                        "utterance_id": utterance_id,
                        "video_id": str(id_to_video[utterance_id]),
                    }
                )

    assignments = pd.DataFrame(assignment_rows)
    subsets = pd.DataFrame(subset_rows)
    if subsets.empty:
        subsets = pd.DataFrame(
            columns=["partition", "enrollment_seed", "speaker_id", "rank", "utterance_id", "video_id"]
        )
    return speakers, assignments, subsets
