"""Development hyperparameter split.

Settings are chosen once for each encoder and enrollment budget on the
development speakers. The last enrollment video in the split-seed order is
the validation recording. The other enrollment videos supply the fit. Official
test videos are not used. The chosen settings are frozen for every enrollment
seed. Noise does not enter this split.
"""

from __future__ import annotations

import pandas as pd

from speaker_id.classifiers import SelectionError
from speaker_id.splits import _eligible_plan, minimums_from_config


def enrollment_video_order(speaker_rows: pd.DataFrame, speaker_id: str, protocol: dict) -> list[str]:
    """Enrollment videos in the order left by the recording split."""
    kept = speaker_rows[speaker_rows["protocol_exclude_reason"].fillna("").astype(str) == ""].copy()
    plan = _eligible_plan(kept, speaker_id, int(protocol["split_seed"]), minimums_from_config(protocol))
    if plan is None:
        raise SelectionError(f"{speaker_id} has no enrollment/test plan to select from")
    enroll, _test, _method = plan
    if len(enroll) < 2:
        raise SelectionError(f"{speaker_id} needs two enrollment videos to hold one out")
    return [str(video["video_id"]) for video in enroll]


def selection_utterances(
    utterances: pd.DataFrame,
    assignments: pd.DataFrame,
    subsets: pd.DataFrame,
    speaker_ids: list[str],
    budget: int,
    partition: str,
    protocol: dict,
) -> tuple[list[str], list[str]]:
    """Fit and validation utterance ids for one budget.

    Fit crops are the seed-0 budget prefix that do not come from the validation
    video. If that prefix misses a speaker, one crop from another enrollment
    video is used so the identity is still in the fit. Validation crops are
    every enrollment-pool crop of the held-out video.
    """
    fit_ids: list[str] = []
    val_ids: list[str] = []
    for speaker_id in speaker_ids:
        speaker_rows = utterances[utterances["speaker_id"].astype(str) == speaker_id]
        order = enrollment_video_order(speaker_rows, speaker_id, protocol)
        validation_video = order[-1]
        fit_videos = set(order[:-1])
        pool = assignments[
            (assignments["speaker_id"].astype(str) == speaker_id)
            & (assignments["partition"] == partition)
            & (assignments["role"] == "enrollment_pool")
        ]
        validation = pool[pool["video_id"].astype(str) == validation_video]["utterance_id"].astype(str).tolist()
        if not validation:
            raise SelectionError(f"{speaker_id} validation video {validation_video} has no enrollment crops")
        prefix = subsets[
            (subsets["speaker_id"].astype(str) == speaker_id)
            & (subsets["partition"] == partition)
            & (subsets["enrollment_seed"].astype(int) == 0)
            & (subsets["rank"].astype(int) < int(budget))
        ].sort_values("rank")
        chosen = [
            str(row.utterance_id)
            for row in prefix.itertuples(index=False)
            if str(row.video_id) in fit_videos
        ]
        if not chosen:
            fallback = pool[pool["video_id"].astype(str).isin(fit_videos)].sort_values("utterance_id")
            if fallback.empty:
                raise SelectionError(f"{speaker_id} has no fit crop outside {validation_video}")
            chosen = [str(fallback.iloc[0]["utterance_id"])]
        fit_ids.extend(chosen)
        val_ids.extend(validation)
    if set(fit_ids) & set(val_ids):
        raise SelectionError("A crop was placed in both the fit and the validation recording")
    return fit_ids, val_ids
