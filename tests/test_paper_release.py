from pathlib import Path

import pandas as pd
import pytest

from speaker_id.paper import _paired_difference_from_counts, release_intervals, speaker_count_table


def _predictions() -> pd.DataFrame:
    rows = []
    for speaker, correct in (("s1", True), ("s2", False)):
        for classifier in ("centroid", "logistic_regression", "linear_svm", "rbf_svm"):
            rows.append(
                {
                    "encoder": "ecapa2",
                    "budget": 2,
                    "tuning_rule": "primary_familiar_demand",
                    "noise_pool": "original",
                    "snr_db": "none",
                    "classifier": classifier,
                    "enrollment_seed": 0,
                    "noise_seed": -1,
                    "speaker_id": speaker,
                    "utterance_id": f"{speaker}/v/00001",
                    "y_true": speaker,
                    "y_pred": speaker if correct else "other",
                }
            )
    return pd.DataFrame(rows)


def test_speaker_counts_record_correct_and_total_crops():
    counts = speaker_count_table(_predictions())
    assert len(counts) == 8
    assert set(counts["n_crops"]) == {1}
    assert int(counts.loc[counts["speaker_id"] == "s1", "n_correct"].sum()) == 4
    assert int(counts.loc[counts["speaker_id"] == "s2", "n_correct"].sum()) == 0


def test_release_intervals_match_the_paired_bootstrap():
    counts = speaker_count_table(_predictions())
    table = release_intervals(counts, n_resamples=40, seed=0, draw_size=2)
    point, low, high = _paired_difference_from_counts(
        counts, "rbf_svm", "centroid", n_resamples=40, seed=0, draw_size=2
    )
    row = table[table["classifier"] == "rbf_svm"].iloc[0]
    assert row["accuracy_difference_pp"] == pytest.approx(point)
    assert row["centroid_difference_low_pp"] == pytest.approx(low)
    assert row["centroid_difference_high_pp"] == pytest.approx(high)


def test_renderer_requires_counts_in_the_requested_directory(tmp_path: Path):
    from scripts.render_paper import load_tables

    with pytest.raises(FileNotFoundError, match="speaker_counts.csv.gz"):
        load_tables(tmp_path)


def test_renderer_refuses_to_overwrite_its_input(tmp_path: Path):
    from scripts.render_paper import render

    with pytest.raises(ValueError, match="different"):
        render(tmp_path, tmp_path, tmp_path / "missing.csv")
