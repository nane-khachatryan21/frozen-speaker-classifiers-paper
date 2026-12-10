"""Regressions for the corrected development protocol."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import soundfile as sf

from speaker_id.audio import crop_from_start
from speaker_id.classifiers import RBF_C_GRID, SelectionError, fit_and_predict, holdout_indices, select_hyperparameters
from speaker_id.embed import EmbeddingCacheV2, _identity_matches, cache_noise_id, preprocess_id, preprocess_spec, realize_paired
from speaker_id.evaluate import require_declared_speakers
from speaker_id.noise import (
    PROTOCOL_CHANNEL,
    add_aligned_noise,
    measure_snr_db,
    noise_manifest_rows,
    paired_segment,
    protocol_noise_rows,
)
from speaker_id.report import _summarize, reconcile_duplicate_cells
from speaker_id.rngutil import make_rng
from tests.test_classifiers import _separated, _split_last_video

ROOT = Path(__file__).resolve().parents[1]


def test_holdout_keeps_every_validation_identity_in_the_fit():
    labels = np.array(["a", "a", "b", "b", "c", "c"])
    groups = np.array(["a0", "a1", "b0", "b1", "c0", "c1"])
    fit, val = holdout_indices(labels, groups)
    assert set(labels[val]) == {"a", "b", "c"}
    assert set(labels[val]) <= set(labels[fit])


def test_one_recording_per_speaker_is_an_error_not_a_default_penalty():
    labels = np.array(["a", "b", "c", "d"])
    groups = np.array(["a0", "b0", "c0", "d0"])
    features = np.eye(4)
    with pytest.raises(SelectionError):
        fit_and_predict(features, labels, groups, features, "linear_svm")


def test_selection_refuses_a_validation_identity_missing_from_the_fit():
    with pytest.raises(SelectionError):
        select_hyperparameters(
            np.ones((4, 2)),
            np.array(["a", "a", "b", "b"]),
            np.ones((2, 2)),
            np.array(["a", "c"]),
            "linear_svm",
        )


def test_rbf_grid_includes_the_previous_upper_boundary_and_one_step_past_it():
    assert RBF_C_GRID == (0.1, 1.0, 10.0, 100.0)


def test_frozen_settings_are_not_searched_again():
    features, labels, groups = _separated()
    x_train, y_train, train_groups, x_test, _y_test = _split_last_video(features, labels, groups)
    result = fit_and_predict(x_train, y_train, train_groups, x_test, "linear_svm", frozen=(0.1, None))
    assert result.selection_rule == "frozen_from_clean_enrollment_holdout"
    assert result.grid_rows == []
    assert result.selected_c == 0.1
    assert result.tuning_skipped is False


def test_crop_is_the_first_two_seconds_and_short_audio_is_an_error():
    waveform = np.ones(32000, dtype=np.float32)
    cropped = crop_from_start(waveform, 16000, 2.0)
    assert cropped.shape == (32000,)
    assert np.all(cropped == 1)
    with pytest.raises(ValueError):
        crop_from_start(np.ones(1600, dtype=np.float32), 16000, 2.0)
    assert preprocess_id() != preprocess_id(preprocess_spec(2.0))


def test_noise_seed_or_noise_file_hash_misses_the_cache(tmp_path):
    assert cache_noise_id(0, 0, "abc") != cache_noise_id(1, 0, "abc")
    assert cache_noise_id(0, 0, "abc") != cache_noise_id(0, 0, "def")
    assert cache_noise_id(0, 0, "abc") != cache_noise_id(0, 10, "abc")

    class Dummy:
        name = "enc"
        revision = "a" * 12
        weight_sha256 = "b" * 64
        spec = {"expected_dim": 2}

    cache = EmbeddingCacheV2(tmp_path, Dummy(), cache_noise_id(0, 0, "abc"), preprocess_spec(2.0))
    assert "v2" in cache.directory.parts
    stored = {
        "utt": {
            "embedding": np.ones(2, dtype=np.float32),
            "sha256": "speech",
            "noise_sha256": "noise-a",
            "noise_start": 3,
            "noise_length": 8,
            "snr_db": "0",
            "noise_seed": "0",
            "preprocess_id": preprocess_id(preprocess_spec(2.0)),
            "noise_file": "ch01.wav",
            "noise_environment": "NRIVER",
            "noise_channel": "ch01",
            "measured_snr_db": 0.0,
        }
    }
    cache.store_speaker("s", stored)
    loaded = cache.get_speaker("s")["utt"]
    expected = {key: stored["utt"][key] for key in ("sha256", "noise_sha256", "noise_start", "noise_length", "snr_db", "noise_seed", "preprocess_id")}
    assert _identity_matches(loaded, expected)
    expected["noise_sha256"] = "noise-b"
    assert not _identity_matches(loaded, expected)
    expected["noise_sha256"] = "noise-a"
    expected["noise_seed"] = "1"
    assert not _identity_matches(loaded, expected)


def test_paired_snrs_share_the_recording_and_the_segment(tmp_path):
    sr = 16000
    noise = np.random.default_rng(0).normal(size=sr).astype(np.float32)
    other = np.random.default_rng(1).normal(size=sr).astype(np.float32)
    sf.write(tmp_path / "a.wav", noise, sr)
    sf.write(tmp_path / "b.wav", other, sr)
    rows = [
        {"environment": "A", "channel": "ch01", "path": str(tmp_path / "a.wav"), "sha256": "a"},
        {"environment": "B", "channel": "ch01", "path": str(tmp_path / "b.wav"), "sha256": "b"},
    ]
    first, segment, start = realize_paired(rows, 0, "utt", 3200, sr)
    second, segment_again, start_again = realize_paired(rows, 0, "utt", 3200, sr)
    assert first["sha256"] == second["sha256"]
    assert start == start_again
    assert np.allclose(segment, segment_again)
    speech = np.random.default_rng(2).normal(size=3200).astype(np.float32) + 0.2
    mix_0 = add_aligned_noise(speech, segment, 0, sr)
    mix_10 = add_aligned_noise(speech, segment, 10, sr)
    assert abs(measure_snr_db(speech, mix_0, sr) - 0.0) < 0.5
    assert abs(measure_snr_db(speech, mix_10, sr) - 10.0) < 0.5
    _changed, _segment, other_start = realize_paired(rows, 1, "utt", 3200, sr)
    assert other_start != start or _changed["sha256"] != first["sha256"]


def test_channels_of_one_environment_stay_together_and_ch01_is_the_protocol_channel(tmp_path):
    sr = 16000
    for environment, channel in (("NRIVER", "ch01"), ("NRIVER", "ch02"), ("TCAR", "ch01")):
        directory = tmp_path / environment
        directory.mkdir(exist_ok=True)
        sf.write(directory / f"{channel}.wav", np.zeros(1600, dtype=np.float32), sr)
    rows = noise_manifest_rows(tmp_path)
    assert {row["partition"] for row in rows} == {"development_exposed"}
    assert {row["environment"] for row in rows if row["channel"] == "ch02"} == {"NRIVER"}
    chosen = protocol_noise_rows(rows)
    assert PROTOCOL_CHANNEL == "ch01"
    assert {row["channel"] for row in chosen} == {"ch01"}
    assert {row["environment"] for row in chosen} == {"NRIVER", "TCAR"}
    ch01 = next(row for row in rows if row["channel"] == "ch01")
    rows.append(dict(ch01, sha256="second"))
    with pytest.raises(ValueError):
        protocol_noise_rows(rows)


def test_incompatible_speaker_sets_are_not_averaged():
    def row(run_id, speaker_hash, accuracy, n_speakers):
        return {
            "run_id": run_id,
            "speaker_set_hash": speaker_hash,
            "test_set_hash": f"test-{speaker_hash}",
            "preprocess_id": "crop",
            "noise_protocol": "demand_ch01_paired",
            "tuning_rule": "clean_enrollment_video_holdout_frozen_v1",
            "encoder": "enc",
            "noise": "paired",
            "classifier": "linear_svm",
            "budget": 2,
            "enrollment_seed": 0,
            "accuracy": accuracy,
            "macro_f1": accuracy,
            "fit_seconds": 0.0,
            "n_speakers": n_speakers,
            "n_test": 10,
        }

    summary = _summarize(pd.DataFrame([row("small", "aaa", 1.0, 8), row("large", "bbb", 0.0, 40)]))
    assert len(summary) == 2
    assert set(summary["mean_accuracy"]) == {0.0, 1.0}


def test_duplicate_cell_requires_identical_predictions():
    identity = {
        "speaker_set_hash": "aaa",
        "test_set_hash": "ttt",
        "preprocess_id": "crop",
        "noise_protocol": "demand_ch01_paired",
        "tuning_rule": "clean_enrollment_video_holdout_frozen_v1",
    }
    metrics = pd.DataFrame(
        [
            {**identity, "run_id": "one", "encoder": "e", "noise": "n", "classifier": "linear_svm", "budget": 2, "enrollment_seed": 0, "accuracy": 1, "macro_f1": 1, "fit_seconds": 0, "n_speakers": 2, "n_test": 1},
            {**identity, "run_id": "two", "encoder": "e", "noise": "n", "classifier": "linear_svm", "budget": 2, "enrollment_seed": 0, "accuracy": 1, "macro_f1": 1, "fit_seconds": 0, "n_speakers": 2, "n_test": 1},
        ]
    )
    predictions = pd.DataFrame(
        [
            {**identity, "run_id": "one", "encoder": "e", "noise": "n", "classifier": "linear_svm", "budget": 2, "enrollment_seed": 0, "utterance_id": "u", "y_pred": "a"},
            {**identity, "run_id": "two", "encoder": "e", "noise": "n", "classifier": "linear_svm", "budget": 2, "enrollment_seed": 0, "utterance_id": "u", "y_pred": "b"},
        ]
    )
    with pytest.raises(RuntimeError):
        reconcile_duplicate_cells(metrics, predictions)
    predictions.loc[predictions["run_id"] == "two", "y_pred"] = "a"
    kept = reconcile_duplicate_cells(metrics, predictions)
    assert len(kept) == 1


def test_missing_declared_speaker_aborts():
    with pytest.raises(RuntimeError):
        require_declared_speakers(["id10001"], "dev_grid", "dev")
    require_declared_speakers([], "dev_grid", "dev")


def test_development_holdout_covers_every_declared_speaker():
    assignment_path = ROOT / "manifests" / "crop_assignments.csv"
    if not assignment_path.exists():
        pytest.skip("manifests are not in this checkout")
    from speaker_id.config import load_config
    from speaker_id.selection import selection_utterances
    from speaker_id.tables import read_table

    protocol = load_config(ROOT / "configs" / "protocol.yaml")
    speakers = read_table(ROOT / "manifests" / "speakers.csv")
    assignments = read_table(assignment_path)
    subsets = read_table(ROOT / "manifests" / "enrollment_subsets.csv")
    utterances = read_table(ROOT / "manifests" / "utterances.csv")
    speaker_ids = (
        speakers[speakers["partition"] == "dev"].sort_values(["partition_order", "speaker_id"])["speaker_id"].astype(str).tolist()
    )
    assert len(speaker_ids) == 40
    for budget in (2, 10):
        fit_ids, val_ids = selection_utterances(utterances, assignments, subsets, speaker_ids, budget, "dev", protocol)
        assert not set(fit_ids) & set(val_ids)
        fit_speakers = set(utterances.set_index("utterance_id").loc[fit_ids, "speaker_id"].astype(str))
        val_speakers = set(utterances.set_index("utterance_id").loc[val_ids, "speaker_id"].astype(str))
        assert fit_speakers == set(speaker_ids)
        assert val_speakers == set(speaker_ids)


def test_paired_segment_start_does_not_depend_on_a_second_draw_from_the_same_seed():
    noise = np.random.default_rng(4).normal(size=8000)
    left, start_left = paired_segment(noise, 1000, make_rng(7, "utt", "paired_ch01"))
    right, start_right = paired_segment(noise, 1000, make_rng(7, "utt", "paired_ch01"))
    assert start_left == start_right
    assert np.allclose(left, right)
