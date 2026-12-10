import json

import numpy as np
import pandas as pd
import pytest

from speaker_id.analysis import paired_outcomes, speaker_cluster_bootstrap
from speaker_id.classifiers import boundary_unresolved, candidate_grid, fit_and_predict, gamma_scale_value, l2_normalize
from speaker_id.config import FinalEvaluationLocked
from speaker_id.embed import cache_noise_id, realize_paired
from speaker_id.followup import same_membership
from speaker_id.noise import add_aligned_noise, measure_snr_db
from speaker_id.overlap import peak_normalized_correlation, screen_development_content
from speaker_id.report import _degradation, _normalize_factors, _summarize
from speaker_id.settings import load_frozen_settings, refuse_final_retune, settings_equal
from tests.support import write_wav
from tests.test_classifiers import _separated, _split_last_video


def test_v2_extends_rbf_and_logistic_once_and_leaves_linear_svm():
    rbf_v1, _rule = candidate_grid("rbf_svm", "v1")
    rbf_v2, _rule = candidate_grid("rbf_svm", "v2")
    assert len(rbf_v1) == 12
    assert (100.0, 0.01) in rbf_v2
    assert (1000.0, 0.001) in rbf_v2
    assert (0.1, 0.001) in rbf_v2
    assert len(rbf_v2) == 20
    logistic_v1, _rule = candidate_grid("logistic_regression", "v1")
    logistic_v2, _rule = candidate_grid("logistic_regression", "v2")
    assert [row[0] for row in logistic_v2] == [row[0] for row in logistic_v1] + [10000.0]
    assert candidate_grid("linear_svm", "v1")[0] == candidate_grid("linear_svm", "v2")[0]
    assert boundary_unresolved("rbf_svm", 1000.0, 0.01)
    assert boundary_unresolved("rbf_svm", 10.0, 0.001)
    assert not boundary_unresolved("rbf_svm", 100.0, 0.01)
    assert boundary_unresolved("logistic_regression", 10000.0, None)
    assert not boundary_unresolved("linear_svm", 1000.0, None)


def test_imported_settings_are_not_searched():
    features, labels, groups = _separated()
    x_train, y_train, train_groups, x_test, _y_test = _split_last_video(features, labels, groups)
    result = fit_and_predict(
        x_train,
        y_train,
        train_groups,
        x_test,
        "rbf_svm",
        standardize=False,
        frozen=(1.0, "scale"),
    )
    assert result.grid_rows == []
    assert result.selection_rule == "frozen_from_clean_enrollment_holdout"
    assert result.search_version == "frozen"
    assert result.boundary_unresolved is False
    assert result.gamma_numeric == pytest.approx(gamma_scale_value(l2_normalize(x_train)))


def test_final_partition_refuses_to_select():
    refuse_final_retune({"partition": "dev"})
    with pytest.raises(FinalEvaluationLocked):
        refuse_final_retune({"partition": "final", "allow_final_eval": False, "frozen_settings_path": "settings.json"})
    with pytest.raises(RuntimeError, match="refuses to select"):
        refuse_final_retune({"partition": "final", "allow_final_eval": True})


def test_loaded_settings_match_numeric_gamma_and_skip_centroid(tmp_path):
    path = tmp_path / "settings.json"
    path.write_text(
        json.dumps(
            {
                "selected": [
                    {"encoder": "ecapa2", "budget": 2, "classifier": "centroid", "selected_C": "", "selected_gamma": ""},
                    {"encoder": "ecapa2", "budget": 2, "classifier": "rbf_svm", "selected_C": 100, "selected_gamma": 0.01, "validation_macro_f1": 0.5},
                ]
            }
        ),
        encoding="utf-8",
    )
    loaded = load_frozen_settings(path)
    assert list(loaded) == [("ecapa2", 2, "rbf_svm")]
    assert settings_equal((100.0, "0.01"), loaded[("ecapa2", 2, "rbf_svm")])
    assert not settings_equal((1000.0, 0.01), loaded[("ecapa2", 2, "rbf_svm")])


def test_report_keeps_tuning_rules_and_noise_seeds_apart_and_treats_unmixed_audio_as_original():
    frame = pd.DataFrame(
        {
            "speaker_set_hash": ["a", "a"],
            "test_set_hash": ["b", "b"],
            "preprocess_id": ["p", "p"],
            "noise_protocol": ["n", "n"],
            "tuning_rule": ["v1", "v2"],
            "noise_seed": [0, 0],
            "snr_db": [0, 0],
            "run_id": ["r", "r"],
            "encoder": ["e", "e"],
            "noise": ["paired", "paired"],
            "classifier": ["linear_svm", "linear_svm"],
            "budget": [2, 2],
            "enrollment_seed": [0, 0],
            "accuracy": [0.5, 1.0],
            "macro_f1": [0.5, 1.0],
            "n_test": [10, 10],
            "n_speakers": [4, 4],
            "fit_seconds": [0.0, 0.0],
        }
    )
    assert len(_summarize(frame)) == 2
    seeds = frame.copy()
    seeds["tuning_rule"] = "v1"
    seeds["noise_seed"] = [0, 1]
    assert len(_summarize(seeds)) == 2
    mixed = frame.copy()
    mixed["tuning_rule"] = "v1"
    mixed["noise_seed"] = [-1, 0]
    mixed["snr_db"] = ["none", 0]
    mixed["noise"] = ["no_added_noise", "paired_s0_snr0"]
    mixed["accuracy"] = [0.9, 0.7]
    mixed["macro_f1"] = [0.9, 0.7]
    per_seed, _summary = _degradation(mixed)
    assert len(per_seed) == 1
    assert per_seed.iloc[0]["degradation_accuracy"] == pytest.approx(0.2)


def test_speaker_cluster_interval_uses_one_fixed_split():
    rows = []
    for speaker in range(4):
        for crop in range(3):
            linear_ok = speaker < 3
            rbf_ok = True
            for classifier, correct in (("linear_svm", linear_ok), ("rbf_svm", rbf_ok)):
                rows.append(
                    {
                        "run_id": "r",
                        "encoder": "e",
                        "noise": "no_added_noise",
                        "noise_seed": -1,
                        "snr_db": "none",
                        "enrollment_seed": 0,
                        "budget": 2,
                        "classifier": classifier,
                        "utterance_id": f"{speaker}-{crop}",
                        "speaker_id": f"s{speaker}",
                        "video_id": f"v{speaker}",
                        "y_true": f"s{speaker}",
                        "y_pred": f"s{speaker}" if correct else "other",
                    }
                )
    outcomes = paired_outcomes(pd.DataFrame(rows))
    interval = speaker_cluster_bootstrap(outcomes, n_resamples=200, seed=0)
    assert len(interval) == 1
    assert interval.iloc[0]["delta_accuracy"] == pytest.approx(0.25)
    assert interval.iloc[0]["bootstrap_low"] <= interval.iloc[0]["delta_accuracy"] <= interval.iloc[0]["bootstrap_high"]
    assert interval.iloc[0]["n_speakers"] == 4
    assert interval.iloc[0]["cluster"] == "test_speaker"


def test_snr_text_and_numbers_pair_as_one_condition():
    rows = []
    for classifier, snr in (("linear_svm", 0.0), ("rbf_svm", "0.0")):
        rows.append(
            {
                "classifier": classifier,
                "utterance_id": "u1",
                "speaker_id": "s1",
                "video_id": "v1",
                "y_true": "s1",
                "y_pred": "s1",
                "snr_db": snr,
                "noise_seed": "0",
                "encoder": "e",
                "noise": "paired",
                "budget": 2,
                "enrollment_seed": 0,
            }
        )
    outcomes = paired_outcomes(_normalize_factors(pd.DataFrame(rows)))
    assert len(outcomes) == 1
    assert outcomes.iloc[0]["snr_db"] == "0.0"


def test_scored_membership_is_exact():
    assert same_membership(["a", "b"], ["b", "a"])
    assert not same_membership(["a", "b"], ["a"])
    assert not same_membership(["a"], ["a", "b"])


def test_snr_changes_gain_and_not_the_paired_segment(tmp_path):
    sample_rate = 16000
    noise = np.random.default_rng(0).normal(0.0, 1.0, size=sample_rate * 5).astype(np.float32)
    path = tmp_path / "noise.wav"
    write_wav(path, noise, sample_rate)
    rows = [{"path": str(path), "sha256": "abc", "environment": "DKITCHEN", "channel": "ch01"}]
    _row, segment, start = realize_paired(rows, 0, "utt", sample_rate, sample_rate)
    _again, segment_again, start_again = realize_paired(rows, 0, "utt", sample_rate, sample_rate)
    assert start == start_again
    assert np.allclose(segment, segment_again)
    speech = np.sin(2 * np.pi * 440 * np.arange(sample_rate) / sample_rate).astype(np.float32)
    mixtures = {}
    for snr in (0.0, 10.0, 20.0):
        mixed = add_aligned_noise(speech, segment, snr, sample_rate)
        mixtures[snr] = mixed
        assert abs(measure_snr_db(speech, mixed, sample_rate) - snr) < 0.5
    assert not np.allclose(mixtures[0.0], mixtures[10.0])
    assert cache_noise_id(0, 0.0, "hashvalue") != cache_noise_id(1, 0.0, "hashvalue")
    assert cache_noise_id(0, 0.0, "hashvalue") != cache_noise_id(0, 10.0, "hashvalue")
    assert cache_noise_id(0, 10.0, "hashvalue") != cache_noise_id(0, 20.0, "otherhash")


def test_content_screen_flags_a_shared_prefix_and_keeps_the_rows():
    wave = np.sin(2 * np.pi * 220 * np.arange(32000) / 16000).astype(np.float32)
    other = np.random.default_rng(1).normal(0.0, 1.0, size=wave.size).astype(np.float32)
    shifted = np.concatenate([np.zeros(160, dtype=np.float32), wave[:-160]])
    assert peak_normalized_correlation(wave, wave) >= 0.95
    assert peak_normalized_correlation(wave, shifted) >= 0.95
    assert peak_normalized_correlation(wave, other) < 0.95
    speakers = pd.DataFrame({"speaker_id": ["s1"], "partition": ["dev"]})
    assignments = pd.DataFrame(
        {
            "speaker_id": ["s1", "s1"],
            "video_id": ["enroll", "test"],
            "role": ["enrollment_pool", "test"],
            "utterance_id": ["e1", "t1"],
            "partition": ["dev", "dev"],
        }
    )
    utterances = pd.DataFrame(
        {
            "utterance_id": ["e1", "t1"],
            "audio_path": ["enroll.wav", "test.wav"],
            "sha256": ["aaa", "bbb"],
        }
    )
    store = {"enroll.wav": wave, "test.wav": shifted}

    def load_prefix(path, cache):
        return store[path]

    flagged = screen_development_content(utterances, speakers, assignments, load_prefix=load_prefix)
    assert len(flagged) == 1
    assert bool(flagged.iloc[0]["prefix_sha256_match"]) is False
    assert flagged.iloc[0]["peak_correlation"] >= 0.95
    assert list(assignments["utterance_id"]) == ["e1", "t1"]
