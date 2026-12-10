import numpy as np
import pandas as pd
import pytest

from speaker_id.classifiers import fit_frozen_model, l2_normalize, select_averaged_macro_f1
from speaker_id.embed import cache_noise_id
from speaker_id.paper import assert_method_alignment, centroid_contrasts, cosine_pair_table, equivalence_table
from speaker_id.pools import split_demand


def test_demand_split_is_disjoint_and_uses_odd_positions_for_tuning():
    rows = [{"environment": name, "channel": "ch01", "sha256": name} for name in ["B", "A", "C", "D"]]
    split = split_demand(rows)
    assert split["tune_environments"] == ["A", "C"]
    assert split["test_environments"] == ["B", "D"]
    assert set(split["tune_environments"]).isdisjoint(split["test_environments"])


def test_named_pools_do_not_reuse_the_full_demand_cache_id():
    full = cache_noise_id(0, 0.0, "abc123abc123")
    tune = cache_noise_id(0, 0.0, "abc123abc123", pool="demand_tune")
    heldout = cache_noise_id(0, 0.0, "def456def456", pool="demand_test")
    assert full == "paired_s0_snr0_ch01_abc123abc123"
    assert tune != full
    assert heldout != tune
    assert cache_noise_id(0, None, "abc123abc123", pool="demand_tune") == "clean"


def test_averaged_selection_uses_the_mean_across_assignments():
    rng = np.random.default_rng(0)
    x_fit = np.vstack([rng.normal(0, 0.1, (8, 4)), rng.normal(3, 0.1, (8, 4))])
    y_fit = np.array(["a"] * 8 + ["b"] * 8)
    x_val = np.vstack([rng.normal(0, 0.1, (4, 4)), rng.normal(3, 0.1, (4, 4))])
    y_val = np.array(["a"] * 4 + ["b"] * 4)
    chosen = select_averaged_macro_f1(x_fit, y_fit, [(x_val, y_val), (x_val, y_val)], "linear_svm", search_version="v1")
    assert chosen.n_splits == 2
    assert chosen.selected_c is not None


def test_every_backend_sees_l2_normalized_embeddings():
    raw = np.array([[3.0, 0.0], [0.0, 4.0], [3.0, 0.0], [0.0, 4.0]], dtype=np.float64)
    labels = np.array(["a", "b", "a", "b"])
    unit = l2_normalize(raw)
    assert np.allclose(np.linalg.norm(unit, axis=1), 1.0)
    left = fit_frozen_model(raw * 10, labels, "centroid", None)
    right = fit_frozen_model(unit, labels, "centroid", None)
    assert np.array_equal(left["y"], right["y"])


def test_equivalence_interval_uses_percentage_points_and_the_plan_margin():
    rows = []
    for speaker, correct in (("s1", True), ("s2", False)):
        for classifier, bit in (("linear_svm", correct), ("rbf_svm", correct), ("centroid", correct)):
            rows.append(
                {
                    "encoder": "ecapa2",
                    "budget": 2,
                    "tuning_rule": "primary",
                    "noise_pool": "demand_all",
                    "snr_db": "none",
                    "enrollment_seed": 0,
                    "noise_seed": -1,
                    "speaker_id": speaker,
                    "utterance_id": f"{speaker}/v/00001",
                    "y_true": speaker,
                    "y_pred": speaker if bit else "other",
                    "classifier": classifier,
                }
            )
    frame = pd.DataFrame(rows)
    table = equivalence_table(frame, n_resamples=30, seed=0, draw_size=2)
    assert len(table) == 1
    assert table.iloc[0]["delta_accuracy_pp"] == pytest.approx(0.0)
    assert bool(table.iloc[0]["equivalent_within_1pp"]) is True
    contrasts = centroid_contrasts(frame)
    assert set(contrasts["classifier"]) == {"linear_svm", "rbf_svm"}


def test_alignment_rejects_disagreements():
    frame = pd.DataFrame(
        [
            {"encoder": "e", "budget": 2, "snr_db": "none", "enrollment_seed": 0, "noise_seed": -1, "classifier": "linear_svm", "utterance_id": "a", "y_true": "s", "y_pred": "s", "speaker_id": "s"},
            {"encoder": "e", "budget": 2, "snr_db": "none", "enrollment_seed": 0, "noise_seed": -1, "classifier": "rbf_svm", "utterance_id": "b", "y_true": "s", "y_pred": "s", "speaker_id": "s"},
        ]
    )
    with pytest.raises(ValueError):
        assert_method_alignment(frame)


def test_cosine_marks_within_and_between_speaker_pairs():
    table = cosine_pair_table(
        np.eye(2),
        np.eye(2),
        np.array(["s", "t"]),
        np.array(["s", "t"]),
    )
    assert set(table["relation"]) == {"within_speaker", "between_speaker"}
    within = table.loc[table["relation"] == "within_speaker", "cosine"]
    assert np.allclose(within, 1.0)


def test_final_audio_review_gates_scoring_and_rescreens_replacements(tmp_path):
    import json

    import yaml

    from speaker_id.audio import sha256_file
    from speaker_id.content_checks import close_final_content, require_final_content_clearance, run_final_content_screen
    from speaker_id.splits import build_protocol
    from tests.support import small_protocol, speaker_block, write_wav

    speaker = "id99999"
    protocol = small_protocol(n_dev_speakers=0, n_final_speakers=1)
    utterances = pd.DataFrame(speaker_block(speaker, n_videos=5))
    speakers, assignments, subsets = build_protocol(utterances, protocol, genders=None)
    left = subsets["utterance_id"].iloc[0]
    right = assignments.loc[assignments["role"] == "test", "utterance_id"].iloc[0]
    audio = tmp_path / "audio"
    rng = np.random.default_rng(0)
    shared = rng.normal(0, 0.1, 32000)
    for index, value in utterances["utterance_id"].items():
        path = audio / f"{value}.wav"
        write_wav(path, shared if value in {left, right} else rng.normal(0, 0.1, 32000), 16000)
        utterances.loc[index, "sha256"] = sha256_file(path)
        utterances.loc[index, "audio_path"] = "/old-machine/" + value + ".wav"

    original = tmp_path / "original"
    original.mkdir()
    for name, frame in {
        "speakers": speakers,
        "crop_assignments": assignments,
        "enrollment_subsets": subsets,
        "utterances": utterances,
    }.items():
        frame.to_csv(original / f"{name}.csv", index=False)

    def config_for(manifest, output):
        config = tmp_path / f"{manifest.name}.yaml"
        config.write_text(
            yaml.safe_dump({
                "paths": {"manifest_dir": str(manifest), "audio_root": str(audio)},
                "protocol": protocol,
                "output_dir": str(output),
            }),
            encoding="utf-8",
        )
        return str(config)

    output = tmp_path / "screen-original"
    config = config_for(original, output)
    with pytest.raises(RuntimeError, match="review is open"):
        require_final_content_clearance(original)
    run_final_content_screen(config)
    template = output / "final_content_review_template.csv"
    review = pd.read_csv(template, keep_default_na=False)
    assert list(zip(review["left_utterance_id"], review["right_utterance_id"])) == [(left, right)]
    assert (output / review.at[0, "comparison"]).is_file()
    revised = tmp_path / "revised"
    with pytest.raises(ValueError, match="Every pair"):
        close_final_content(config, str(template), str(revised))
    review["decision"] = "same recorded event"
    decisions = output / "decisions.csv"
    review.to_csv(decisions, index=False)
    close_final_content(config, str(decisions), str(revised))
    with pytest.raises(RuntimeError, match="review is open"):
        require_final_content_clearance(revised)
    rebuilt = pd.read_csv(revised / "enrollment_subsets.csv")
    assert left not in set(rebuilt["utterance_id"])
    assert pd.read_csv(revised / "crop_assignments.csv").query("role == 'test'").equals(assignments.query("role == 'test'"))

    revised_output = tmp_path / "screen-revised"
    revised_config = config_for(revised, revised_output)
    run_final_content_screen(revised_config)
    close_final_content(revised_config, str(revised_output / template.name), None)
    require_final_content_clearance(revised)
    count = json.loads((revised / "final_content_clearance.json").read_text())["n_pairs_reviewed"]
    assert count == 0
    subsets_path = revised / "enrollment_subsets.csv"
    subsets_path.write_text(subsets_path.read_text() + "\n")
    with pytest.raises(RuntimeError, match="changed after content review"):
        require_final_content_clearance(revised)


def test_speaker_bootstrap_weights_crops_and_averages_assignments():
    from speaker_id.paper import _bootstrap_accuracy

    rows = []
    for enrollment in (0, 1):
        for seed in (0, 1, 2):
            for speaker, n_crops in (("a", 1), ("b", 3), ("c", 5)):
                for crop in range(n_crops):
                    rows.append({
                        "speaker_id": speaker,
                        "enrollment_seed": enrollment,
                        "noise_seed": seed,
                        "rbf_correct": (crop + seed) % 3 == 0,
                        "linear_correct": (crop + enrollment) % 2 == 0,
                    })
    frame = pd.DataFrame(rows)

    def accuracy(draw):
        sampled = pd.concat([frame[frame["speaker_id"] == speaker] for speaker in draw])
        return sampled.groupby(["enrollment_seed", "noise_seed"])[["rbf_correct", "linear_correct"]].mean().mean()

    speakers = ["a", "b", "c"]
    draws, rbf, linear = _bootstrap_accuracy(frame, 20, 0, 3)
    np.testing.assert_allclose([rbf, linear], accuracy(speakers))
    expected = []
    for draw in np.random.default_rng(0).integers(0, len(speakers), size=(20, 3)):
        rbf_accuracy, linear_accuracy = accuracy([speakers[index] for index in draw])
        expected.append((rbf_accuracy - linear_accuracy) * 100)
    np.testing.assert_allclose(draws, expected, atol=1e-12)
