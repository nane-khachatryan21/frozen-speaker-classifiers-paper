import pandas as pd

from speaker_id.audit import apply_exclusion_rules
from speaker_id.integrity import verify_protocol
from speaker_id.splits import allocate_slots, build_protocol
from speaker_id.tables import read_table
from tests.support import crop_rows, frame_from, small_protocol, speaker_block


def test_allocate_slots_uses_largest_remainder():
    allocation = allocate_slots({"f": 4, "m": 6}, 4)
    assert allocation == {"f": 2, "m": 2}


def test_partitions_are_disjoint_and_budgets_are_prefixes(tmp_path):
    rows = []
    for index in range(4):
        rows.extend(speaker_block(f"s{index}"))
    rows.extend(crop_rows("s0", "SHARED", 2, reason="multi_speaker_video"))
    rows.extend(crop_rows("s1", "SHARED", 2, reason="multi_speaker_video"))
    config = small_protocol()
    speakers, assignments, subsets = build_protocol(frame_from(rows), config, genders=None)
    assert verify_protocol(speakers, assignments, subsets, config) == []
    dev = set(speakers.loc[speakers["partition"] == "dev", "speaker_id"])
    final = set(speakers.loc[speakers["partition"] == "final", "speaker_id"])
    assert dev.isdisjoint(final)
    assert len(dev) == 2 and len(final) == 2
    shared = assignments[assignments["video_id"] == "SHARED"]
    assert set(shared["role"]) == {"excluded"}
    for (_speaker, _seed), group in subsets.groupby(["speaker_id", "enrollment_seed"]):
        ordered = group.sort_values("rank")
        prefix = ordered.loc[ordered["rank"] < 2, "utterance_id"].tolist()
        assert prefix == ordered["utterance_id"].tolist()[:2]
        assert ordered.iloc[0]["video_id"] != ordered.iloc[1]["video_id"]

    for name, table in {
        "speakers.csv": speakers,
        "crop_assignments.csv": assignments,
        "enrollment_subsets.csv": subsets,
    }.items():
        table.to_csv(tmp_path / name, index=False)
    reloaded_errors = verify_protocol(
        read_table(tmp_path / "speakers.csv"),
        read_table(tmp_path / "crop_assignments.csv"),
        read_table(tmp_path / "enrollment_subsets.csv"),
        config,
    )
    assert reloaded_errors == []


def test_missing_audio_keeps_the_metadata_partition():
    rows = [row for index in range(4) for row in speaker_block(f"s{index}", audio_status="missing")]
    speakers, _assignments, _subsets = build_protocol(frame_from(rows), small_protocol(), genders=None)
    assert int(speakers["protocol_eligible"].sum()) == 4
    assert int(speakers["audio_eligible"].sum()) == 0
    assert set(speakers["partition"]) == {"dev", "final"}


def test_one_recording_speaker_is_ineligible():
    rows = speaker_block("wide")
    rows.extend(crop_rows("narrow", "only", 30))
    speakers, _assignments, _subsets = build_protocol(frame_from(rows), small_protocol(n_dev_speakers=1, n_final_speakers=1), genders=None)
    narrow = speakers.set_index("speaker_id").loc["narrow"]
    assert not bool(narrow["protocol_eligible"])
    assert narrow["partition"] == "ineligible"


def test_gender_stratification_preserves_both_groups():
    rows = [row for index in range(10) for row in speaker_block(f"s{index}")]
    genders = {f"s{index}": ("m" if index < 6 else "f") for index in range(10)}
    config = small_protocol(n_dev_speakers=4, n_final_speakers=4, enrollment_seeds=[0])
    speakers, _assignments, _subsets = build_protocol(frame_from(rows), config, genders)
    dev = speakers[speakers["partition"] == "dev"]
    counts = dev["gender"].value_counts().to_dict()
    assert counts == {"m": 2, "f": 2}
    assert speakers["stratification"].iloc[0] == "stratified_gender"


def test_exclusion_rules_keep_near_duplicates_and_one_exact_copy():
    rows = crop_rows("s", "v1", 1) + crop_rows("s", "v2", 1)
    rows[0]["sha256"] = "same"
    rows[1]["sha256"] = "same"
    rows[0]["file_size"] = 50
    rows[1]["file_size"] = 50
    rows[0]["duration_audio_sec"] = 5.0
    rows[1]["duration_audio_sec"] = 5.0
    ruled = apply_exclusion_rules(pd.DataFrame(rows), set(), 0.5, 0.05)
    assert ruled.loc[ruled["utterance_id"] == "s/v1/00000", "protocol_exclude_reason"].item() == ""
    assert ruled.loc[ruled["utterance_id"] == "s/v2/00000", "protocol_exclude_reason"].item() == "exact_duplicate"
    assert bool(ruled["near_duplicate_flag"].all())

    same_video = pd.DataFrame(crop_rows("s", "v1", 2))
    same_video["file_size"] = 50
    same_video["duration_audio_sec"] = 5.0
    not_flagged = apply_exclusion_rules(same_video, set(), 0.5, 0.05)
    assert not bool(not_flagged["near_duplicate_flag"].any())

    shared = pd.DataFrame(crop_rows("a", "interview", 1) + crop_rows("b", "interview", 1))
    shared = apply_exclusion_rules(shared, {"listed"}, 0.5, 0.05)
    assert set(shared["protocol_exclude_reason"]) == {"multi_speaker_video"}

    official = pd.DataFrame(crop_rows("a", "listed", 1))
    official.loc[0, "duration_audio_sec"] = 1.0
    official = apply_exclusion_rules(official, {"listed"}, 0.5, 0.05)
    assert official.loc[0, "protocol_exclude_reason"] == "official_duplicate"
    assert bool(official.loc[0, "duration_mismatch_flag"])
