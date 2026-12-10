"""Write the audited protocol tables and the narrative audit notes."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from speaker_id.audit import run_audit
from speaker_id.config import load_config, paths_of, project_root, protocol_config, resolve_path
from speaker_id.contamination import render_contamination
from speaker_id.integrity import verify_protocol
from speaker_id.metadata import gender_map
from speaker_id.splits import build_protocol
from speaker_id.tables import read_table


def _count_reason(frame: pd.DataFrame, reason: str) -> int:
    return int((frame["protocol_exclude_reason"] == reason).sum())


def render_audit_summary(utterances: pd.DataFrame, speakers: pd.DataFrame, assignments: pd.DataFrame) -> str:
    dev = speakers[speakers["partition"] == "dev"]
    final = speakers[speakers["partition"] == "final"]
    experimental = assignments[assignments["partition"].isin(["dev", "final"])]
    used = experimental[experimental["role"].isin(["enrollment_pool", "test"])]
    ready = 0
    if not used.empty:
        status = utterances.set_index("utterance_id")["audio_status"]
        ready = int(used["utterance_id"].map(status).eq("present").sum())
    coverage = (ready / len(used)) if len(used) else 0.0
    shared_videos = int(
        utterances.groupby("video_id")["speaker_id"].nunique().gt(1).sum()
    )
    stratification = speakers["stratification"].iloc[0] if len(speakers) else "unknown"
    dev_enroll = int(dev["n_enroll_crops"].median()) if len(dev) else 0
    dev_test = int(dev["n_test_crops"].median()) if len(dev) else 0
    lines = [
        "# Dataset audit",
        "",
        "The face-track tree is the VoxCeleb1 development partition. Each crop file is a face track (frame, bounding box, and track confidence), not a transcript. Duration in the manifest uses the track length divided by 25 frames per second until a waveform duration replaces it.",
        "",
        "## Inventory",
        "",
        f"- Speakers: {utterances['speaker_id'].nunique()}",
        f"- Speaker-video directories: {utterances.groupby(['speaker_id', 'video_id']).ngroups}",
        f"- Distinct YouTube ids: {utterances['video_id'].nunique()}",
        f"- Crops: {len(utterances)}",
        f"- Waveforms present: {(utterances['audio_status'] == 'present').sum()}",
        f"- Waveforms missing: {(utterances['audio_status'] == 'missing').sum()}",
        f"- Waveforms unreadable: {(utterances['audio_status'] == 'unreadable').sum()}",
        "",
        "## Exclusions",
        "",
        f"- YouTube ids shared by more than one speaker: {shared_videos}. Crops removed as `multi_speaker_video`: {_count_reason(utterances, 'multi_speaker_video')}. A shared interview recording is kept out of both enrollment and test so one speaker's enrollment cannot be the other speaker's test channel.",
        f"- Crops removed as official VoxCeleb duplicate videos: {_count_reason(utterances, 'official_duplicate')}. The public list names the repeated copy and does not name its mate, so only the listed YouTube id is removed.",
        f"- Exact audio-hash duplicates removed after keeping the first path: {_count_reason(utterances, 'exact_duplicate')}.",
        f"- Crops flagged, and kept, as possible near-duplicates (same speaker, different video, same duration to the millisecond and same file size): {int(utterances['near_duplicate_flag'].sum())}.",
        f"- Crops flagged, and kept, because the waveform duration disagrees with the face-track duration: {int(utterances['duration_mismatch_flag'].sum())}.",
        "",
        "## Protocol",
        "",
        "A speaker is protocol-eligible when the remaining crops can supply two enrollment videos with at least 20 enrollment crops and two disjoint test videos with at least 10 test crops. Missing waveforms do not remove a crop from this assignment. They do mark the speaker as not audio-eligible.",
        "",
        f"- Protocol-eligible speakers: {int(speakers['protocol_eligible'].sum())}",
        f"- Audio-eligible speakers, using only playable crops: {int(speakers['audio_eligible'].sum())}",
        f"- Development speakers: {len(dev)}",
        f"- Final-evaluation speakers: {len(final)}",
        f"- Eligible speakers left unused: {int((speakers['partition'] == 'unused').sum())}",
        f"- Ineligible speakers: {int((speakers['partition'] == 'ineligible').sum())}",
        f"- Speaker allocation: {stratification}",
        f"- Median enrollment crops among development speakers: {dev_enroll}",
        f"- Median held-out test crops among development speakers: {dev_test}",
        "",
        "Development and final identities are disjoint. Inside each set, enrollment and test use the same speakers and disjoint YouTube videos. Enrollment budgets 2, 5, 10, and 20 are prefixes of one 20-crop round-robin list for each enrollment seed. Seeds 0 through 4 are written for both partitions. Scoring the final partition is locked in the evaluation command.",
        "",
        f"Playable coverage of development and final enrollment/test crops: {ready}/{len(used)} ({coverage:.1%}).",
        "",
    ]
    if coverage < 1:
        lines.append(
            "Playable coverage is incomplete for the split just written. Missing waveforms stay in the utterance table as audio_status. Re-run audit and splits after those files are present. Do not treat a pilot on an incomplete download as the development set."
        )
    else:
        lines.append("Every assigned development and final crop had a readable waveform at the time of this split.")
    lines.append("")
    return "\n".join(lines)


def run_splits(config_path: str) -> None:
    config = load_config(config_path)
    protocol = protocol_config(config)
    paths = paths_of(config)
    root = project_root()
    manifest_dir = resolve_path(paths["manifest_dir"], root)
    utterance_path = manifest_dir / "utterances.csv"
    if not utterance_path.exists():
        raise FileNotFoundError(f"Missing {utterance_path}. Run the audit command first.")
    utterances = read_table(utterance_path)
    meta_path = resolve_path(protocol.get("vox1_meta", "references/vox1_meta.csv"), root)
    genders = gender_map(meta_path) if meta_path.exists() else {}
    speakers, assignments, subsets = build_protocol(utterances, protocol, genders)
    errors = verify_protocol(speakers, assignments, subsets, protocol)
    if errors:
        preview = "\n".join(errors[:20])
        raise RuntimeError(f"Protocol failed integrity checks ({len(errors)}):\n{preview}")
    manifest_dir.mkdir(parents=True, exist_ok=True)
    speakers.to_csv(manifest_dir / "speakers.csv", index=False)
    assignments.to_csv(manifest_dir / "crop_assignments.csv", index=False)
    subsets.to_csv(manifest_dir / "enrollment_subsets.csv", index=False)
    notes = root / "notes"
    notes.mkdir(parents=True, exist_ok=True)
    (notes / "audit_summary.md").write_text(
        render_audit_summary(utterances, speakers, assignments),
        encoding="utf-8",
    )
    study = {
        str(row.speaker_id): str(row.partition)
        for row in speakers.itertuples(index=False)
        if row.partition in {"dev", "final"}
    }
    vox2_path = resolve_path(protocol.get("vox2_meta", "references/vox2_meta.csv"), root)
    (notes / "contamination.md").write_text(
        render_contamination(meta_path, vox2_path, study),
        encoding="utf-8",
    )
    print(
        {
            "dev": int((speakers["partition"] == "dev").sum()),
            "final": int((speakers["partition"] == "final").sum()),
            "unused": int((speakers["partition"] == "unused").sum()),
            "ineligible": int((speakers["partition"] == "ineligible").sum()),
            "audio_eligible": int(speakers["audio_eligible"].sum()),
        },
        flush=True,
    )


def audit_then_note(config_path: str) -> None:
    """Run inventory. Split notes are refreshed by the splits command."""
    run_audit(config_path)
