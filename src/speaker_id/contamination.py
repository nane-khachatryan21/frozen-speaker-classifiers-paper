"""Record what is and is not known about encoder training overlap."""

from __future__ import annotations

import json
from pathlib import Path

from speaker_id.metadata import load_speaker_table, normalize_name


def render_contamination(vox1_meta: Path, vox2_meta: Path, study_speakers: dict[str, str] | None = None) -> str:
    """``study_speakers`` maps speaker id to partition for the local protocol."""
    vox1 = load_speaker_table(vox1_meta) if vox1_meta.exists() else []
    vox2 = load_speaker_table(vox2_meta) if vox2_meta.exists() else []
    vox2_dev = [row for row in vox2 if row["split"] in {"", "dev", "development"}]
    if any(row["split"] for row in vox2):
        vox2_names = vox2_dev
        vox2_scope = "development rows"
    else:
        vox2_names = vox2
        vox2_scope = "every row in the downloaded table, because no split column was found"

    fetch_lines = []
    status_path = vox1_meta.parent / "fetch_status.json"
    if status_path.exists():
        status = json.loads(status_path.read_text(encoding="utf-8"))
        fetch_lines.append("## Metadata download")
        fetch_lines.append("")
        for filename, info in status.items():
            if info.get("ok"):
                fetch_lines.append(
                    f"- `{filename}` is present ({info.get('bytes')} bytes) from {info.get('url')}."
                )
            else:
                fetch_lines.append(
                    f"- Could not download `{filename}` from {info.get('url')}: {info.get('error')}."
                )
            if info.get("note"):
                fetch_lines.append(f"  {info['note']}")
        fetch_lines.append("")
        if vox1 and vox2:
            fetch_detail = "Identity tables that are present are used for the name intersection below."
        else:
            parts = [
                "The Oxford copies of the identity tables did not respond.",
                "A VoxCeleb1 identity table is present." if vox1 else "No VoxCeleb1 identity table is present.",
                "A VoxCeleb2 identity table is present." if vox2 else "No VoxCeleb2 identity table is present, so the name intersection was not run.",
                "Gender stratification runs only when every protocol-eligible speaker has a gender in the VoxCeleb1 table.",
            ]
            fetch_detail = " ".join(parts)
        fetch_lines.append(fetch_detail)
        fetch_lines.append("")

    lines = [
        "# Encoder training exposure",
        "",
        "This note separates published claims from checks that were actually run in this workspace. It does not treat different dataset names as evidence that the encoders are independent of these speakers or recordings.",
        "",
        "## Published training claims",
        "",
        "- `yangwang825/ecapa-tdnn-vox2` is a SpeechBrain ECAPA-TDNN. The model card says it was trained from scratch on the VoxCeleb2 development set (5,994-way output), with MUSAN and RIR augmentation, additive-margin softmax, and 20 cyclical-learning-rate epochs. The card also reports VoxCeleb1-O, VoxCeleb1-E, and VoxCeleb1-H verification scores. VoxCeleb1-E covers all 1,251 VoxCeleb1 speakers. Those published scores show that this checkpoint was evaluated on the dataset this study samples from. They do not, by themselves, establish that those scores were the criterion used to select the checkpoint.",
        "- `Jenthe/ECAPA2` is the scripted model `ecapa2.pt`. The ECAPA2 paper says training used the VoxCeleb2 development partition, two-second crops, speed augmentation, MUSAN (noise, music, and babble), RIR, and SpecAugment, followed by a large-margin fine-tuning stage. The paper reports VoxCeleb1 verification results. That is the same kind of published evaluation exposure. It is not proof that those scores were the selection criterion.",
        "- The VoxCeleb2 paper and the current Oxford dataset page say the VoxCeleb2 development identities were constructed to exclude VoxCeleb1 and SITW identities. That is a claim about the celebrity lists at construction time.",
        "- `speechbrain/spkrec-ecapa-voxceleb` was not used. That checkpoint is trained on VoxCeleb1 and VoxCeleb2 together.",
        "- Both training recipes use MUSAN. A later MUSAN test would be a familiar noise family, not a new acoustic domain. The noise path in this project is configurable for that reason.",
        "",
        "## Local identity check",
        "",
    ]
    if not vox1 or not vox2:
        missing = []
        if not vox1:
            missing.append(str(vox1_meta))
        if not vox2:
            missing.append(str(vox2_meta))
        lines.append(
            "The name intersection was not run. Missing metadata: " + ", ".join(missing) + ". Until those tables are present, identity overlap stays unresolved."
        )
    else:
        names1 = {row["normalized_name"] for row in vox1 if row["normalized_name"]}
        names2 = {row["normalized_name"] for row in vox2_names if row["normalized_name"]}
        overlap = sorted(names1 & names2)
        lines.append(f"VoxCeleb1 metadata rows read: {len(vox1)}.")
        lines.append(f"VoxCeleb2 metadata rows used: {len(vox2_names)} ({vox2_scope}).")
        lines.append(f"Normalized display-name intersection: {len(overlap)}.")
        if overlap:
            lines.append("")
            lines.append("Overlapping normalized names:")
            lines.append("")
            for name in overlap:
                lines.append(f"- {name}")
        else:
            lines.append("")
            lines.append("No overlapping normalized display names were found in the tables that were read. This is only a name-string check. It can miss aliases, spelling differences, and the same person under a different VGGFace id, and it says nothing about shared YouTube recordings.")
        if study_speakers:
            id_to_name = {row["speaker_id"]: row["normalized_name"] for row in vox1}
            study_overlap = []
            for speaker_id, partition in sorted(study_speakers.items()):
                name = id_to_name.get(speaker_id, "")
                if name and name in names2:
                    study_overlap.append((speaker_id, partition, name))
            lines.append("")
            lines.append(f"Study speakers whose normalized name is in the VoxCeleb2 table used above: {len(study_overlap)}.")
            for speaker_id, partition, name in study_overlap:
                lines.append(f"- {speaker_id} ({partition}): {name}")
    lines.extend(
        [
            "",
            *fetch_lines,
            "## Recording overlap",
            "",
            "YouTube-id overlap between this VoxCeleb1 development tree and the VoxCeleb2 training recordings was not tested. A VoxCeleb2 video list was not available locally. Different dataset names do not establish that the recordings are disjoint.",
            "",
            "## What a classifier comparison can still support",
            "",
            "On one frozen checkpoint, linear and RBF SVMs see the same embeddings and the same enrollment lists. That comparison does not require the checkpoint to be unexposed. A comparison between the two encoders is more exposed to the fact that both releases were already scored on VoxCeleb1 verification protocols.",
            "",
        ]
    )
    return "\n".join(lines) + "\n"
