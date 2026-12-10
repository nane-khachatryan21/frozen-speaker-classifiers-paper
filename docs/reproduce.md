# Reproduce the final experiment

The reader path, which needs no audio and no checkpoints, is in the [root README](../README.md). This page is for a new scoring run.

## Data and checkpoints

Place files in this layout, or point the environment variables below at an existing tree. `VOX1_AUDIO_ROOT` may be the `wav/` directory or its parent. `NOISE_ROOT` replaces `data/demand`.

```text
data/voxceleb1/id10001/<youtube_id>/00001.wav
data/voxceleb1_meta/
data/demand/<ENVIRONMENT>/ch01.wav
data/musan/noise/
```

| Resource | Link | Terms recorded here |
| --- | --- | --- |
| VoxCeleb1 | https://www.robots.ox.ac.uk/~vgg/data/voxceleb/vox1.html | Follow the VoxCeleb research terms on that page. |
| DEMAND | https://zenodo.org/records/1227121 | Follow the DEMAND research terms. The run uses the 17 `ch01` files named in `results/inputs/noise_pools.json`. |
| MUSAN | https://www.openslr.org/17/ | MUSAN is published under CC BY 4.0. The scorer uses files whose path contains `noise` and excludes `speech` and `music`. MUSAN is not used to choose hyperparameters. |
| ECAPA-TDNN | https://huggingface.co/yangwang825/ecapa-tdnn-vox2 | Revision `c605f57148d4e910d4241eec714d7bc948220adb`. Confirm the model card before reuse. |
| ECAPA2 | https://huggingface.co/Jenthe/ECAPA2 | Revision `207cb6d137c671a12ba820ebec3b719549b06c0f`. The project code records this checkpoint as CC BY-NC 4.0. |

The final command loads those revisions and checks the weight hashes in `results/inputs/encoders.json`. A different download fails before scoring.

## Configure paths

`configs/paths.yaml` and `configs/final_protocol_v3_run.yaml` use the layout above. Override the audio and DEMAND roots without editing the files:

```bash
export VOX1_AUDIO_ROOT="/path/to/voxceleb1/wav"
export NOISE_ROOT="/path/to/demand"
```

Utterance rows store `data/voxceleb1/<utterance_id>.wav`. When `VOX1_AUDIO_ROOT` points at a VoxCeleb tree, the scorer replaces that path using the utterance ID. The stored SHA-256 is still checked against the file bytes.

## What the split files contain

`manifests/final_content_v1/speakers.csv` lists the 40 development speakers, the 160 final speakers, and the unused speakers. `crop_assignments.csv` gives each crop a role. `enrollment_subsets.csv` is the seeded 20-crop enrollment list; budgets 2, 5, 10, and 20 are prefixes of that list. `enrollment_changes.csv` and `final_content_correction.json` record enrollment crops removed after the final-content review. The test set was not edited.

`speakers.csv`, `crop_assignments.csv`, and `enrollment_subsets.csv` are byte-identical to the scored manifests. Their SHA-256 values are in both `final_content_clearance.json` and `results/inputs/release_provenance.json`. `utterances.csv` differs only in `audio_path`. The clearance file matches the portable copy. The provenance file also keeps the hash of the original absolute-path utterances.

The clearance check refuses to score if those four files change.

## Commands

Saved figures, no datasets and no weights:

```bash
uv sync --locked
uv run python scripts/render_paper.py --results results/paper
```

Preflight validates manifests, DEMAND and MUSAN hashes, checkpoint hashes, and audio bytes. It fits nothing.

```bash
uv run python -m speaker_id evaluate --config configs/final_protocol_v3_run.yaml --preflight
```

Scoring fits every back end and writes predictions under `results/final_run/`. Do not point it at `results/paper/`.

```bash
uv run python -m speaker_id evaluate --config configs/final_protocol_v3_run.yaml
uv run python -m speaker_id paper --config configs/final_protocol_v3_paper.yaml
```

The paper command reads the new predictions and writes the RBF-minus-linear intervals plus the centroid point differences. The centroid intervals in `per_condition_results.csv` are recomputed by `scripts/render_paper.py` from `speaker_counts.csv.gz`. Both interval families use 10,000 speaker draws, seed 0, and the 5th and 95th percentiles. Column definitions and the manuscript cross-checks are in [results/README.md](../results/README.md).

## Timing

The recorded run used Python 3.11.14 on macOS 15.5, arm64, with the package versions in `results/inputs/environment.json` (PyTorch 2.15.0, scikit-learn 1.9.1). Fit and prediction times in `backend_timing.csv` are from that machine. Another machine will report different seconds. The accuracy tables do not depend on that timing.
