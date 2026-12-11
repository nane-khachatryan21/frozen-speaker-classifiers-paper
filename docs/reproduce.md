# Reproduce the experiment

The saved-result command is in the [root README](../README.md). This page is for obtaining the data and scoring again.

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

The final command loads those revisions and checks the weight hashes in `results/inputs/encoders.json`.

## Commands

Saved tables and figures:

```bash
uv sync --locked
uv run python scripts/render_paper.py --results results/paper --output results/reproduced
```

Preflight validates manifests, DEMAND and MUSAN hashes, checkpoint hashes, and audio bytes. It fits nothing.

```bash
export VOX1_AUDIO_ROOT="/path/to/voxceleb1/wav"
export NOISE_ROOT="/path/to/demand"
uv run python -m speaker_id evaluate --config configs/final_protocol_v3_run.yaml --preflight
```

Scoring writes predictions, metrics, cosine pairs, and `embedding_timing.csv` under `results/final_run/`. Reporting then builds speaker counts from those predictions. The renderer must be pointed at that new paper directory. It does not read `results/paper/speaker_counts.csv.gz` unless that directory is the one named by `--results`.

```bash
uv run python -m speaker_id evaluate --config configs/final_protocol_v3_run.yaml
uv run python -m speaker_id paper --config configs/final_protocol_v3_paper.yaml
uv run python scripts/render_paper.py \
  --results results/final_run/paper \
  --output results/final_run/reproduced \
  --embedding-timing results/final_run/embedding_timing.csv
```

`speaker-id paper` writes `equivalence.csv`, centroid point contrasts, timing means, accuracy, cosine histograms, and `speaker_counts.csv.gz`. The paired centroid intervals are computed by `scripts/render_paper.py` from the speaker counts in `--results`.

## Split files

`manifests/final_content_v1/speakers.csv` lists the 40 development speakers, the 160 final speakers, and the unused speakers. `crop_assignments.csv` gives each crop a role. `enrollment_subsets.csv` is the seeded 20-crop enrollment list; budgets 2, 5, 10, and 20 are prefixes of that list. `enrollment_changes.csv` records enrollment crops removed after the final-content review.

`speakers.csv`, `crop_assignments.csv`, and `enrollment_subsets.csv` are byte-identical to the scored manifests. `utterances.csv` differs only in `audio_path`. Both the original and portable hashes are in `results/inputs/release_provenance.json`. The clearance file matches the portable copy and refuses to score if those four files change.

## Timing

The final run was done on a 14-inch MacBook Pro (2024) with an Apple M4 Pro, 12 CPU cores, and 24 GB unified memory, running macOS 15.5. Package versions are in `results/inputs/environment.json`. That file does not contain a thread count. The run command did not set `OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS`, `MKL_NUM_THREADS`, or `VECLIB_MAXIMUM_THREADS`, and the scoring code did not call `torch.set_num_threads`, `torch.set_num_interop_threads`, or threadpoolctl.

A later scoring run writes `runtime_threads` into its own `environment.json`, measured inside that process. It does not change `results/inputs/environment.json` or the published times. Embedding times are in `results/inputs/embedding_timing.csv`. Back-end times are in `results/paper/backend_timing.csv`. What those columns include is described in [results/README.md](../results/README.md).
