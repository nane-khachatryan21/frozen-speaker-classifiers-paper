# Is a Trained Back-End Needed?

Cosine centroid versus logistic regression and SVMs for closed-set speaker identification with frozen embeddings.

Nane Khachatryan and Sachin Kumar

The experiment asks whether a trained classifier improves on a cosine centroid when the speaker embedding is held fixed. Enrollment uses 2, 5, 10, or 20 crops of original audio from each of 160 speakers. The same speakers are scored on original audio and on speech mixed with noise. The encoders are `yangwang825/ecapa-tdnn-vox2` and `Jenthe/ECAPA2`.

## Regenerate the paper outputs

From this directory, with [uv](https://docs.astral.sh/uv/) installed:

```bash
uv python install 3.11
uv sync --locked
uv run python scripts/render_paper.py --results results/paper --output results/reproduced
```

This reads the saved tables and `results/paper/speaker_counts.csv.gz`. It does not read audio, checkpoints, or per-clip predictions. It writes:

- `results/reproduced/table1.tex`
- `results/reproduced/table2.tex`
- `results/reproduced/table3.tex`
- `results/reproduced/fig1_centroid_compact.pdf`
- `results/reproduced/fig2_equivalence.pdf`
- `results/reproduced/fig3_geometry.pdf`
- `results/reproduced/cosine_histograms_supplementary.png`
- `results/reproduced/checks.json`

`cosine_histograms_supplementary.png` is not a manuscript figure. Column definitions, rounding, and the timing records are in [results/README.md](results/README.md).

## Rerun scoring from audio

The datasets, checkpoint revisions, and commands are in [docs/reproduce.md](docs/reproduce.md). In short, after the files are available:

```bash
export VOX1_AUDIO_ROOT="/path/to/voxceleb1/wav"
export NOISE_ROOT="/path/to/demand"
uv run python -m speaker_id evaluate --config configs/final_protocol_v3_run.yaml --preflight
uv run python -m speaker_id evaluate --config configs/final_protocol_v3_run.yaml
uv run python -m speaker_id paper --config configs/final_protocol_v3_paper.yaml
uv run python scripts/render_paper.py --results results/final_run/paper --output results/final_run/reproduced --embedding-timing results/final_run/embedding_timing.csv
```

`--preflight` checks inputs and stops before fitting. The evaluate command scores. `speaker-id paper` writes tables and `speaker_counts.csv.gz` from the predictions in `results/final_run/predictions`. The last command reads that new directory only.

## Layout

| Path | Contents |
| --- | --- |
| `src/speaker_id/` | Scoring and reporting package |
| `configs/final_protocol_v3_run.yaml` | Final scoring configuration |
| `configs/final_protocol_v3_paper.yaml` | Reporting configuration for a new scoring run |
| `manifests/final_content_v1/` | Speaker IDs, recording roles, and seeded enrollment lists |
| `results/paper/` | Saved tables and speaker counts |
| `results/inputs/` | Frozen settings, checkpoints, noise pools, and embedding times |
| `docs/reproduce.md` | Dataset terms and the full scoring procedure |
