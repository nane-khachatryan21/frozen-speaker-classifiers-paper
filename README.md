# Is a Trained Back-End Needed?

Closed-set speaker identification on frozen embeddings. The experiment compares a cosine centroid with logistic regression, a linear SVM, and an RBF SVM. Enrollment is 2, 5, 10, or 20 crops of original audio. The test set is the same 160 speakers, heard clean and mixed with held-out noise.

Two frozen encoders are used: `yangwang825/ecapa-tdnn-vox2` and `Jenthe/ECAPA2`. A third self-supervised encoder was not included.

## What the final results show

The saved 160-speaker run has 128 conditions and four classifiers (512 rows). In 117 of the 128 conditions, the 90% paired speaker-bootstrap interval for RBF accuracy minus linear-SVM accuracy lies strictly inside ±1 percentage point. The largest difference is about +1.65 percentage points (ECAPA-TDNN, 20 enrollment crops, primary settings, held-out DEMAND at 0 dB); that interval lies above +1 percentage point.

Against the cosine centroid, the paired 90% intervals are strictly inside ±1 percentage point in 90 conditions for logistic regression, 72 for the linear SVM, and 80 for the RBF SVM. The counts, the worked example, and the column definitions are in [results/README.md](results/README.md).

## Quick start

From this directory, with [uv](https://docs.astral.sh/uv/) installed:

```bash
uv python install 3.11
uv sync --locked
uv run python scripts/render_paper.py --results results/paper
```

The command reads only the saved tables. It writes:

- `results/paper/figures/centroid_forest_figure1.png` — Figure 1, the 48 Table I centroid intervals
- `results/paper/figures/centroid_forest_all_conditions.png` — supplementary centroid intervals for all 128 conditions
- `results/paper/figures/rbf_minus_linear_forest.png` — RBF-minus-linear intervals
- `results/paper/figures/cosine_similarity_histograms.png` — within- and between-speaker cosines

A successful run prints `512` rows, `128` conditions, `117` RBF-minus-linear intervals inside ±1 percentage point, and centroid equivalence counts `90/72/80`.

## Folder map

| Path | Contents |
| --- | --- |
| `src/speaker_id/` | Scoring and reporting package |
| `configs/final_protocol_v3_run.yaml` | Final scoring configuration |
| `configs/final_protocol_v3_paper.yaml` | Reporting configuration for a fresh scoring run |
| `manifests/final_content_v1/` | Speaker IDs, recording roles, and seeded enrollment lists |
| `results/inputs/` | Frozen settings, checkpoint records, noise pools, and provenance |
| `results/paper/` | Tables used to regenerate the figures |
| `docs/reproduce.md` | How to obtain the datasets and run the experiment |

## Citation

The manuscript title is “Is a Trained Back-End Needed? Cosine Centroid versus Logistic Regression and SVMs for Closed-Set Speaker Identification with Frozen Embeddings.” Project notes name ESIC 2027 (IEEE conference format, UCSI University, Kuala Lumpur, 14–16 May 2027) as the intended venue. Author list, DOI, and page numbers are not in this repository.

## License

This repository does not yet have a code license. Choose one before publication. Dataset and checkpoint terms are separate and are listed in [docs/reproduce.md](docs/reproduce.md).
