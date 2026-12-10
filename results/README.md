# Saved final results

These files are the paper tables. They contain no raw audio, noise, model weights, embedding caches, or per-clip predictions.

`scripts/render_paper.py` rebuilds `per_condition_results.csv` from the component tables and checks it against the file shipped here. Figure meanings are in the [root README](../README.md).

## Files

| File | Role |
| --- | --- |
| `paper/per_condition_results.csv` | One row per classifier and condition. 512 rows, 128 conditions, four classifiers. |
| `paper/accuracy.csv` | Top-1 accuracy and macro-F1 averaged over enrollment selections and noise assignments. |
| `paper/equivalence.csv` | RBF minus linear SVM, one row per condition. |
| `paper/centroid_contrasts.csv` | Trained classifier minus cosine centroid. Point estimates from the archived analysis. |
| `paper/backend_timing.csv` | Mean back-end fit and prediction time, separate from embedding extraction. |
| `paper/cosine_histograms.csv` | Within- and between-speaker cosine counts in bins of width 0.02 from −1 to 1. |
| `paper/speaker_counts.csv.gz` | Per speaker, enrollment seed, and noise assignment: `n_correct` and `n_crops`. |
| `paper/rehearsal.json` | Bootstrap settings. `rehearsal` is false: the draw size is the 160 final speakers. |
| `inputs/frozen_settings.json` | Primary settings, selected on original development audio. |
| `inputs/frozen_settings_secondary.json` | Secondary settings, selected separately at 0, 10, and 20 dB. |
| `inputs/encoders.json` | Checkpoint revision and weight hash used in the paper. |
| `inputs/noise_pools.json` | DEMAND tuning and test environments and their content hashes. |
| `inputs/environment.json` | Package versions and machine recorded for the final run. |
| `inputs/release_provenance.json` | Archived file hashes and the portable-manifest hashes. |

## Columns and units

`accuracy` and `macro_f1` are fractions from 0 to 1. `centroid_accuracy_pp`, `accuracy_difference_pp`, `rbf_minus_linear_pp`, and the interval endpoints are percentage points. `accuracy_difference_pp` is the trained classifier minus the centroid. `centroid_difference_low_pp` and `centroid_difference_high_pp` are the 5th and 95th percentiles of that same difference. They are blank on the centroid row. `centroid_equivalent_within_1pp` is true only when both endpoints are strictly inside (−1, +1) percentage points. `rbf_minus_linear_pp` is RBF minus linear SVM and is repeated on every classifier row of that condition. `rbf_linear_equivalent_within_1pp` uses the same strict ±1 percentage point rule.

`fit_seconds` and `predict_seconds` are mean wall-clock seconds for one enrollment list and one test pass. The `_per_crop` columns divide those times by the number of enrollment crops or test crops. They do not include embedding extraction.

`n_correct` and `n_crops` count test crops. Original audio uses `noise_seed` −1 once per enrollment selection. Noisy conditions use noise seeds 0, 1, and 2. The same speech crop and noise segment are shared across SNRs; only the gain changes.

Cosine histogram `fraction` is the bin count divided by the number of pairs in that encoder, noise pool, SNR, and relation.

## Centroid intervals

`accuracy_difference_pp` and its interval use one paired speaker bootstrap per condition. Each draw samples 160 speakers with replacement, keeps every crop of a sampled speaker with its draw multiplicity, and averages enrollment lists and noise assignments before subtracting the centroid accuracy. There are 10,000 draws, the generator seed is 0, and both classifiers in a contrast use those same draws. Percentiles are taken before rounding.

Across the 128 conditions, logistic regression, the linear SVM, and the RBF SVM have 90, 72, and 80 intervals strictly inside ±1 percentage point. The intervals lie entirely below zero in 49, 76, and 61 conditions, and entirely below −1 percentage point in 5, 15, and 7 conditions.

For ECAPA-TDNN, 20 enrollment crops, original-audio settings, and held-out DEMAND at 0 dB, RBF minus centroid is −0.533 percentage points. The paired 90% interval is −0.931 to −0.106, which rounds to −0.53 (−0.93 to −0.11).

Figure 1 uses both encoders, budgets 2, 5, 10, and 20, original audio, and full-pool DEMAND at 0 dB, with settings selected on original audio (`primary_familiar_demand`). That is 16 conditions and 48 trained-classifier intervals. `centroid_forest_all_conditions.png` repeats the interval for every condition.

The archived `speaker-id paper` command writes the centroid point difference only. `scripts/render_paper.py` recomputes both interval families from `speaker_counts.csv.gz`.
