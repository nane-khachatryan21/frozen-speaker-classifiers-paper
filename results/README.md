# Saved results

These files regenerate the manuscript tables and figures. They contain no raw audio, noise, model weights, or per-clip predictions. The reader command and its output paths are in the [root README](../README.md).

## Files

| File | Role |
| --- | --- |
| `paper/per_condition_results.csv` | 512 rows: 128 conditions and four classifiers. Reference for the interval endpoints. |
| `paper/accuracy.csv` | Top-1 accuracy and macro-F1. |
| `paper/equivalence.csv` | RBF minus linear SVM, with the paired 90% interval. |
| `paper/centroid_contrasts.csv` | Trained classifier minus cosine centroid. Point estimates. |
| `paper/backend_timing.csv` | Mean back-end fit and prediction time. |
| `paper/cosine_histograms.csv` | Within- and between-speaker cosine counts. |
| `paper/speaker_counts.csv.gz` | `n_correct` and `n_crops` by speaker, enrollment seed, and noise assignment. |
| `paper/rehearsal.json` | Bootstrap settings. The draw size is the 160 final speakers. |
| `inputs/embedding_timing.csv` | Embedding-extraction times from the final scoring run. |
| `inputs/frozen_settings.json` | Primary settings, selected on original development audio. |
| `inputs/frozen_settings_secondary.json` | Secondary settings, selected separately at 0, 10, and 20 dB. |
| `inputs/encoders.json` | Checkpoint revision and weight hash. |
| `inputs/noise_pools.json` | DEMAND tuning and test environments and their content hashes. |
| `inputs/environment.json` | Package versions recorded for the final run. |
| `inputs/release_provenance.json` | Archived manifest hashes and the portable-manifest hashes. |

## Columns and units

`accuracy` and `macro_f1` are fractions from 0 to 1. The manuscript tables print accuracy as a percentage rounded to two decimals. Rounding uses round-half-to-even on the full-precision value. In each Table I row, every classifier that ties for the highest rounded percentage is bold.

`accuracy_difference_pp` is the trained classifier minus the centroid, in percentage points. `centroid_difference_low_pp` and `centroid_difference_high_pp` are the 5th and 95th percentiles of that difference. They are blank on the centroid row. `centroid_equivalent_within_1pp` is true only when both endpoints are strictly inside (−1, +1). Wins, losses, and ties in Table II use the sign of the full-precision difference, before that rounding.

`rbf_minus_linear_pp` is RBF minus linear SVM and is repeated on every classifier row of that condition. Its equivalence flag uses the same strict ±1 percentage point rule.

`fit_seconds` and `predict_seconds` are mean wall-clock seconds. For a frozen back end, the fit timer covers L2 normalization and `fit` on one enrollment list. The prediction timer covers L2 normalization and `predict` on one test pass. Hyperparameter search is not inside either timer, and embedding extraction is not included. The means average the five enrollment seeds. Noisy conditions also average noise seeds 0, 1, and 2. `fit_seconds_per_crop` divides by 160 times the budget. `predict_seconds_per_crop` divides by the 2,801 test crops.

`n_correct` and `n_crops` count test crops. Original audio uses `noise_seed` −1. Noisy conditions use noise seeds 0, 1, and 2.

Cosine histogram `fraction` is the bin count divided by the number of pairs in that encoder, noise pool, SNR, and relation. Bins run from −1 to 1 in steps of 0.02. Same-speaker and different-speaker rows are normalized separately. The median bin is the first bin whose cumulative count reaches half of that relation’s pairs. `results/reproduced/cosine_median_bins.csv` records it for the four Figure 3 panels.

The `clean` rows of `inputs/embedding_timing.csv` are the original-audio extraction: 10,711 clips, 110.96655008400558 s for ECAPA-TDNN, and 7751.482372165992 s for ECAPA2. Those durations include loading, the two-second prefix, and the encoder forward pass. Both rows have zero cache hits. The timer starts before the first speaker and stops after the last.

## Figures

Figure 1 has four panels: ECAPA2 and ECAPA-TDNN, each on original audio and on full-pool DEMAND at 0 dB, using original-audio tuning. Each panel shows budgets 2, 5, 10, and 20 and the three trained-classifier intervals. The shaded band is ±1 percentage point.

Figure 2 has eight panels: the two encoders by the four budgets. Each panel lists the same 16 noise and tuning conditions. Intervals that are not strictly inside ±1 percentage point are orange. There are 11 orange intervals.

Figure 3 has the same four encoder and audio panels as Figure 1. The curves are separately normalized bin fractions. `cosine_histograms_supplementary.png` adds DEMAND at 20 dB and MUSAN at 0 dB and is not one of the three manuscript figures.

## Intervals

Both interval families resample 160 speakers with replacement, 10,000 times, at seed 0. A draw keeps every crop of a sampled speaker with its multiplicity, then averages enrollment lists and noise assignments. Contrasts in the same condition share the sampled speakers. Percentiles are taken before rounding.

The archived `speaker-id paper` output stored centroid contrasts as point estimates. Current `speaker-id paper` also writes `speaker_counts.csv.gz` from the predictions it reads. `scripts/render_paper.py` turns those counts into intervals.
