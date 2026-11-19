# Public human consensus results

This is separate from the computational-reference benchmark. All human examples are from source FOV 0. Six fresh GPSNet fits exclude that FOV from both training and model/threshold selection. Test clouds use all available vocabulary-matched RNA, without positive-label filtering.

| Dataset | Pairs / cells / FOVs | GPSNet macro-F1 (%) | Gene-only prior (%) | Original computational reference (%) |
| --- | --- | --- | --- | --- |
| NIH3T3 | 137 / 14 / 1 | 41.30 ± 5.40 | 37.08 | 38.11 |
| U2OS | 214 / 15 / 1 | 38.80 ± 3.28 | 30.26 | 39.31 |

The GPSNet spread is sample SD across seeds 42, 137 and 2026. Both comparators are deterministic. The reference column scores released target labels, not a rerun of the official Bento classifier. All methods are evaluated on identical eligible human pairs. No human labels fit thresholds.

## Paired differences

| Dataset | Comparator | GPSNet difference (pp) | Descriptive 95% cell/seed interval (pp) |
| --- | --- | --- | --- |
| NIH3T3 | gene_prior | +4.22 | [-7.05, +11.82] |
| NIH3T3 | bento_reference | +3.19 | [-5.86, +13.65] |
| U2OS | gene_prior | +8.54 | [+1.60, +15.20] |
| U2OS | bento_reference | -0.51 | [-7.84, +7.48] |

Intervals use 2,000 paired seed/cell resamples, retaining all genes within a cell. Only one FOV exists per platform, so these intervals cannot establish new-FOV or new-cohort generalization.

## Class support and per-class F1

| Dataset | Class | Human positives | GPSNet F1 (%) | Gene prior F1 (%) | Computational reference F1 (%) |
| --- | --- | --- | --- | --- | --- |
| NIH3T3 | cell_edge | 9 | 19.32 | 16.47 | 34.78 |
| NIH3T3 | cytoplasmic | 105 | 47.12 | 78.00 | 35.38 |
| NIH3T3 | nuclear | 5 | 52.87 | 34.48 | 50.00 |
| NIH3T3 | nuclear_edge | 17 | 45.88 | 19.35 | 32.26 |
| U2OS | cell_edge | 10 | 27.46 | 13.51 | 14.29 |
| U2OS | cytoplasmic | 30 | 27.87 | 28.37 | 27.27 |
| U2OS | nuclear | 34 | 53.58 | 44.63 | 62.34 |
| U2OS | nuclear_edge | 39 | 46.30 | 34.55 | 53.33 |

## Human none-pattern cases

Human 'none' targets map to four zeros and remain in evaluation. They are not a fifth class in macro-F1.

| Dataset | Human none pairs | Correctly predicting all four zeros (%), by GPSNet seed |
| --- | --- | --- |
| NIH3T3 | 4 | 0.00 / 0.00 / 0.00 |
| U2OS | 113 | 2.65 / 0.88 / 1.77 |

## Interpretation

Training and calibration still use benchmark-curated inputs; human-test inputs are unfiltered within vocabulary. The study therefore changes both annotation source and input distribution. Historical architecture/settings are inherited. The data are from the same source cohorts and annotators in the Bento study, not a new biological experiment or independent laboratory validation. Rare classes have very few positives; all failures and exclusions are retained.

Protocol and source matching: [kdd27_manual_annotation_protocol.md](kdd27_manual_annotation_protocol.md). Raw per-pair predictions, source hashes and separate models are under outputs/rebuttal/manual_validation/.
