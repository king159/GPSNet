# Rebuttal results

Core training and evaluation complete: **57/57**. All planned core rows are complete.

All reported thresholds are fitted on validation predictions. SD is over training seeds. These scores measure agreement with computational references. NIH3T3/U2OS are conditional on finite-reference, pattern-positive input curation; they are not an unfiltered raw-input evaluation or independent biological validation.

## NIH3T3

| Method | Completed | Macro-F1 (%) | AUROC (%) | Binary accuracy (%) |
| --- | --- | --- | --- | --- |
| Gene-only prior | 1/1 | 53.06 | 73.87 | 67.12 |
| Gene + abundance | 3/3 | 53.97 ± 0.15 | 76.07 ± 0.19 | 68.84 ± 0.69 |
| Retrained spatial shuffle | 3/3 | 54.56 ± 1.45 | 77.80 ± 1.83 | 69.88 ± 4.21 |
| GPSNet | 3/3 | 71.03 ± 1.36 | 90.49 ± 0.82 | 84.19 ± 0.79 |
| Set Transformer / PTv3 | 3/3 | 50.38 ± 3.43 | 73.37 ± 0.84 | 66.64 ± 1.58 |
| Matched full attention | 3/3 | 67.17 ± 0.09 | 88.41 ± 0.39 | 82.09 ± 0.79 |
| PointFISH 2D RNA-only | 3/3 | 41.55 ± 0.23 | 62.14 ± 0.29 | 51.96 ± 2.46 |

## U2OS

| Method | Completed | Macro-F1 (%) | AUROC (%) | Binary accuracy (%) |
| --- | --- | --- | --- | --- |
| Gene-only prior | 1/1 | 53.97 | 79.36 | 70.77 |
| Gene + abundance | 3/3 | 55.14 ± 0.22 | 80.65 ± 0.12 | 73.96 ± 0.78 |
| Retrained spatial shuffle | 3/3 | 54.74 ± 0.14 | 79.83 ± 0.21 | 75.40 ± 1.51 |
| GPSNet | 3/3 | 72.87 ± 0.71 | 92.43 ± 0.33 | 87.26 ± 0.75 |
| Set Transformer / PTv3 | 3/3 | 73.39 ± 0.59 | 92.25 ± 0.21 | 87.76 ± 0.24 |
| Matched full attention | 3/3 | 66.75 ± 0.48 | 88.59 ± 0.37 | 82.59 ± 0.19 |
| GPSNet + boundaries | 3/3 | 78.11 ± 0.39 | 95.09 ± 0.19 | 89.94 ± 0.31 |
| PointFISH 2D RNA-only | 3/3 | 43.58 ± 0.30 | 64.81 ± 0.95 | 55.53 ± 1.02 |

## Lung

| Method | Completed | Macro-F1 (%) | AUROC (%) | Binary accuracy (%) |
| --- | --- | --- | --- | --- |
| Gene-only prior | 1/1 | 56.96 | 61.74 | 63.46 |
| Gene + abundance | 3/3 | 59.96 ± 0.06 | 67.88 ± 0.11 | 68.16 ± 0.30 |
| Retrained spatial shuffle | 3/3 | 61.37 ± 0.16 | 72.07 ± 0.17 | 70.11 ± 0.11 |
| GPSNet | 3/3 | 68.28 ± 1.26 | 83.37 ± 1.34 | 77.95 ± 0.96 |
| Set Transformer / PTv3 | 3/3 | 67.25 ± 0.30 | 82.13 ± 0.37 | 77.27 ± 0.18 |
| Matched full attention | 3/3 | 68.87 ± 0.21 | 84.11 ± 0.23 | 78.57 ± 0.37 |
| PointFISH 2D RNA-only | 3/3 | 60.76 ± 0.01 | 70.28 ± 0.02 | 70.55 ± 0.15 |

## Paired macro-F1 differences

Positive differences favor GPSNet. Confidence intervals resample paired seeds, FOVs and cells. They are limited by the small number of test FOVs.

| Dataset | Comparator | Difference (pp) | Clustered 95% interval (pp) | Test FOVs |
| --- | --- | --- | --- | --- |
| NIH3T3 | Gene-only prior | +17.96 | [+11.45, +21.04] | 2 |
| NIH3T3 | Gene + abundance | +17.06 | [+11.69, +20.31] | 2 |
| NIH3T3 | Retrained spatial shuffle | +16.47 | [+12.60, +19.59] | 2 |
| NIH3T3 | Set Transformer / PTv3 | +20.65 | [+15.22, +26.02] | 2 |
| NIH3T3 | Matched full attention | +3.86 | [+0.69, +8.84] | 2 |
| NIH3T3 | PointFISH 2D RNA-only | +29.48 | [+24.13, +31.98] | 2 |
| U2OS | Gene-only prior | +18.90 | [+16.36, +21.10] | 7 |
| U2OS | Gene + abundance | +17.73 | [+15.55, +19.84] | 7 |
| U2OS | Retrained spatial shuffle | +18.13 | [+16.10, +20.16] | 7 |
| U2OS | Set Transformer / PTv3 | -0.52 | [-2.62, +1.43] | 7 |
| U2OS | Matched full attention | +6.11 | [+4.53, +7.69] | 7 |
| U2OS | GPSNet + boundaries | -5.24 | [-6.96, -3.65] | 7 |
| U2OS | PointFISH 2D RNA-only | +29.28 | [+26.80, +31.44] | 7 |
| Lung | Gene-only prior | +11.32 | [+4.99, +14.96] | 3 |
| Lung | Gene + abundance | +8.32 | [+2.86, +11.73] | 3 |
| Lung | Retrained spatial shuffle | +6.91 | [+3.41, +9.08] | 3 |
| Lung | Set Transformer / PTv3 | +1.03 | [-0.35, +2.23] | 3 |
| Lung | Matched full attention | -0.59 | [-1.74, +0.22] | 3 |
| Lung | PointFISH 2D RNA-only | +7.52 | [+0.41, +11.77] | 3 |

## Additional analyses

- Full-model complexity: {'cases': 36, 'complete': 36, 'oom': 0}. Detailed measurements and figures: outputs/rebuttal/summary/complexity.csv and complexity.pdf.
- Query/attention analyses completed: 9/9. Every selected attention example, including failures, is retained. See [kdd27_rebuttal_interpretation.md](kdd27_rebuttal_interpretation.md).
- Public-human-consensus follow-up: 6/6 fresh fits complete. See [kdd27_manual_annotation_results.md](kdd27_manual_annotation_results.md). This is a same-cohort, single-FOV assessment, not new-cohort or wet-lab validation.
- Total completed neural fits: 108 (57 selected core + 36 extra baseline candidates + 6 human-label follow-ups + 9 strict Lung gene-holdout fits), excluding discarded attempts.
- External validation audit: [kdd27_external_validation_audit.md](kdd27_external_validation_audit.md).
- Frozen protocol and disclosed baseline fixes: [kdd27_rebuttal_run_protocol.md](kdd27_rebuttal_run_protocol.md).

## Strict Lung gene holdout

All nine fresh fits and the training-global prior passed the completed audit. The 192 held-out genes are excluded from new training and validation RNAs/labels; identity rows stay initialized and frozen. GPSNet obtains **66.42 ± 0.20%** macro-F1, versus **57.75 ± 0.48%** for retrained shuffle, **58.84 ± 0.17%** for the RNA-only PointFISH adaptation and **54.47%** for the global prior. See [the full held-out report](kdd27_heldout_gene_results.md) for paired intervals and protocol details. This is one gene partition within the existing platform, not independent-panel or biological validation.
