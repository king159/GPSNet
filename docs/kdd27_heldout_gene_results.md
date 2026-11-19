# Lung held-out-gene results

Strict same-platform cold-start evaluation: 768 seen genes, 192 held-out genes; three training seeds and one fixed gene partition.
Held-out RNAs and labels are absent from training and validation; their embedding/query rows retain seeded initialization. Checkpoints and class thresholds use seen-gene validation only.
Test: 192 held-out genes, 291,410 present pairs, 10,825 cells, 3 source FOVs.

| Method | Held-out macro-F1 (%) | Held-out AUROC (%) | Held-out binary accuracy (%) | Seen-gene macro-F1 (%) |
| --- | ---: | ---: | ---: | ---: |
| GPSNet | 66.42 ± 0.20 | 82.55 ± 0.27 | 78.17 ± 0.06 | 68.47 ± 0.18 |
| Retrained spatial shuffle | 57.75 ± 0.48 | 68.66 ± 0.17 | 70.11 ± 0.67 | 61.57 ± 0.10 |
| PointFISH (2D RNA-only) | 58.84 ± 0.17 | 69.12 ± 0.30 | 70.29 ± 0.23 | 61.12 ± 0.15 |
| Global class prior | 54.47 | 50.00 | 40.48 | 55.60 |

| Paired difference | Macro-F1 difference (pp) | Descriptive 95% interval |
| --- | ---: | --- |
| GPSNet − Retrained spatial shuffle | +8.67 | [+4.84, +11.17] |
| GPSNet − PointFISH (2D RNA-only) | +7.58 | [+0.57, +11.58] |
| GPSNet − Global class prior | +11.95 | [+4.10, +16.16] |

Intervals resample paired training seeds, FOVs and cells, conditional on one fixed gene partition and only three test FOVs. These results do not establish independent-panel, cross-platform or biological generalization. Inherited configurations were fixed before this follow-up; this is an explicitly post-benchmark diagnostic.

All nine neural fits and the global-prior artifact passed input/label exclusion, saved prediction, validation threshold, checkpoint-selection and frozen-parameter checks.
