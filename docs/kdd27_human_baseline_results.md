# Matched human-annotation baseline comparison

All neural methods exclude human-annotated FOV 0 from training, checkpoint selection and calibration. The three added baselines also select hyperparameters using only the remaining validation FOVs. All methods score exactly the same 137 NIH/3T3 and 214 U-2 OS cell–gene pairs; human inputs are identical.

| Macro-F1 (%) | NIH/3T3 | U-2 OS |
| --- | ---: | ---: |
| GPSNet | 41.30 ± 5.40 | 38.80 ± 3.28 |
| Set Transformer | 37.83 ± 0.69 | 28.41 ± 1.70 |
| PTv3 | **46.91 ± 5.75** | 39.05 ± 2.49 |
| PointFISH adaptation | 28.95 ± 1.33 | 24.93 ± 0.81 |
| Gene prior | 37.08 | 30.26 |
| Stored references | 38.11 | **39.31** |

Neural values are three-seed means ± sample SD (42, 137, 2026). Other comparators are deterministic. Stored references are scored released labels, not a Bento rerun. Human annotations are limited and come from the existing cohorts.

## Baseline selection

Three settings × three seeds per method/dataset gives 54 candidate fits and 18 selected human evaluations. Epoch budgets are 10 for NIH/3T3 and 5 for U-2 OS. One setting minimizes three-seed mean validation BCE. Class thresholds are fitted per seed on the same FOV-excluded validation split and frozen before human evaluation.

| Dataset | Method | Setting | Mean validation BCE |
| --- | --- | --- | ---: |
| NIH3T3 | Set Transformer | learning rate = 3e-05 | 0.483955 |
| NIH3T3 | PTv3 | voxel size = 0.1 | **0.357701** |
| NIH3T3 | PointFISH adaptation | learning rate = 0.0001 | 0.534259 |
| U2OS | Set Transformer | learning rate = 3e-05 | 0.426405 |
| U2OS | PTv3 | voxel size = 0.1 | **0.262498** |
| U2OS | PointFISH adaptation | learning rate = 0.0001 | 0.517799 |

Searches: Set Transformer learning rates {1e-5, 3e-5, 1e-4}; PTv3 voxel sizes {0.01, 0.1, 3.0}; PointFISH learning rates {1e-5, 1e-4, 1e-3}. GPSNet reuses its six existing FOV-excluded fits. Historical architecture and other settings are inherited; this is a supplementary evaluation, not independent-cohort validation.

Bold in the selection table marks the lowest validation BCE per dataset. All 54 fits completed successfully (array 24946); validation selection (24966), all 18 human evaluations (array 24967) and the final metric/pair audit (24968) completed successfully. Selected learning rates are 3e-5 for Set Transformer and 1e-4 for PointFISH; PTv3 uses voxel size 0.1 on both datasets.

Artifacts: protocol (`outputs/rebuttal/manual_baselines/protocol.json`), selection (`outputs/rebuttal/manual_baselines/selection.json`), summary (`outputs/rebuttal/manual_baselines/summary.json`), [script](../scripts/rebuttal_human_baselines.py).

The final verification confirms all 54 candidate fits, 18 human evaluations and the source hashes recorded for those runs.
