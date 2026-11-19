# Expanded human-annotation baseline comparison

Completed: all 54 candidate fits and 18 selected human evaluations passed verification. See [results](kdd27_human_baseline_results.md).

This follow-up compares Set Transformer, PTv3 and the RNA-only PointFISH adaptation on both NIH/3T3 and U-2 OS. GPSNet reuses its six completed FOV-excluded human-evaluation fits.

## Data and selection

- Use the same public human annotations: 137 cell–gene pairs in 14 NIH/3T3 cells and 214 pairs in 15 U-2 OS cells, all from source FOV 0.
- Exclude FOV 0 from every training, hyperparameter selection, checkpoint selection and threshold calibration step. The retained NIH/3T3 split has 135 training cells and 11 validation cells; U-2 OS has 819 training cells and 88 validation cells.
- Use the existing curated training/calibration inputs. Human-test cells retain all available vocabulary-matched RNA, exactly as in the GPSNet human experiment. Do not subsample molecules or remove difficult human pairs.
- Train all candidates from scratch. Never initialize from the main-benchmark checkpoints, which could have used FOV 0 for validation.
- Use human labels only for final scoring after configuration/checkpoint/threshold selection. Reuse neither old hyperparameter rankings that included FOV 0 nor human scores for selection.

## Candidate fits

| Method | Settings per dataset | Seeds | Epochs: NIH/3T3 / U-2 OS |
| --- | --- | --- | --- |
| Set Transformer | Learning rate {1e-5, 3e-5, 1e-4} | 42, 137, 2026 | 10 / 5 |
| PTv3 | Voxel size {0.01, 0.1, 3.0} | 42, 137, 2026 | 10 / 5 |
| PointFISH adaptation | Learning rate {1e-5, 1e-4, 1e-3} | 42, 137, 2026 | 10 / 5 |

Two datasets × three methods × three settings × three seeds gives **54 candidate fits**. For each method/dataset, select one setting by the lowest three-seed mean of best-checkpoint validation BCE. Checkpoints minimize that run's validation BCE across epochs. Class thresholds maximize validation F1 on the selected checkpoint's predictions, with the existing tie and decision rules.

The selected models yield **18 human evaluations**, reported as mean ± sample SD over three seeds. Other architecture, optimizer and scheduler settings follow the existing rebuttal pipeline and are recorded per run. All three baselines use coordinates and gene IDs in their existing RNA-only adaptations. PointFISH uses gene IDs for grouping without learned identity embeddings. PTv3 uses its existing FP32 evaluation path.

The comparison is supplementary and uses the same source cohorts, not an independent biological cohort. Neither the small human sample nor these inherited architecture choices support a broad biological-superiority claim.

## Execution and audit

Only the existing `.venv-rebuttal` environment is used, with all execution on compute nodes. GPU tasks request one GPU each and release it on completion. Training omits redundant recovery snapshots while retaining validation-selected checkpoints and complete selection records.

Before scoring, verify FOV exclusion, complete epoch histories, validation-minimum checkpoint selection and thresholds reconstructed from saved validation predictions. After scoring, compare cell IDs, gene IDs and human target arrays exactly against the existing GPSNet evaluation, recompute metrics, and record checkpoint/input/selection hashes. Human reference comparators retain the same pair set; the stored-reference column is not a rerun of Bento.

The [driver](../scripts/rebuttal_human_baselines.py) saves the run protocol and results under `outputs/rebuttal/manual_baselines/`. See the [reproduction commands](reproduction.md#human-consensus-evaluation) and the [results report](kdd27_human_baseline_results.md).
