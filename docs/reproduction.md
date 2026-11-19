# Reproduce GPSBench results

Set up the environment and prepare the benchmark cache from the repository root. Use CUDA for neural training and timing. [Environment setup and prepared data](../README.md#reproduction)

## Regenerate benchmark inputs

Use a fresh checkout to download the pinned upstream files and reproduce the
per-cell Parquet inputs, original field-of-view splits, and Lung staging files.
The upstream snapshot is about 26 GB.

```bash
python scripts/download_hf_dataset.py --output data/st-data-distil
python scripts/prepare_hf_dataset.py --raw-root data/st-data-distil --output kongzhuan
python scripts/prepare_rebuttal_cache.py
```

Pass `--datasets NIH3T3`, `--datasets U2OS`, or `--datasets Lung` to the
preparation and cache scripts to process one dataset. The human-consensus
protocol uses the upstream files, and strict gene holdout uses the Lung staging
files produced by this path.

## Computational-reference benchmark

The table gives runner options for the settings used in the corrected benchmark. Run each row for seeds `42`, `137` and `2026` on its listed datasets. Omit `--output` to use the default `outputs/rebuttal/runs/<dataset>/<variant>/seed<seed>` layout referenced by the follow-up scripts.

| Method | Datasets | Options for `python -m src.rebuttal.runner --dataset DATASET --seed SEED` |
| --- | --- | --- |
| GPSNet | All three | `--variant gpsnet --attention-backend dense` |
| Retrained spatial shuffle | All three | `--variant shuffle --attention-backend dense` |
| Matched full attention | All three | `--variant full_attention --attention-backend dense` |
| Gene + abundance | All three | `--variant abundance` |
| PointFISH adaptation | All three | `--variant pointfish --lr 0.0001` |
| Set Transformer | NIH3T3 | `--variant baseline --lr 0.00003` |
| PTv3 | U2OS, Lung | `--variant baseline --grid-size 0.1` |
| GPSNet with boundary geometry | U2OS | `--variant boundary --attention-backend dense` |

The original exploratory ablation settings are recorded in `configs/train/*/ablation/`. The benchmark runner reads baseline model and optimizer settings from those files and uses the prepared field-of-view splits.

Run `python scripts/rebuttal_gene_prior.py` to fit and score the deterministic gene-only prior. For fresh comparator selection, train the grids in the execution protocol with `--validation-only` and compare the mean `validation_bce` in `validation_result.json` across seeds. Run the winner again with the same output directories and training options, omitting `--validation-only`, to reuse the recovery checkpoints and score the test split. [Candidate grids and split protocol](kdd27_rebuttal_run_protocol.md).

## Strict Lung gene holdout

Use the raw-source Lung preparation path to create both the benchmark cache and the Lung staging files. Build a fixed partition and seen-gene-only inputs before training the three methods.

```bash
python scripts/prepare_rebuttal_heldout.py
for variant in gpsnet shuffle pointfish; do
  for seed in 42 137 2026; do
    python -m src.rebuttal.heldout_runner --variant "$variant" --seed "$seed" \
      --attention-backend dense --no-recovery-checkpoint
  done
done
python scripts/rebuttal_heldout_prior.py
python scripts/summarize_rebuttal_heldout.py
```

The summary script writes local evaluation artifacts and updates the held-out report. [Partition and evaluation details](kdd27_heldout_gene_plan.md).

## Human-consensus evaluation

The preparation script uses the pinned Bento annotation files and the upstream `st-data-distil` NIH3T3 and U2OS snapshots. Download the original annotation files into the directory expected by the script.

```bash
annotations=outputs/rebuttal/external_validation_search/bento_manual
bento_revision=644d0260a0dd499094dfcfe8ae6d46621ed3fe0e
mkdir -p "$annotations"
for file in consensus_labels_600.csv merfish_annot_gold.h5ad seqfish_annot_gold.h5ad; do
  curl --fail --location --output "$annotations/$file" \
    "https://raw.githubusercontent.com/ckmah/bento-manuscript/$bento_revision/data/multilabel_annotations/$file"
done
python scripts/prepare_rebuttal_manual.py
for dataset in NIH3T3 U2OS; do
  for seed in 42 137 2026; do
    python scripts/rebuttal_manual_validation.py --dataset "$dataset" --seed "$seed" --attention-backend dense
  done
done
```

Run the expanded baselines with these commands. Candidate training indices are independent, as are the six final evaluation indices after selection.

```bash
python scripts/rebuttal_human_baselines.py prepare
for index in $(seq 0 53); do
  python scripts/rebuttal_human_baselines.py train --index "$index"
done
python scripts/rebuttal_human_baselines.py select
for index in $(seq 0 5); do
  python scripts/rebuttal_human_baselines.py evaluate --index "$index"
done
python scripts/rebuttal_human_baselines.py summarize
```

[Annotation eligibility and FOV exclusion](kdd27_manual_annotation_protocol.md) · [Matched baseline settings](kdd27_human_baseline_protocol.md)

## Largest-cell timing

Prepare all nine dataset splits and save the core GPSNet checkpoints using the default output layout. On a CUDA GPU, measure matched encoder and decoder backends with one checkpoint and the same input, selected by the highest RNA count across those splits.

```bash
python scripts/rebuttal_largest_cell.py --modes sparse full --cross-backends dense grouped
```

Timing depends on the GPU, precision, and whether neighborhood indices are cached. [Measurement protocol and numerical comparisons](kdd27_grouped_cross_attention.md).
