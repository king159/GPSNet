# Grouped gene cross-attention optimization

Completed on 2026-10-07 using the existing `.venv-rebuttal` environment on compute nodes. The final largest-cell benchmark is Slurm job 21557; the three complete-test-set regression evaluations are job array 21559.

On GPSBench's largest processed cell, replacing the decoder's masked cross-attention with a grouped Triton implementation reduces full-model forward time from **139.72 to 91.22 ms (1.53×)** with the same sparse KNN encoder. Training steps decrease from **701.51 to 467.55 ms (1.50×)**, and inference peak allocated memory decreases from **1.901 to 1.633 GB (14.1%)**. These measurements use precomputed neighbors.

## Implementation and scope

The existing decoder mask permits each gene query to attend only to molecules of that gene. The new implementation evaluates those same query–RNA pairs directly, without constructing a dense G×L decoder mask. It preserves the model's joint multi-gene encoder, learned projections, gene-query self-attention, output vocabulary and checkpoint parameter names/shapes.

- A shared grouping of RNAs by batch and gene is built once per model forward and reused across decoder layers.
- The custom forward kernel streams each gene's molecules with FP32 online softmax. Absent genes produce zero cross-attention output.
- Custom backward kernels compute query gradients per gene and key/value gradients per RNA. Each RNA belongs to one query, so key/value gradients need no atomics.
- CPU, FP64 and nonzero attention-dropout cases use the reference SDPA implementation.

At fixed hidden width, the grouped cross-attention computation visits at most L valid gene–RNA pairs, instead of evaluating a dense G×L grid. The full model still includes encoder O(LK) attention, decoder O(G²) gene-query self-attention, projections, feed-forward layers and grouping/sorting costs. The complete model is therefore not described by O(L) alone. On the largest cell, L=29,721 and G=3,721; the full vocabulary remains in the decoder even though only 1,764 genes are present.

The encoder's KNN neighborhood and the decoder's gene grouping serve different purposes. KNN retains a biologically motivated spatial-locality bias and reduces encoder attention work; gene grouping exploits the decoder's existing gene-specific mask. Neither optimization changes the allowed attention edges of its corresponding reference operation.

### Automatic selection

`cross_attention_backend` accepts `auto` (default), `grouped` and `dense`. In automatic mode, supported CUDA inputs use the grouped kernel when the per-cell padded length times vocabulary size, G×L, is at least **8,000,000**, Triton is available, and training attention dropout is zero. Smaller inputs keep SDPA because grouping and kernel-launch overhead can offset the arithmetic reduction. The threshold is a conservative timing-based heuristic, not a universally optimal crossover; it uses no labels or prediction scores.

The threshold can be changed through `grouped_cross_attention_min_pairs`. The explicit backend options support matched comparisons and debugging. Checkpoints load strictly without conversion.

## Largest-cell comparison

Selection uses the maximum processed input RNA count across **101,347 cells** from all three datasets and all original train/validation/test splits. The selected cell is NIH/3T3 **3-10**, training split, FOV 10, with **29,721 RNAs**; no molecules are subsampled.

All four cases use the same existing validation-selected seed-42 checkpoint, an A100-SXM4-80GB, BF16 autocast with FP32 weights, batch one, K=256, width 768, 12 heads, six encoder layers and six decoder layers. Full attention is an encoder timing control using those same weights, not a separately trained accuracy comparison. The grouped decoder is selected by `auto` for this input.

Forward times are medians of 30 synchronized CUDA-event repetitions after 10 warmups, with inputs resident on GPU. Training times include forward, BCE on present genes, backward and AdamW with activation checkpointing, using 3 warmups and 10 repetitions on disposable model copies. The source checkpoint is unchanged. Memory is peak allocated memory in decimal GB. **Bold** marks the lowest value per metric.

| Encoder | Decoder | Full forward (ms) | Training step (ms) | Inference peak (GB) | Training peak (GB) |
| --- | --- | ---: | ---: | ---: | ---: |
| Full attention | Original masked SDPA | 193.78 | 899.38 | 1.865 | **4.740** |
| Sparse KNN | Original masked SDPA | 139.72 | 701.51 | 1.901 | 4.805 |
| Full attention | Grouped | 146.91 | 667.10 | **1.601** | 4.753 |
| Sparse KNN | Grouped | **91.22** | **467.55** | 1.633 | 4.814 |

With the sparse encoder fixed, decoder-region time falls from **63.20 to 15.82 ms**, approximately 4× faster. The resulting complete-model gains are **1.53× forward** and **1.50× training**. Training peak memory does not decrease in this comparison.

With the grouped decoder fixed, sparse KNN gives **1.61× forward** and **1.43× training** speedups over full encoder attention. Sparse inference peak memory remains **1.96% higher** than matched full attention because the explicit neighbor graph has a storage cost. Full attention uses an optimized implementation that avoids retaining a dense L×L score matrix.

Combining both optimizations gives **2.12× forward** and **1.92× training** speedups relative to full encoder attention with the original decoder. This combined gain must not be attributed solely to KNN.

### Graph construction and input transfer

| Encoder | Decoder | Cached inputs, transfer + forward (ms) | Online CPU KNN, transfer + forward (ms) |
| --- | --- | ---: | ---: |
| Full attention | Original masked SDPA | 195.00 | 195.14 |
| Sparse KNN | Original masked SDPA | 142.64 | 1,282.58 |
| Full attention | Grouped | 147.09 | **147.10** |
| Sparse KNN | Grouped | **94.21** | 1,237.06 |

Full-attention rows need no KNN construction. Exact single-threaded CPU KNN construction takes **1,139.53 ms** on this cell, and rebuilt neighbors match the cached graph. With cached inputs and transfer included, sparse versus full attention with the same grouped decoder is **1.56× faster**. Rebuilding KNN online removes that advantage in this CPU pipeline. All timings exclude disk I/O, normalization, checkpoint loading and kernel compilation; compilation is outside the warm measurement window.

## Typical-cell checks

Real cells near each dataset's median test RNA count were also measured, using the sparse encoder and the same 10-warmup/30-repeat procedure. Lung additionally uses a batch of 16 real cells with 279 RNAs each. **Bold** marks the lower time within each row; equal rounded values are both bold.

| Dataset | Batch | RNAs per cell | Original decoder: full forward (ms) | Default auto: full forward (ms) | Auto decoder |
| --- | ---: | ---: | ---: | ---: | --- |
| NIH/3T3 | 1 | 15,460 | 77.12 | **52.49** | Grouped |
| U-2 OS | 1 | 9,306 | **31.15** | **31.15** | SDPA |
| Lung | 1 | 279 | 12.88 | **12.84** | SDPA |
| Lung | 16 | 279 | **41.44** | 41.45 | SDPA |

The U-2 OS and Lung cases execute the same SDPA path in both configurations; their small timing differences are measurement variation. Automatic selection preserves their existing performance rather than forcing the grouped kernel on all shapes. These checks cover the listed inputs and hardware, not every possible deployment shape.

## Correctness and complete-test-set regression

All **14 tests pass**, including CUDA forward/gradient comparisons in FP32, FP16 and BF16; CPU FP64 fallback; padding, absent genes and empty inputs; a 1,025-RNA single-gene group; strict checkpoint loading; checkpointed whole-model backward; automatic dispatch; and the existing sparse-KNN tests.

One existing seed-42 checkpoint per dataset was evaluated on its **entire test set**, using the original frozen thresholds. Predictions were compared against the stored sparse-encoder/original-decoder reference. Cell, gene and target arrays match exactly. There is no retraining or threshold fitting in this regression check.

| Dataset | Evaluated cell–gene pairs | Reference macro-F1 (%) | Auto macro-F1 (%) | Change (pp) | Maximum probability difference |
| --- | ---: | ---: | ---: | ---: | ---: |
| NIH/3T3 | 20,926 | 72.4437 | **72.4537** | +0.00995 | 0.004855 |
| U-2 OS | 7,444 | **73.3714** | **73.3714** | 0 | 0 |
| Lung | 1,478,613 | **69.1288** | **69.1288** | 0 | 0 |

Bold marks the higher F1 within each row, including ties. The NIH/3T3 difference is a BF16 numerical implementation effect, not evidence of improved predictive accuracy; 0.0299% of binary decisions differ. U-2 OS and Lung predictions are exactly identical because automatic selection keeps the original decoder path. These are single-checkpoint numerical checks and do not replace the three-seed scientific results.

## Code and artifacts

- Implementation: [grouped cross-attention](../src/models/gene_cross_attention.py), [GPSNet integration](../src/models/gpsnet.py), [runner configuration/provenance](../src/rebuttal/runner.py).
- Tests: [gene cross-attention](../tests/test_gene_cross_attention.py), [sparse KNN](../tests/test_knn_attention.py), final test log (`outputs/rebuttal/grouped_cross_attention/tests_final.log`).
- Benchmarks: [largest-cell script](../scripts/rebuttal_largest_cell.py), [typical-cell script](../scripts/rebuttal_grouped_cross_typical.py), [test-set regression script](../scripts/rebuttal_grouped_cross_validate.py), [Slurm launcher](../scripts/rebuttal_grouped_cross_validate.sbatch).
- Verified results: summary JSON (`outputs/rebuttal/grouped_cross_attention/summary.json`), largest-cell CSV (`outputs/rebuttal/grouped_cross_attention/largest_cell.csv`), largest-cell protocol (`outputs/rebuttal/grouped_cross_attention/final_largest_cell/protocol.json`), typical-cell measurements (`outputs/rebuttal/grouped_cross_attention/final_typical_cells/measurements.json`).
- Complete-test-set records: NIH/3T3 (`outputs/rebuttal/grouped_cross_attention/validation_final/NIH3T3/seed42/complete.json`), U-2 OS (`outputs/rebuttal/grouped_cross_attention/validation_final/U2OS/seed42/complete.json`), Lung (`outputs/rebuttal/grouped_cross_attention/validation_final/Lung/seed42/complete.json`).
- [Summary script](../scripts/summarize_grouped_cross_attention.py) checks completion, checkpoint/source hashes and the final test log, and saves the source snapshot (`outputs/rebuttal/grouped_cross_attention/source_snapshot/`).

Use `final_largest_cell`, `final_typical_cells` and `validation_final` for these results. Earlier directories retain intermediate forced-grouped experiments. Historical encoder-only comparison scripts explicitly retain the original decoder so their comparisons remain interpretable; the preceding results are in [the largest-cell report](kdd27_largest_cell_benchmark.md).
