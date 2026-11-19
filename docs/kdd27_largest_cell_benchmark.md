# Attention comparison on GPSBench's largest processed cell

For the subsequent decoder optimization and matched encoder/decoder comparisons, see [Grouped gene cross-attention optimization](kdd27_grouped_cross_attention.md). The measurements below retain the original decoder.

Completed on 2026-10-07, Slurm job 21518, one NVIDIA A100-SXM4-80GB on compute-0006. The benchmark uses the existing `.venv-rebuttal` environment.

## Cell selection

We scanned all **101,347 processed cells** across the original train, validation and test splits of NIH/3T3, U-2 OS and Lung. Selection uses only the number of RNA molecules actually supplied to the model. No molecules are subsampled, and no sequence padding or synthetic coordinates are added.

| Dataset | Largest cell | Split | FOV | Input RNAs | Present genes |
| --- | --- | --- | --- | ---: | ---: |
| NIH/3T3 | 3-10 | train | 10 | **29,721** | 1,764 |
| U-2 OS | 10-56 | train | 56 | 26,250 | 111 |
| Lung | 3_538 | train | 3 | 2,474 | 472 |

The timing comparison uses **NIH/3T3 cell 3-10**, the overall maximum. Its input file is `kongzhuan/NIH3T3_train/NIH3T3_train_spots_3-10.parquet`. These are the processed benchmark inputs; the selection does not claim to identify the largest unfiltered source cell.

## Matched measurement protocol

All three modes start from the same validation-selected NIH/3T3 GPSNet seed-42 checkpoint. The full model retains the **3,721-gene vocabulary**, including its decoder; the 1,764 present genes do not replace that vocabulary. Configuration: width 768, 12 heads, six encoder layers, six decoder layers, four output classes, batch one, BF16 autocast, FP32 weights, K=256.

- **Sparse KNN:** fused neighbor-index attention, without a dense L×L encoder mask.
- **Dense-mask KNN:** the original KNN mask with SDPA, using exactly the same cached neighbors.
- **Full attention:** the same model weights with unrestricted encoder attention and optimized SDPA eligibility; decoder computation is unchanged. This is a timing control, not a newly trained accuracy comparison.

GPU forward measurements include the entire model with inputs already resident on the GPU. They use ten warmups and thirty synchronized CUDA-event repetitions; reported times are medians. Training uses activation checkpointing, three warmups and ten repetitions of forward, BCE on present genes, backward and AdamW. Training probes operate on disposable copies; the source checkpoint hash was verified unchanged afterward.

Cached-input measurements include CPU-to-GPU transfer and model execution. Online measurements additionally reconstruct the exact graph from the real normalized coordinates with the preparation pipeline's single-threaded CPU KNN implementation. Five graph reconstructions matched the stored neighbor indices exactly. All timings exclude file I/O, coordinate normalization, checkpoint loading and kernel compilation.

## Results

Lower times and peak allocated memory are better; **bold** marks the best value in each column. Memory is in decimal GB.

| Implementation | Full forward (ms) | Training step (ms) | Inference peak (GB) | Training peak (GB) |
| --- | ---: | ---: | ---: | ---: |
| Original dense-mask KNN | 442.01 | 1,959.39 | 6.641 | 8.111 |
| Sparse KNN | **140.12** | **702.36** | 1.962 | 4.867 |
| Full attention | 195.68 | 902.94 | **1.865** | **4.740** |

Sparse KNN speeds up full-model forward by **3.15× against the original dense-mask implementation** and **1.40× against full attention**. Training-step speedups are **2.79×** and **1.29×**, respectively. Sparse KNN reduces memory relative to the original dense-mask implementation, but does not improve peak memory relative to optimized full attention on this cell.

Forward timing ranges across thirty repetitions are 441.82–442.29 ms (dense-mask), 140.03–141.12 ms (sparse), and 195.05–196.16 ms (full). These are timing repetitions on one cell, not uncertainty over cells or datasets.

| Execution path | Dense-mask KNN (ms) | Sparse KNN (ms) | Full attention (ms) | Full ÷ sparse |
| --- | ---: | ---: | ---: | ---: |
| Cached graph, including input transfer | 447.07 | **145.40** | 196.29 | 1.35× |
| Online CPU KNN, transfer and forward | 1,587.52 | 1,285.82 | **196.38** | 0.15× |

CPU graph construction alone takes a median **1,144.88 ms**. Thus the sparse implementation provides a measured model-execution advantage on the largest real cell, and retains a **1.35×** advantage over full attention when transferring a cached graph. Rebuilding KNN online removes that advantage in the measured CPU pipeline.

The encoder region is 369.70/74.27/129.51 ms for dense-mask/sparse/full, respectively: sparse accelerates that region by 4.98× and 1.74×. Decoder times remain approximately 63–64 ms. Encoder-region timings explain why the full-model gain is smaller; the full-model rows above also include mask construction, embeddings and other operations outside these regions.

## Numerical agreement and artifacts

### Follow-up: why sparse inference memory exceeds full attention

A separate inference-only probe (Slurm job 21521) ran each backend in a fresh process on the same GPU and cell. Memory was measured before profiling, after ten warmups, without any preceding training. The profiler confirms six encoder FlashAttention calls for full attention; both modes use twelve memory-efficient SDPA calls in the unchanged decoder. Full attention therefore does not materialize a complete encoder attention-score matrix in GPU memory.

| Fresh-process inference variant | Peak allocated memory (GB) |
| --- | ---: |
| Full attention | **1.864732** |
| Sparse, existing int64 input indices | 1.956405 |
| Sparse, experimental int32 input indices | 1.926073 |

The existing sparse path retains 7,608,576 neighbor entries in two forms: the int64 input graph uses **60.868608 MB**, and the prepared int32 graph uses **30.434304 MB**. Their combined **91.302912 MB** accounts for nearly all the measured **91.673600 MB** sparse-minus-full peak difference; the residual is 0.370688 MB. This confirms that the main difference comes from explicit graph storage, rather than an accidentally materialized L×L sparse-attention mask.

Passing int32 input indices in the diagnostic reduces the measured peak by 30.331904 MB, but the prepared graph remains separately allocated and peak memory still exceeds full attention. This was an isolated probe; the production data loader and model code were not changed. The small difference from the earlier serial benchmark's 1.962 GB sparse peak reflects the different measurement setup; the fresh-process comparison isolates the graph overhead without preceding training.

The O(LK) encoder arithmetic claim concerns the number of attention edges evaluated. It does not imply lower peak memory than a fused full-attention implementation that avoids storing all scores. The measured runtime improvements remain valid.

Probe artifacts: [script](../scripts/rebuttal_sparse_memory_probe.py), full (`outputs/rebuttal/sparse_knn/largest_cell/memory_probe/full_int64.json`), sparse int64 (`outputs/rebuttal/sparse_knn/largest_cell/memory_probe/sparse_int64.json`), sparse int32 (`outputs/rebuttal/sparse_knn/largest_cell/memory_probe/sparse_int32.json`), and memory accounting (`outputs/rebuttal/sparse_knn/largest_cell/memory_probe/summary.json`).

### Implemented index-preparation optimization (job 21525)

Following the diagnostic, the rebuttal data loader now supplies int32 neighbor indices. The model validates and reuses contiguous int32 graphs for unpadded cells, avoiding a second resident graph. A fused Triton preparation kernel handles graphs that require padding/range masking, without the earlier intermediate int64 gather and multiple boolean tensors. Caller inputs remain unchanged.

All seven numerical, gradient, padding and checkpoint tests passed, including new checks for invalid neighbors and input preservation. The largest-cell comparison was repeated from the same checkpoint. Saved probabilities are exactly unchanged from the preceding run for each of the three modes.

| Updated implementation | Full forward (ms) | Training step (ms) | Inference peak (GB) | Training peak (GB) |
| --- | ---: | ---: | ---: | ---: |
| Dense-mask KNN, int32 input | 442.12 | 1,958.60 | 6.582 | 8.048 |
| Sparse KNN, optimized preparation | **139.80** | **701.86** | 1.901 | 4.805 |
| Full attention | 195.49 | 903.87 | **1.865** | **4.740** |

The full-model forward speedup remains **1.40×** over full attention and **3.16×** over the dense mask; this change has not demonstrated a material additional GPU-forward speedup. With cached-input transfer included, sparse takes **142.63 ms**, versus 196.04 ms for full attention (**1.37×**). Online CPU KNN still dominates the uncached path (1,283.71 ms for sparse).

A fresh-process inference probe measures **1.896189 GB** for optimized sparse, versus **1.864732 GB** for full attention. The prepared graph aliases the input graph, so the extra graph allocation is now zero; the remaining input graph is 30.434304 MB. Compared with the earlier fresh-process sparse result of 1.956405 GB, the optimization saves approximately 60 MB. It still does not establish a memory advantage over FlashAttention.

The decoder costs remain relevant. Across the processed datasets, mean RNA counts are 15,222/10,406/303 for NIH/3T3, U-2 OS and Lung, while full vocabularies contain 3,721/130/960 genes. G is therefore not uniformly much smaller than L. On the largest cell, LK=7,608,576, GL=110,591,841 and G²=13,845,841; these are attention-pair counts, not direct runtime estimates. The updated measured encoder/decoder times are 74.21/63.24 ms for sparse GPSNet. The rebuttal now describes both the computational purpose and the biologically motivated locality prior, without treating locality as a demonstrated biological mechanism.

Optimization artifacts: summary (`outputs/rebuttal/sparse_knn/largest_cell_optimized/summary.json`), raw measurements (`outputs/rebuttal/sparse_knn/largest_cell_optimized/measurements.json`), protocol and source hashes (`outputs/rebuttal/sparse_knn/largest_cell_optimized/protocol.json`), test log (`outputs/rebuttal/sparse_knn/largest_cell_optimized/tests.log`), fresh sparse memory (`outputs/rebuttal/sparse_knn/largest_cell_optimized/memory_probe/sparse_int32.json`), and fresh full memory (`outputs/rebuttal/sparse_knn/largest_cell_optimized/memory_probe/full_int64.json`). Exact benchmark source files are retained under `outputs/rebuttal/sparse_knn/largest_cell_optimized/source_snapshot/`.

### Numerical agreement

For present genes, sparse versus dense-mask inference with the same checkpoint has maximum probability difference 0.004542 and mean difference 0.000274. With the original frozen thresholds, binary disagreement is 0.0283% (2 of 7,056 class decisions). These quantify BF16 implementation differences; no accuracy improvement is claimed from changing the kernel.

- [Benchmark script](../scripts/rebuttal_largest_cell.py)
- Selection across all nine dataset splits (`outputs/rebuttal/sparse_knn/largest_cell/selection.json`)
- Protocol, input/checkpoint/source hashes and GPU identity (`outputs/rebuttal/sparse_knn/largest_cell/protocol.json`)
- All raw timing repetitions and memory measurements (`outputs/rebuttal/sparse_knn/largest_cell/measurements.json`)
- Aggregated results and speedup ratios (`outputs/rebuttal/sparse_knn/largest_cell/summary.json`)
- Completion and numerical agreement (`outputs/rebuttal/sparse_knn/largest_cell/complete.json`)

The measured cell belongs to the training split because it has the largest model input. This experiment measures execution cost; it is not a held-out predictive evaluation or a dataset-average speed claim. Manuscript sources remain unchanged; the subsequent optimization follow-up updated only the rebuttal's complexity response.
