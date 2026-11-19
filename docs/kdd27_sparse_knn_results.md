# Sparse KNN implementation and follow-up results

All 54 final conditions, nine checkpoint re-evaluations and 27 fixed-model gene-ID permutations completed. The earlier dense-mask results and model checkpoints are preserved. No model was retrained for this follow-up.

## Implementation and numerical agreement

- Encoder attention directly gathers the supplied K neighbors in fused Triton kernels; it never constructs an L×L encoder mask. The same neighbor graph, weights, padding convention, decoder and outputs are retained.
- Attention arithmetic scales with L×K×head dimension at fixed head count. Backward uses a shared CSR incoming-edge graph and FP32 reductions; graph buffers scale with L×K. Decoder costs and KNN construction remain separate.
- Six numerical tests passed, covering outputs and gradients in FP32/FP16/BF16, CPU FP64, empty/padded rows, K=256, checkpoint compatibility and whole-model checkpointed backward.
- The original dense-mask backend remains selectable with knn_backend=dense. Default KNN uses sparse. Full attention omits redundant all-valid masks so optimized SDPA/FlashAttention is eligible.
- Only the existing .venv-rebuttal environment was used; no dependencies were installed. Triton 3.6.0 and PyTorch 2.10.0+cu128 ran on A100-SXM4-80GB GPUs.

| Dataset | Original F1 (%) | Sparse F1 (%) | Maximum per-seed change (pp) |
| --- | --- | --- | --- |
| NIH3T3 | **71.0283 ± 1.3629** | 71.0221 ± 1.3580 | 0.0207 |
| U2OS | **72.8687 ± 0.7088** | 72.8634 ± 0.7219 | 0.0245 |
| Lung | 68.2792 ± 1.2586 | **68.2797 ± 1.2574** | 0.0017 |

These are the same nine validation-selected checkpoints with their original thresholds. Small BF16 rounding differences are measured explicitly; this is not a retraining or an accuracy-improvement claim.

## Complete-model scaling

Batch 1; width 768; 12 heads; six encoder and six decoder layers; four output classes; BF16; K=256. G={130,960,3721}, L={256,1024,4096,8192,16384,32768}; three backends, 54 conditions. Ten inference warmups precede 15 repetitions. Training includes forward, BCE, backward and AdamW, with activation checkpointing, two warmups and five repetitions. Compilation is outside timed regions.

Representative G=960 measurements; bold identifies the lower time within each pair.

| L | Sparse / full forward (ms) | Full ÷ sparse | Sparse / full with cached-input transfer (ms) | Sparse / full with online CPU KNN (ms) |
| --- | --- | --- | --- | --- |
| 256 | 12.87 / **12.48** | 0.97× | 12.91 / **12.35** | 20.00 / **12.35** |
| 1024 | 12.92 / **12.45** | 0.96× | 13.09 / **12.47** | 46.79 / **12.48** |
| 4096 | 16.78 / **14.82** | 0.88× | 17.52 / **14.72** | 154.04 / **14.66** |
| 8192 | 29.11 / **27.79** | 0.95× | 31.04 / **27.88** | 305.35 / **27.82** |
| 16384 | **54.20** / 63.38 | 1.17× | **57.40** / 63.74 | 616.68 / **63.40** |
| 32768 | **109.29** / 173.58 | 1.59× | **114.97** / 173.84 | 1256.62 / **173.99** |

Sparse KNN improves long-sequence forward latency; short sequences need not improve. On-the-fly single-threaded CPU KNN construction remains costly and reverses the speed advantage in the measured end-to-end path. Cached-input timing includes CPU-to-GPU transfer but excludes disk I/O. All timings exclude disk I/O. No universal speedup or memory advantage over optimized full attention is claimed.


## Separate gene-ID permutation control

A fixed, label-independent vocabulary permutation is applied to both RNA-gene embeddings and gene queries. The RNA coordinates, each true gene’s cloud, decoder routing, aligned targets and trained weights otherwise remain fixed. Equivalently, input genes are renamed and output indices are inverse-renamed. This differs from coordinate shuffling, which redistributes gene IDs among molecule positions and is retrained.

These probes use the original dense backend and frozen original validation thresholds, isolating identity reliance from kernel changes. Three fixed permutations (1201/1202/1203) are evaluated for each of three model seeds. The table averages permutations within model seed, then reports mean ± sample SD across model seeds.

| Dataset | GPSNet F1 (%) | Gene-ID permutation F1 (%) |
| --- | --- | --- |
| NIH3T3 | **71.03 ± 1.36** | 32.86 ± 8.17 |
| U2OS | **72.87 ± 0.71** | 39.05 ± 1.35 |
| Lung | **68.28 ± 1.26** | 52.21 ± 10.38 |

The drop indicates dependence on learned gene identities; it does not establish identity invariance. Together with the existing nonspatial and retrained spatial-shuffle controls, the results support contributions from both gene identity and spatial arrangement. Permutation is a fixed-model sensitivity probe, not biological validation and not a new independently trained baseline.

## Artifacts

The subsequent [largest-real-cell comparison](kdd27_largest_cell_benchmark.md) selects NIH/3T3 cell 3-10 (29,721 RNAs) from all 101,347 processed cells. On that cell, sparse KNN speeds up complete-model forward by 3.15× versus the old dense mask and 1.40× versus full attention; the cached-input path retains a 1.35× advantage over full attention. The report includes raw measurements, memory, training steps and the online KNN cost (Slurm job 21518).

- Final timing records: outputs/rebuttal/sparse_knn/complexity_with_transfer/G*/
- Raw re-evaluations and 27 permutation predictions: outputs/rebuttal/sparse_knn/validation/
- Aggregate JSON/CSV and figures: outputs/rebuttal/sparse_knn/summary/
- Exact model/kernel/measurement source snapshot: outputs/rebuttal/sparse_knn/source_snapshot/
- Slurm arrays: 21487 (initial scaling), 21488 (checkpoint/identity probes), 21501 (final scaling with transfer).
