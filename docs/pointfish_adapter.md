# PointFISH adaptation for GPSNet

This is a PyTorch port of the **single-scale PointFISH RNA-only classifier**, adapted to the benchmark's cell–gene multilabel task. It uses this project's environment and data pipeline. It does not import TensorFlow or execute the external repository.

## Source and implemented architecture

- Official implementation: [Henley13/PointFISH](https://github.com/Henley13/PointFISH).
- Pinned commit: `4db1d2d7149877cdc2493bae3487c94347a60cf3`.
- References: `get_pointfish_model` in upstream `src/models.py`; `EdgeFeature`, `MultiAttentionLayer`, `GeometricAffine`, and the pointwise MLPs in `src/utils_model.py`.
- BSD-3-Clause notice: [license](../licenses/PointFISH-BSD-3-Clause.txt).

The port retains four 16-channel vector-attention blocks, three attention heads, dynamic feature-space KNN with self eligible, relative feature embeddings, per-head/channel neighbor softmax, residual connections, LayerNorm with Keras's `epsilon=1e-3`, global max pooling, and the 1024 → 512 → 256 classification path. Linear layers use Glorot uniform initialization. Input geometric alignment is enabled; feature alignment is configurable and disabled in the initial configs, matching the alignment flags in the upstream job file.

The optional auxiliary-feature branch retains the upstream 16 → 16 pointwise embedding and concatenation before the pre-pooling MLP. Set `model.auxiliary_dimensions` and pass `rna_auxiliary_features` explicitly to use it. The supplied configs set this dimension to zero: no cluster flags, boundary points, distances, or reference labels enter the model. Geometry extraction is not yet wired into the benchmark loader.

**Upstream arithmetic is preserved.** `GeometricAffine` receives neighbor-minus-center edges, subtracts centers again, takes channelwise maxima of squared deviations, computes a population standard deviation across channels, and applies a scalar dot-product projection followed by bias broadcasting. The port does not silently replace this with the conventional PointMLP affine formula.

## Benchmark adaptations

| Item | Implementation |
| --- | --- |
| Task unit | One present cell–gene pair. The classifier is shared across genes; gene IDs only group molecules and route outputs. |
| Output | `[batch, gene vocabulary, classes]` logits and a present-gene mask, compatible with GPSNet's model/loss interface. |
| Classes/loss | Three Lung or four NIH3T3/U2OS independent binary labels and `BCEWithLogitsLoss`, replacing the source eight-way softmax head. |
| Coordinates | Existing 2D, per-cell standardized benchmark coordinates. No further per-gene normalization in the supplied configs. `normalize_gene_cloud=True` optionally enables centering and unit-maximum-radius scaling. |
| Graph | Recomputed within each gene cloud in each layer's feature space; the GPSNet cell-wide neighbor cache is not used. |
| Small clouds | Use up to `min(k, molecule count)` real neighbors, with padding excluded. Retain singleton genes and repeated coordinates. |
| Memory | Length-bucketed cloud batches; exact KNN distance computation is chunked along the query axis. No molecule subsampling. KNN computation is still quadratic in each cloud's length. |
| Missing genes | Zero output placeholders plus a false present-gene mask; excluded from the loss/evaluation. |
| Optional inputs | Auxiliary branch available at model level, but the provided experiment is explicitly RNA-only. |
| Pretraining | Random initialization. No official pretrained weights or simulated pretraining have been used. |

This RNA-only, 2D adaptation must be reported under that name. The upstream job configurations include 3D and boundary-distance inputs; those configurations have not been reproduced by the RNA-only setup.

## Integration and configuration

- Model: [src/models/pointfish.py](../src/models/pointfish.py), selected by `model.name=pointfish`.
- Configs: `configs/train/{NIH3T3,U2OS,Lung}/pointfish_hf.yaml`.
- The loader's optional `load_knn=False` avoids reading an irrelevant neighbor cache. `dataset.knn=0` keeps the existing collator API without allocating a dummy graph.
- Initial optimizer, learning rate, warmup and epoch budgets follow the corresponding GPSNet config. Single-GPU cell batch sizes are 4 for NIH3T3/U2OS and 32 for Lung, matching the archived GPSNet effective batches. These are starting settings, not validation-tuned PointFISH results.
- Configs use the real validation split and retain a separate `test_path`. The legacy evaluator still optimizes thresholds on whichever labels it receives. Final test reporting requires separately fitted, frozen validation thresholds; do not use that legacy behavior for rebuttal test metrics.
- Multi-GPU launch multiplies the effective batch unless gradient accumulation/batch sizes are adjusted. For repeated runs, use one GPU per seed and independent output directories.

## Verification

Run all commands on an allocated compute node from the repository root:

    PYTHONPATH=. .venv-rebuttal/bin/python -m unittest discover -s tests -p test_pointfish.py -v
    PYTHONPATH=. .venv-rebuttal/bin/python scripts/check_pointfish.py

The tests independently check vector attention and geometric-affine arithmetic against NumPy equations, graph neighborhoods, padding and molecule-permutation invariance, gene-ID routing, absence of cross-gene mixing, the auxiliary branch, and finite gradients for singleton/duplicate clouds.

The GPU check loads two real **training** cells from each dataset, runs BF16 forward/backward and optimizer steps, and checks variable-length multi-cell inference. Results are saved to `outputs/rebuttal/pointfish_adapter_check.json`. These checks do not constitute trained benchmark results. Full end-to-end numerical equivalence against a TensorFlow run has not been tested.

The GPU environment is the project-local `.venv-rebuttal`; the existing preprocessing `.venv` is unchanged. The environment package list is saved under `outputs/rebuttal/environment/`.


## Trained benchmark results

The same RNA-only model is now evaluated on NIH3T3, U2OS and Lung. Each dataset compares three learning rates (1e-5, 1e-4, 1e-3) over seeds 42, 137 and 2026. One shared rate minimizes mean validation BCE; checkpoints and thresholds also use validation only. The epoch budget is ten for NIH3T3 and five for U2OS/Lung. Values are test mean ± sample SD.

| Dataset | Selected LR | Macro-F1 (%) | AUROC (%) | Binary accuracy (%) |
| --- | --- | --- | --- | --- |
| NIH/3T3 | 0.0001 | 41.55 ± 0.23 | 62.14 ± 0.29 | 51.96 ± 2.46 |
| U-2 OS | 0.0001 | 43.58 ± 0.30 | 64.81 ± 0.95 | 55.53 ± 1.02 |
| Lung | 0.0001 | 60.76 ± 0.01 | 70.28 ± 0.02 | 70.55 ± 0.15 |

The three-dataset comparison comprises 27 candidate fits and nine selected test evaluations. All nine selected models passed saved-prediction, split, threshold and metric checks. U2OS results are retained from the original run; NIH3T3/Lung are a disclosed later extension. The RNA-only inputs, lack of simulated pretraining, fixed budgets and computational-reference curation remain limitations.
