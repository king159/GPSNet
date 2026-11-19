# Query, attention and shuffle diagnostics

All examples are selected by fixed cell/gene ordering before inspecting predictions. The analysis measures predictive sensitivity to count-preserving input changes, not a causal biological effect.

| Dataset | Cells / cases per seed | Attention entropy | Top − random ΔBCE [95% interval] | Top − radial-matched ΔBCE [95% interval] |
| --- | --- | --- | --- | --- |
| NIH3T3 | 8 / 16 | 0.8694 | +0.0649 [-0.0419, +0.2077] | +0.0297 [-0.0283, +0.1176] |
| U2OS | 12 / 24 | 0.9889 | +0.0929 [+0.0655, +0.1189] | +0.0136 [-0.0155, +0.0371] |
| Lung | 12 / 24 | 0.7088 | +0.0026 [-0.0288, +0.0323] | +0.0072 [-0.0090, +0.0235] |

Intervals resample matched model seeds and cells within the observed FOVs (2,000 repetitions), preserving all selected genes within a cell. The selected subset is small. Per-seed SD can also include Monte Carlo variation from the three perturbation controls; it is not pure training uncertainty.

Attention is the final cross-attention averaged over heads. Entropy is normalized by log(number of target-gene RNAs), so 1 is uniform. Maps use attention divided by uniform attention with a shared logarithmic color scale within each report. All selected successes and failures are included.

Initial, trained and update-query PCA plots are descriptive and use separate projections. Correlations with training label profiles are identity-prior diagnostics, not independent biological annotations or independent-pair significance tests.

## Query substitutions

| Dataset | Permuted-query ΔBCE [95% interval] | Mean-query ΔBCE [95% interval] | Exact label-set match across selected cases, by seed |
| --- | --- | --- | --- |
| NIH3T3 | +0.0364 [-0.2254, +0.2516] | +0.0424 [-0.1641, +0.1879] | 56.2%, 50.0%, 50.0% |
| U2OS | +0.0992 [+0.0307, +0.1748] | +0.0721 [-0.0242, +0.1545] | 75.0%, 62.5%, 83.3% |
| Lung | +0.0308 [-0.0277, +0.0801] | +0.0867 [-0.0119, +0.1866] | 45.8%, 37.5%, 45.8% |

## Query representation correlations

Partial rank correlations with training label-profile similarity, controlling abundance and detection prevalence. Values are mean ± SD over seeds; gene pairs are dependent.

| Dataset | Initial query | Trained query | Query update | Sampled genes |
| --- | --- | --- | --- | --- |
| NIH3T3 | -0.0003 ± 0.0042 | -0.0001 ± 0.0042 | +0.1900 ± 0.0120 | 256 |
| U2OS | -0.0104 ± 0.0104 | -0.0103 ± 0.0104 | +0.3372 ± 0.0426 | 130 |
| Lung | -0.0001 ± 0.0043 | +0.0021 ± 0.0061 | +0.1703 ± 0.0239 | 256 |

## Shuffle realization sensitivity

Each draw uses the same validation-selected checkpoint, with its own validation-only thresholds. Predictions are not ensembled.

| Dataset | Training seed | Macro-F1 (%) for draws 271828 / 314159 / 577215 | Range (pp) |
| --- | --- | --- | --- |
| Lung | 137 | 61.52 / 61.44 / 61.52 | 0.08 |
| Lung | 2026 | 61.39 / 61.41 / 61.34 | 0.07 |
| Lung | 42 | 61.20 / 61.26 / 61.29 | 0.09 |
| NIH3T3 | 137 | 55.18 / 55.09 / 55.10 | 0.09 |
| NIH3T3 | 2026 | 52.89 / 53.03 / 53.16 | 0.27 |
| NIH3T3 | 42 | 55.59 / 55.08 / 55.54 | 0.51 |
| U2OS | 137 | 54.80 / 54.91 / 54.62 | 0.28 |
| U2OS | 2026 | 54.59 / 54.74 / 54.45 | 0.29 |
| U2OS | 42 | 54.84 / 55.10 / 55.26 | 0.42 |

## Artifacts

- Each run: outputs/rebuttal/interpretation/<dataset>/seed<seed>/ (all attention examples, query plots, raw arrays and case-level perturbations).
- Aggregate sensitivity results: outputs/rebuttal/summary/interpretation.json.
- Shuffle results: outputs/rebuttal/shuffle_stability/<dataset>/seed<seed>/result.json.
