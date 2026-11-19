# Strict Lung held-out-gene experiment

All nine neural fits and the global prior passed auditing. [Held-out-gene results](kdd27_heldout_gene_results.md).

## Question and scope

Does GPSNet's shared molecule encoder and decoder/classifier transfer to genes absent from all training and validation inputs and supervision? This experiment tests transfer to held-out genes on the same panel and platform in the existing Lung cohort.

The current model has a gene-specific RNA embedding and a gene-specific query (src/models/gpsnet.py). A held-out gene therefore has untrained identity parameters. This is a cold-start evaluation of the existing model, not an assumption that its learned queries already support unseen genes. A poor result is informative and must be reported.

## Initial experiment

Use Lung first. Its current inputs retain assigned vocabulary-matched RNAs without the positive-reference-pattern filter used for NIH3T3/U2OS. Extending this protocol to those two datasets requires rebuilding inputs without reference-dependent filtering; merely removing labels from their current curated inputs would not be a clean label-unseen experiment.

Retain the existing source-FOV train/validation/test split. Before new training, choose a fixed 20% of genes by a deterministic hash ordering of canonical gene IDs among genes observed in the training RNA counts. The split must not use localization labels, validation/test presence, or prediction scores. Record eligible/held-out gene IDs, the hash rule and actual pair/cell counts. With all 960 panel genes eligible, this holds out 192 genes. This initial study uses one fixed gene partition and three training seeds; the seeds do not measure uncertainty across gene partitions.

For train and validation:

- Remove every RNA belonging to the held-out genes before coordinate normalization and KNN construction.
- Recompute the RNA-cloud normalization, KNN, per-gene counts and presence masks.
- Exclude held-out labels from loss, checkpoint selection and threshold fitting; use only visible, seen-gene labels.
- Exclude empty resulting cells by an input-only rule and report their number.
- Ensure absent held-out queries cannot act as decoder attention keys for supervised outputs.
- Preserve held-out RNA-embedding and query rows exactly at their seeded initial values. A zero-gradient hook is insufficient because AdamW weight decay can still change rows: restore/freeze these rows through optimizer steps, and verify equality to initialization in saved checkpoints.
- Never initialize from an existing full-panel checkpoint; retrain from scratch.

For test:

- Supply the full RNA cloud, including the held-out genes, using input-only normalization.
- Score the held-out genes on the held-out test FOVs as the primary result. Report seen-gene results separately as a diagnostic.
- Keep the preallocated held-out embedding/query rows at their original, untrained initialization. Do not tune or replace them using held-out labels or test scores.
- Select checkpoints by validation BCE on seen genes, and fit class-level F1 thresholds only on the same seen-gene validation set. Freeze both before test evaluation.
- Existing test results cannot be reused: the new models and comparators all require gene-disjoint training.

## Comparisons and compute

The initial nine fits are:

| Method | Seeds | Fits |
| --- | --- | ---: |
| GPSNet with strict gene holdout | 42, 137, 2026 | 3 |
| Retrained spatial-shuffle GPSNet with the identical gene holdout | 42, 137, 2026 | 3 |
| RNA-only PointFISH with the identical gene holdout | 42, 137, 2026 | 3 |

Use the existing environment and one GPU per training task, submitted as individually releasable jobs/array tasks. Inherit and disclose the already established five-epoch Lung budgets and fixed settings, including PointFISH learning rate 1e-4; this is a new diagnostic after the original benchmark, not a claim of a fully preregistered model-selection history. Any additional tuning must use only seen-gene validation data and be documented before held-out scoring.

Add a deterministic global class-prevalence baseline fitted on seen-gene training pairs. A gene-specific prior has no fitted statistics for held-out genes, so do not substitute their full-panel training priors. The global baseline's thresholds also use seen-gene validation only.

The shuffle condition retrains on shuffled gene-to-position assignments among the retained seen RNAs. Its validation and test shuffles preserve each evaluated cell's gene counts and point cloud, with fixed recorded permutation seeds. Its held-out RNA embedding/query rows follow the same initialization/freeze rule as GPSNet.

## Reporting and checks

Report macro-F1, classwise F1, defined-class macro-AUROC, number of scored held-out genes/pairs/cells/FOVs, and mean/sample SD over training seeds. Give paired GPSNet-minus-shuffle and GPSNet-minus-PointFISH differences on identical held-out pairs. Describe uncertainty as conditional on one selected gene partition and the existing few test FOVs; three training seeds alone are not evidence of robustness across gene splits.

Required protocol checks:

- Train/validation RNA IDs and scored labels have no intersection with held-out IDs.
- Normalization, KNN and count features are rebuilt after RNA exclusion.
- Held-out parameter rows in each checkpoint exactly match their saved initialization and receive no influence on supervised outputs through unmasked decoder keys.
- Checkpoint/threshold selection reads no held-out-gene labels.
- Test metrics include only the declared held-out present pairs for the primary table.
- All methods use the same gene/FOV splits and primary scoring pairs.

If performance transfers, report evidence for cold-start genes within this cohort and computational label ontology. If it does not, retain the fixed-vocabulary limitation. Do not search gene splits, query substitutions or thresholds until a favorable test result appears. A shared-query or feature-generated-query extension would be a separately named model and a separate experiment.

## Execution record

The completed runs restarted from the same seeds and inputs after the first Slurm array failed during checkpoint writes. They retain `best.pt`, selected by validation BCE. The audit uses the nine completed runs and the global prior.
