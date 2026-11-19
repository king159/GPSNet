# Rebuttal execution protocol

This records the core protocol fixed before the new neural test results were available, plus the explicitly documented adapter-correctness and comparator-selection amendment below. All computations, searches, code changes, preprocessing, and model runs execute on Slurm compute nodes. The environment is the project-local .venv-rebuttal. The original CPU environment is unchanged.

## Runs and scheduling

- Allocation: 20747, compute-0006 through compute-0008, 24 A100-SXM4-80GB GPUs.
- Seeds: 42, 137, 2026, matched between methods.
- Core training: 51 runs (GPSNet, retrained shuffle, abundance, strongest existing baseline, and matched full attention on all three datasets; boundary and PointFISH on U2OS).
- Deterministic gene-only controls: three, fitted only on present training cell–gene pairs.
- Additional GPU analyses: three complexity sweeps, nine query/attention analyses, nine shuffle-evaluation stability analyses.
- Queue manifest: outputs/rebuttal/queue/tasks.json. Each worker is bound to one distinct physical GPU UUID. Atomic per-task directory creation provides cross-node task claiming; the initial partial attempt using flock was discarded before any results were used.
- Per-run protocol, source SHA256, progress, best checkpoints, validation thresholds, predictions, and metrics are under outputs/rebuttal/runs.

## Split and scoring rules

NIH3T3/U2OS reproduce the paper's reference-conditioned benchmark curation: input RNAs and scored pairs are retained only when the cell–gene reference is finite and has at least one positive pattern. This removes 1,806,362 assigned known-gene RNAs on NIH3T3 and 4,652,675 on U2OS across the three splits, in addition to any initial vocabulary restriction. The held-out evaluation is therefore conditional on this curation; it does not validate all-zero-pattern detection or unconditional inference on the complete raw RNA cloud. Reference labels are not direct numerical features, but the reference-conditioned input selection must be disclosed. Lung retains assigned vocabulary-matched RNAs without this positive-pattern filter. An unfiltered-input sensitivity study is not part of the 51 selected runs.

Original source FOV partitions are retained. Checkpoints minimize validation BCE after each epoch. Class thresholds maximize validation F1 with a deterministic largest-threshold tie break. Thresholds are saved before constructing the final test dataset. Both F1 and binary accuracy use probability >= threshold. Only genes actually present in each cell enter the loss and metrics. AUROC is reported classwise and macro-averaged over defined classes.

Archived configurations specified test files as validation data; the old evaluator also optimized thresholds on its supplied labels. These new runs are fresh retraining with a separate validation split. Historical hyperparameters are starting settings inherited from the repository, not a claim that every historical tuning decision was independent of the submitted test set. No new hyperparameters are selected from the new test results.

The main GPSNet and control configurations are fixed. Set Transformer, PTv3 and PointFISH receive the limited validation-only selection described below. The tuning budgets differ across architectures.

## Training settings

GPSNet uses width 768, 12 heads, six encoder and six decoder layers, matching the archived training logs for all three datasets. This resolves the Lung YAML/log mismatch in favor of the archived six-decoder run. Full attention changes only the encoder neighborhood restriction. The model still materializes dense masks; there is no implemented sparse-attention speedup.

GPSNet, shuffle, full attention, boundary and PointFISH: 10 NIH3T3 epochs, 5 U2OS/Lung epochs. AdamW and learning rates follow the archived GPSNet settings. The effective batch is four cells on NIH3T3/U2OS and 32 on Lung. Microbatch accumulation computes a single present-pair-weighted BCE over the effective batch, consistently across variants. No cell or RNA subsampling is used. BF16 autocast, FP32 loss/parameters, TF32, norm clipping at one, and activation checkpointing are used where implemented (GPSNet, Set Transformer and PointFISH; the PTv3 method is a no-op). The linear warmup begins with one warmup increment rather than a zero-learning-rate optimizer step.

The gene-plus-abundance control uses a 64-dimensional gene embedding and a two-layer MLP, with log gene count, gene fraction, log cell RNA count, log detected-gene count, and log mean abundance. It has no coordinate, neighborhood, cell ID, FOV ID, contour, or compartment-label input. Its inexpensive optimization budget is 100/30/10 epochs on NIH3T3/U2OS/Lung, LR 1e-3, no warmup, minimum validation BCE selection. This larger control budget is intentional to avoid an undertrained nonspatial comparator.

The strongest existing comparator is the archived Set Transformer on NIH3T3 and PTv3-large on U2OS/Lung. Correctness fixes precede baseline retraining: invert the Set Transformer padding mask for SDPA's True=allowed convention, and preserve PTv3 evaluation mode instead of forcing training mode during inference. PTv3 serialization-order randomization is restricted to training, including its pooling layers, so evaluation is repeatable. Because spconv 2.3.8 does not provide a working BF16 inference kernel for the configured widths, PTv3 uses FP32 evaluation while retaining BF16 training. Its initial partial training was discarded and restarted before producing any scientific score. Architecture and optimization settings otherwise come from the corresponding repository baseline configurations.

## Spatial and boundary controls

Retrained shuffle permutes gene IDs among molecule positions within a cell, preserving all gene counts, the entire coordinate cloud, KNN, and reference targets. Training uses an epoch-specific deterministic permutation. The primary validation/test permutation seed is 271828. Two additional evaluation permutations, 314159 and 577215, each fit their own validation thresholds while holding the selected trained checkpoint fixed. Report variation between draws; do not ensemble them.

U2OS boundary inputs add signed distance to the cell contour, signed distance to the nuclear contour, and an inside-nucleus indicator to each RNA's two coordinates. Distances are normalized by the equivalent cell radius. KNN continues to use xy only. Geometry is derived from supplied segmentation polygons at inference, not from target annotation fields. Every U2OS cell passed the >=95% RNA-inside-cell alignment check. The boundary condition has five input features and a slightly larger first linear layer.

PointFISH is the documented 2D RNA-only PyTorch adaptation, without gene-identity embeddings, pretraining or an imported external environment. The initial comparison was U2OS only; the completed extension below covers all three datasets. See pointfish_adapter.md for source revision, preserved equations, differences, and checks.

## Full-model complexity

Measure batch one, L in {256, 1024, 4096, 8192, 16384, 32768}, G in {130, 960, 3721}, both KNN-256 and matched full attention: 36 conditions. Keep width, depth and four output classes fixed. Report:

- Parameter count; inference and training peak allocated/reserved memory, with resident memory separately recorded.
- CUDA timings for encoder, decoder and full forward; three inference warmups and seven repetitions.
- Training step timings include forward, BCE, backward and AdamW; two warmups and three repetitions with activation checkpointing.
- CPU KNN construction time and synchronized end-to-end wall time including KNN, host transfer and forward. File I/O is excluded and must not be implied to be included.
- OOMs explicitly, without reducing architecture or subsampling.

Theoretical KNN edge count does not establish sparse implementation complexity. Dense encoder mask storage is O(L^2), decoder interaction dimensions include G*L and G^2, and large linear/MLP costs remain. Empirical claims must follow the measured curves.

## Queries and attention

Analyze all three trained seeds. Before predictions, select up to 12 test cells by FOV round-robin and SHA256 ordering, at most four per FOV; choose two genes per cell in SHA256 order with at least ten RNAs. Selection does not inspect labels or model performance.

Use the final decoder's cross-attention, averaged over heads. Gene specificity itself is imposed by the decoder mask and is not an explanatory discovery. Plot every selected case, including failures, and report normalized entropy.

Perturb by swapping gene identities at the 20% most attended target-gene positions with other-gene positions. Keep molecule count, every gene count, all coordinates, KNN and target presence fixed. Compare the BCE change against three random selections and three radial-quintile-matched random selections of target-gene molecules, using identical partner positions in all arms. These measure predictive sensitivity, not biological causality.

For query representations, compare initial queries, trained queries and their updates. Report association with training label-frequency profiles, including partial rank correlations controlling mean abundance and training detection frequency. Pairwise similarities are dependent: do not claim ordinary independent-pair p-values. Also measure query permutation and mean-query substitution while retaining the RNA identities and gene-specific decoder mask.

Intervals over interpretation examples resample cells within the observed FOVs. The small selected subset and few FOVs limit biological/generalization conclusions.

## Uncertainty

Report the mean and sample SD over three training seeds separately from held-out sampling uncertainty. Compare paired seeds and identical cell–gene pairs. Retain FOV and cell clustering in bootstrap/sensitivity analyses. NIH3T3 has only two test FOVs, Lung three, U2OS seven: cell-level precision cannot be presented as strong evidence for new-FOV or cross-platform generalization.

## Independent biology

The new computational controls do not validate the biological correctness of Bento or CosMx labels. The external-data audit is recorded separately in kdd27_external_validation_audit.md. Never use another model's predicted localization subtype as independent ground truth, or broadcast a gene-level label to all cells and call it single-cell validation.


## Comparator amendment after adapter checks, before selecting new comparator scores

The PTv3 repeat-evaluation check exposed duplicate sparse-convolution voxel indices, in addition to the eval-mode/precision problems. Sparse convolutions require unique indices. The corrected adapter uses each cell's coordinate origin, averages all RNA embeddings/coordinates in each unique voxel, and maps the output back to every original RNA before gene pooling. It does not drop RNA molecules or genes. U2OS PTv3 uses the complete effective batch of four cells in one microbatch so coarse-grid BatchNorm never sees a singleton voxel. Lung uses eight-cell microbatches, merging a final singleton remainder. The corrected real-data check gives repeat-evaluation maximum differences below 3e-7 and no BatchNorm-statistic updates during evaluation. Affected initial runs are archived as discarded and excluded from all final metrics.

To avoid selecting an arbitrary resolution after this correction, PTv3 compares grid sizes **0.01, 0.1, 3.0** in standardized-coordinate units. Each candidate runs the same five epochs for all three seeds on U2OS and Lung. One shared grid size per dataset is selected by mean validation BCE over seeds; only then are that candidate's test scores produced. This adds 12 candidate training runs beyond the six selected PTv3 runs. Train/eval settings and the coalescing implementation are retained in the source audit.

PointFISH compares learning rates **1e-5, 1e-4, 1e-3**, with the same five-epoch budget and warmup for each candidate/seed. One shared learning rate is selected by mean validation BCE over the three seeds. The initial 1e-5 runs are reused as one candidate; their test metrics are not consulted in selecting the learning rate. The other candidates are trained and selected without test scoring. This adds six candidate runs beyond the three selected PointFISH runs.

The intended total is therefore **51 selected core runs + 24 additional validation candidates = 75 scientific training runs**, plus discarded correctness-check attempts. The selection scripts read validation BCE only. Different methods do not have equal total tuning budgets; the extra comparator search is disclosed, and no test score determines the choice.

Interpretation perturbations keep the original reference targets fixed solely to measure model sensitivity. Those targets are not claimed to be valid biological annotations of the counterfactual perturbed input. KNN neighborhoods exclude the molecule itself; the matched full-attention condition allows all valid keys, including self. Thus the comparison evaluates the actual implemented restriction, not a separate test of self edges.

The original preprocessing's singleton-cell exception is retained: when a cell contains only one retained RNA, its coordinates remain raw (mean zero / scale one are recorded), rather than being centered. This affects rare Lung cells and is another limitation of the reproduced input protocol. Interpretation examples require at least two genes with ten RNAs each and therefore do not include these singletons.


The NIH3T3 Set Transformer also receives a three-candidate validation learning-rate comparison (1e-5, 3e-5, 1e-4), reusing its three completed 1e-5 runs and adding six validation-only runs. One common LR is selected by mean validation BCE. Its original test scores do not enter this selection. This is an explicit comparator-strengthening amendment after the initial fixed-configuration runs, not a claim of a preregistered or test-blind historical search. It raises the intended total to 75 scientific training runs (51 selected + 24 additional candidates); the fixed GPSNet/control settings are unchanged.


## Storage recovery and environment provenance

A disk-quota error interrupted six additional Set Transformer training candidates and two final comparator-evaluation invocations. Completed GPSNet/control optimizer-recovery files, explicitly discarded invalid PTv3 weights, and incomplete temporary files were removed, freeing 41.70 GB. Best valid checkpoints, predictions, metrics, logs and source protocols are retained. The cleanup manifest is under outputs/rebuttal/storage_cleanup. Affected training resumes from atomic epoch-boundary checkpoints; failed partial writes never replace a valid checkpoint. Lost partial-epoch work is replayed, with the same seed, optimizer, scheduler and Torch RNG state. Repeated epoch rows in append-only history represent replay, not additional training epochs.

All scientific training uses Torch 2.10.0+cu128. The environment's actual cuDNN reports 9.24.0; both cu12 and cu13 package metadata are present and share library paths. Therefore a package freeze alone is not a sufficient binary-environment description. Runtime versions and the actual library hashes are retained under outputs/rebuttal/environment. No libraries were changed during scientific training.

The final interpretation aggregate uses the case-weighted estimand and matched-seed/cell resampling within observed FOVs, preserving all selected genes per cell. This handles potentially unequal eligible case counts per cell. See kdd27_rebuttal_interpretation.md for intervals and all shuffle realizations.

Input-size audit: maximum retained RNAs per cell across splits is 29,721 / 26,250 / 2,474 for NIH3T3 / U2OS / Lung, within the tested 32,768 scaling limit. In Lung, 51.6% of training and 46.2% of test cells have at most 257 RNAs, so K=256 connects every other RNA there; the full-attention contrast also includes the self-edge difference. Full distributions are in outputs/rebuttal/summary/input_size_distribution.json.

## Public human-label follow-up

A later primary-source audit identified public manual consensus labels in Bento Table S4. A separate six-run study now excludes their source FOV 0 from all new model/threshold selection and uses unfiltered vocabulary-matched test clouds. Its complete protocol is in [kdd27_manual_annotation_protocol.md](kdd27_manual_annotation_protocol.md). This increases the total to 81 neural fits: 51 selected core + 24 additional baseline candidates + 6 human-label follow-ups. The original 51-run benchmark is unchanged. The human study is one FOV from each existing cohort, not independent wet-lab validation.

Cell assignment is an upstream segmentation dependency for all per-cell point clouds. Omitting explicit contour features from GPSNet does not make the pipeline segmentation-free. The boundary ablation adds explicit contour-derived distances/indicators to an already cell-assigned RNA cloud.

After the other fits completed, final Lung PTv3 evaluation was moved to three idle allocated GPUs (one selected seed per GPU). This changes only evaluation scheduling; all nine validation candidates still finish before selecting a common grid, and no test score selects it. Training protocol snapshots are retained alongside final-evaluation metadata. Earlier resumed runs record their most recent invocation in protocol.json; the queue/logs retain the full node/task history.


## Completion audit

All 57 selected core runs and three deterministic priors passed saved-prediction, split, validation-threshold and metric checks (60 audited artifacts). All 99 distinct neural fits (including 36 extra validation candidates and six human follow-ups) passed epoch-budget/checkpoint checks. All 36 complexity conditions, nine interpretation analyses and nine shuffle-stability analyses are complete. PointFISH covers all three datasets, with 27 candidate fits and nine selected evaluations; its validation-selected learning rate is 1e-4 on each dataset. Lung PTv3 selected voxel size 0.1 by mean validation BCE; its final macro-F1 is 67.25 ± 0.30%.


## PointFISH extension to all three datasets (2026-10-07)

The initial plan evaluated PointFISH on U2OS only. The follow-up expands the same RNA-only PyTorch adaptation to NIH3T3 and Lung without changing the model, loss, input curation or evaluation protocol. Each added dataset uses three learning rates (1e-5, 1e-4, 1e-3) and seeds 42, 137, 2026, for 18 new validation-only training candidates. NIH3T3 uses ten epochs and Lung five, matching the existing dataset budgets. A shared learning rate per dataset is selected by mean validation BCE; only the three selected checkpoints are tested with frozen validation thresholds. U2OS results are retained. The expanded scope is 57 selected core fits + 36 extra candidates + 6 human follow-ups = 99 neural fits. This is a disclosed extension after reviewing the original results, not a preregistered search. Execution metadata is in outputs/rebuttal/pointfish_extension_queue/protocol.json.

## Strict Lung gene-holdout follow-up

Completed nine additional fits (GPSNet, retrained spatial shuffle and PointFISH; three seeds each), plus one training-global class prior. The fixed partition contains 768 seen and 192 held-out genes. Held-out RNAs and labels are removed before new training/validation normalization and KNN; held-out identity rows retain their initial values. Checkpoints and thresholds use seen-gene validation only. All ten artifacts passed auditing. The total is now 108 completed neural fits, including the prior 99; the original 57 selected core neural comparisons remain unchanged. See kdd27_heldout_gene_results.md for scores and conditional paired intervals. This is a same-platform diagnostic with one gene partition and three test FOVs.
