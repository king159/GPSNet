# Public human-annotation validation protocol

This supplementary study is specified after finding public annotations during the rebuttal audit, before scoring any GPSNet prediction against those human labels. It is an additional six fresh training runs (three seeds on two datasets), separate from the 51 selected core runs and 24 extra baseline candidates. Total intended neural training is now 81 runs, excluding discarded attempts.

## Source and eligibility

Bento's original paper reports 403 consensus annotation rows (165 seqFISH+, 238 MERFISH), obtained from three annotators and at least two agreeing annotations. Official source: https://pmc.ncbi.nlm.nih.gov/articles/PMC11289963/ and https://github.com/ckmah/bento-manuscript/tree/main/data/multilabel_annotations .

The downloaded CSV has 380 unique cell–gene pairs (164 seqFISH+, 216 MERFISH); 23 repeated rows have identical labels and are collapsed. There are no conflicting duplicate labels. The files and repository revision are recorded in outputs/rebuttal/external_validation_search/bento_manual/download_manifest.json.

All annotated cells have source FOV 0. They overlap the original validation split, not its test split. Cell IDs are additionally verified by exact gene-coordinate hashes rounded to five decimals against the original RNA source. NIH3T3 cell 1-0 is absent from the downloaded source and is excluded, without substituting a partial single-gene cloud. Genes outside the fixed model vocabulary and annotated pairs with no source molecules are excluded, with every exclusion recorded.

## Fit, selection and scoring

- Fresh GPSNet initialization with seeds 42, 137 and 2026.
- Original training cells and optimization settings remain fixed (10 NIH3T3 epochs; 5 U2OS epochs). No FOV 0 cells occur in training.
- Exclude every FOV 0 cell from validation. Remaining validation sets contain 11 NIH3T3 cells from FOV 5 and 88 U2OS cells from six FOVs.
- Select minimum validation BCE on those remaining computational-reference labels. Fit per-class F1 thresholds there and freeze before human scoring.
- Never select checkpoints, thresholds, settings, cases or genes by human test performance.
- Evaluate all eligible unique human-labelled pairs in the held-out FOV. A human “none” label maps to four zero target values.
- Test clouds contain all assigned vocabulary-matched RNAs in each available annotated cell. They are not filtered by positive human or Bento labels, nor restricted to the annotated genes.
- Compare the same training-derived gene-only prior, recalibrating its thresholds on validation with FOV 0 excluded. Report the original computational reference's agreement on exactly the same human pairs where available.
- Report three-seed mean/SD, per-class support and all predictions. Any cell bootstrap is descriptive for this one observed FOV; it cannot estimate generalization to new FOVs.

## Scope and remaining limitations

The fresh fit excludes FOV 0 from both training and model/threshold selection. The inherited architecture and historical optimization choices predate this study, so this is not a claim that all historical development was blind to this cohort.

The training and calibration inputs still follow the benchmark's positive-reference curation, whereas human-test inputs are unfiltered within vocabulary. A performance change can reflect this input-distribution shift as well as annotation disagreement.

These are public human consensus labels on the same source cohorts, created by the Bento study authors. They are independent of the automatic label values as a human assessment, but are not a new cohort, a blinded independent laboratory study, orthogonal wet-lab measurements, or evidence of cross-platform generalization. Rare classes have very few examples. Their interpretation must remain separate from the three-dataset computational-reference benchmark.

## Executable files

- scripts/prepare_rebuttal_manual.py: source-coordinate verification, input-cloud preprocessing, exclusions and eligibility.
- scripts/rebuttal_manual_validation.py: fresh fit with FOV exclusion and frozen human scoring.
- outputs/rebuttal/manual_validation/: separate data, model checkpoints, protocols, predictions and results.
