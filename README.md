<h1 align="center">GPSNet: Locality-Aware Gene Queries for Scalable Subcellular Gene Spatial Pattern Classification</h1>

<p align="center">
  <a href="https://personal-page.wjh.app/">Jinghao Wang</a><sup>1,*</sup>,
  <a href="https://icecreamartist.github.io/">Xilin Dang</a><sup>1,*</sup>,
  <a href="https://scholar.google.com/citations?user=K-AjhSgAAAAJ">Chang-Yu Hsieh</a><sup>2</sup>,<br>
  <a href="https://scholar.google.com/citations?user=BlSFT8UAAAAJ">Chunbin Gu</a><sup>1,†</sup>,
  <a href="https://appsrv.cse.cuhk.edu.hk/~pheng/index.php">Pheng-Ann Heng</a><sup>1</sup>
</p>

<p align="center">
  <sup>1</sup> The Chinese University of Hong Kong &nbsp;
  <sup>2</sup> Zhejiang University<br>
  <sup>*</sup> Equal contribution &nbsp;
  <sup>†</sup> <a href="mailto:gchb4science@gmail.com">Corresponding author</a>
</p>

<div align="center">
  <a href="https://personal-page.wjh.app/GPSNet/"><img src="https://img.shields.io/badge/Project-Page-1E90FF" alt="Project page" height="20"></a>
  <a href="https://huggingface.co/datasets/king159/GPSBench"><img src="https://img.shields.io/badge/Dataset-king159/GPSBench-FFD21E?logo=huggingface" alt="GPSBench on Hugging Face" height="20"></a>
</div>

<p align="center"><em>Accepted at KDD 2027 · AI for Sciences Track</em></p>

> **TL;DR:** GPSNet predicts where each gene’s RNA molecules are localized within a cell. GPSBench evaluates these predictions across seqFISH+, MERFISH, and CosMx imaging data.

<p align="center">
  <img src="docs/assets/teaser.png" alt="Paper teaser showing the RNA localization task, the GPSNet model, and the GPSBench datasets and comparators." width="100%">
</p>

## 📄 Abstract

Imaging-based spatial transcriptomics measures the locations of individual RNA
molecules inside a cell. GPSNet encodes local neighborhoods with sparse KNN
attention and uses learnable gene queries to predict one or more localization
patterns for each detected gene. The grouped decoder aggregates RNA features by
gene after the encoder incorporates spatial context.

GPSBench contains **101,347 prepared cells and 43,663,730 RNA molecules** across
three imaging platforms. The benchmark compares GPSNet with point-cloud and
set-based models, gene and abundance controls, and retrained spatial shuffling.
Human-consensus annotation, strict gene holdout, and complete-model timing
provide additional evaluations.

<a name="reproduction"></a>

## 🗂️ Codebase Structure

<details>
<summary>Repository layout</summary>

```text
GPSNet/
├── configs/train/      # Dataset, model, and ablation configurations
├── docs/                # Figures, experimental protocols, and reproduction guide
├── scripts/             # Data preparation, cache building, and analysis
├── src/
│   ├── data/            # Dataset readers and vocabularies
│   ├── models/          # GPSNet and neural baselines
│   └── rebuttal/        # Benchmark training, calibration, and evaluation
├── tests/
├── LICENSE
└── pyproject.toml
```

</details>

The project website and its downloadable result tables live on the
[`gh-pages` branch](https://github.com/king159/GPSNet/tree/gh-pages).

### 🛠️ Environment Setup

Use [uv](https://docs.astral.sh/uv/getting-started/installation/) with Linux and
Python 3.12. The experiments used PyTorch 2.10.0 with CUDA 12.8. Run from the code repository root.

```bash
uv venv --python 3.12 .venv
source .venv/bin/activate
uv pip install torch==2.10.0 torchvision==0.25.0 --index-url https://download.pytorch.org/whl/cu128
uv pip install -e .
python -m src.rebuttal.runner --help
```

The package also provides `gpsnet-benchmark` for the same benchmark runner.
The preprocessing-only dependencies are listed in [requirements-data.txt](scripts/requirements-data.txt).

<details>
<summary>Install the Point Transformer V3 dependencies</summary>

PTv3 needs sparse-convolution and scatter wheels and uses FP32 during evaluation.

```bash
uv pip install addict==2.4.0 spconv-cu126==2.3.8 timm==1.0.30
uv pip install --only-binary=:all: 'torch-scatter==2.1.2+pt210cu128' \
  --find-links 'https://data.pyg.org/whl/torch-2.10.0+cu128.html'
```

</details>

### 💾 Data Preparation

Download the prepared [GPSBench dataset](https://huggingface.co/datasets/king159/GPSBench)
into a fresh destination. On clusters with restricted networking, download on a
login node and prepare the caches on a compute node with access to the files.
Use local storage for Lung materialization, which writes one Parquet file per cell.

<details open>
<summary>Download and prepare GPSBench</summary>

```bash
python - <<'PY'
from huggingface_hub import snapshot_download

snapshot_download(
    repo_id="king159/GPSBench",
    repo_type="dataset",
    local_dir="data/gpsbench",
    ignore_patterns=[".gitattributes"],
)
PY
```

```bash
(
  set -e
  cd data/gpsbench
  sha256sum --check checksums.sha256
  for archive in spots/*/*.tar; do
    tar -xf "$archive" -C data
  done
)
```

From the repository root, materialize Lung’s per-cell inputs and KNN graphs,
then build the evaluation cache. Run these commands in a checkout with no
existing `kongzhuan` directory or link.

```bash
(
  set -e
  python scripts/materialize_lung.py --snapshot data/gpsbench
  ln -sT data/gpsbench/data kongzhuan
  python scripts/prepare_rebuttal_cache.py --lung-staging data/gpsbench/staging/Lung
)
```

</details>

The [dataset card](docs/gpsbench_dataset_card.md) documents the files, reference
labels, and source terms. The human-consensus and strict gene-holdout protocols
also use upstream inputs. Follow the [reproduction guide](docs/reproduction.md)
to prepare those experiments or [regenerate the benchmark from its sources](docs/reproduction.md#regenerate-benchmark-inputs).

## 🧬 GPSBench

### 📐 Evaluation Protocol

| Dataset | Platform | Prepared cells | Retained RNAs | Genes | References |
| --- | --- | ---: | ---: | ---: | --- |
| NIH/3T3 | seqFISH+ | 179 | 2,724,808 | 3,721 | Bento |
| U-2 OS | MERFISH | 1,022 | 10,634,467 | 130 | Bento |
| Lung | CosMx SMI | 100,146 | 30,304,455 | 960 | CosMx CellComp |

Each dataset uses a separate gene vocabulary and disjoint training,
validation, and test fields of view. The original seqFISH+ assay measured
10,000 genes, of which GPSBench retains 3,721. The original Lung summary counts
100,149 cells, including three cells with only excluded control probes.

The runner selects checkpoints by validation BCE and fits class thresholds on
validation predictions before testing. Report macro-F1, AUROC, and binary
accuracy across seeds **42, 137, and 2026**. NIH/3T3 and U-2 OS retain cell–gene
pairs with finite reference values and a positive Bento pattern, so their
benchmark scores are conditional on that curation. [Execution protocol](docs/kdd27_rebuttal_run_protocol.md)

### 🧪 Models and Baselines

| Method | Runner variant | Inputs or benchmark setting |
| --- | --- | --- |
| GPSNet | `gpsnet` | RNA coordinates and gene identities |
| GPSNet with boundary geometry | `boundary` | Additional cell and nuclear geometry on U-2 OS |
| Set Transformer | `baseline` | Main comparator on NIH/3T3 |
| Point Transformer V3 | `baseline` | Main comparator on U-2 OS and Lung |
| PointFISH adaptation | `pointfish` | Supervised 2D RNA-only adaptation |
| Gene + abundance | `abundance` | Gene identities and molecule counts |
| Retrained spatial shuffle | `shuffle` | RNA coordinates shuffled within each cell |
| Matched full attention | `full_attention` | Full encoder attention in place of locality |
| Gene-only prior | `scripts/rebuttal_gene_prior.py` | Deterministic reference-label frequencies from training |

See the [architecture figure](docs/assets/architecture.png) for the model and
[benchmark commands](docs/reproduction.md#computational-reference-benchmark)
for the settings used by each comparison.

### 🚀 Training

#### 🔎 Start with a smoke run

Run one training batch on a CUDA GPU to check the prepared data and optimized
attention path. The runner writes `smoke.json`.

```bash
python -m src.rebuttal.runner --dataset Lung --variant gpsnet --seed 42 \
  --smoke-steps 1 --output outputs/smoke/Lung/gpsnet/seed42
```

#### 🏋️ Run a full fit

Choose a fresh output directory for each fit. The released core benchmark
used the original attention implementations selected with `--attention-backend dense`.
The default `optimized` uses sparse KNN and automatic grouping.

```bash
for seed in 42 137 2026; do
  python -m src.rebuttal.runner --dataset Lung --variant gpsnet --seed "$seed" \
    --attention-backend dense --output "outputs/reproduction/Lung/gpsnet/seed$seed"
done
```

Repeat with `--dataset NIH3T3` and `--dataset U2OS`, using separate output
directories. The runner saves `best.pt` and `thresholds.json`, then writes
`test_predictions.npz` and `result.json`. The reproduction guide covers baseline
selection, human consensus, gene holdout, and timing. [Reproduction guide](docs/reproduction.md)

### 📊 Validation and Results

#### Main comparison

Macro-F1 (%) is **mean ± sample SD over three seeds**. These scores measure
agreement with the supplied computational references.

<!-- BEGIN CORE RESULTS -->
| Method | NIH/3T3 | U-2 OS | Lung |
| --- | ---: | ---: | ---: |
| GPSNet | 71.03 ± 1.36 | 72.87 ± 0.71 | 68.28 ± 1.26 |
| Set Transformer / PTv3¹ | 50.38 ± 3.43 | 73.39 ± 0.59 | 67.25 ± 0.30 |
| PointFISH (2D RNA-only) | 41.55 ± 0.23 | 43.58 ± 0.30 | 60.76 ± 0.01 |
<!-- END CORE RESULTS -->

Set Transformer is the main comparator on NIH/3T3, and PTv3 is the main
comparator on U-2 OS and Lung. PointFISH uses a supervised 2D RNA-only adaptation.
GPSNet–PTv3 paired 95% intervals include zero on U-2 OS and Lung.
[Main results CSV](https://github.com/king159/GPSNet/blob/gh-pages/data/benchmark-results.csv)

#### Ablation and controls

<!-- BEGIN ABLATION RESULTS -->
| Method | NIH/3T3 | U-2 OS | Lung |
| --- | ---: | ---: | ---: |
| Gene-only prior | 53.06 | 53.97 | 56.96 |
| Gene + abundance | 53.97 ± 0.15 | 55.14 ± 0.22 | 59.96 ± 0.06 |
| Spatial shuffle | 54.56 ± 1.45 | 54.74 ± 0.14 | 61.37 ± 0.16 |
| Matched full attention | 67.17 ± 0.09 | 66.75 ± 0.48 | 68.87 ± 0.21 |
| GPSNet | 71.03 ± 1.36 | 72.87 ± 0.71 | 68.28 ± 1.26 |
| GPSNet + boundaries | — | 78.11 ± 0.39 | — |
<!-- END ABLATION RESULTS -->

GPSNet exceeds spatial shuffling by **16.47 / 18.13 / 6.91 percentage points**.
The gene-only prior is deterministic, and the boundary variant uses additional geometry.
[Full metrics and paired intervals](docs/kdd27_rebuttal_results.md) · [Ablation CSV](https://github.com/king159/GPSNet/blob/gh-pages/data/ablation-results.csv)

<details>
<summary>Human consensus and unseen genes</summary>

Human-consensus evaluation uses **137 NIH/3T3 pairs (14 cells)** and **214 U-2 OS
pairs (15 cells)**. Methods receive identical unfiltered vocabulary-matched RNA
clouds. Human-annotated FOV 0 is excluded from all neural training, checkpoint
selection, and calibration. Rare patterns and weak none-pattern recognition
limit conclusions from these two FOVs.

<!-- BEGIN HUMAN RESULTS -->
| Method | NIH/3T3 | U-2 OS |
| --- | ---: | ---: |
| GPSNet | 41.30 ± 5.40 | 38.80 ± 3.28 |
| Set Transformer | 37.83 ± 0.69 | 28.41 ± 1.70 |
| PTv3 | 46.91 ± 5.75 | 39.05 ± 2.49 |
| PointFISH adaptation | 28.95 ± 1.33 | 24.93 ± 0.81 |
| Gene prior | 37.08 | 30.26 |
| Stored references | 38.11 | 39.31 |
<!-- END HUMAN RESULTS -->

Stored references are the released labels. PTv3 leads the NIH/3T3 comparison,
while GPSNet, PTv3, and stored references have similar U-2 OS scores.
[Human-consensus protocol and results](docs/kdd27_human_baseline_results.md)

- **Unseen Lung genes**. On 192 held-out genes, GPSNet reaches **66.42 ± 0.20%**
  macro-F1, versus 57.75 ± 0.48% for spatial shuffle and 58.84 ± 0.17% for the
  PointFISH adaptation. Held-out RNAs and labels are absent from training and
  validation, and gene identity rows remain initialized and frozen. The split
  uses one platform. [Holdout results](docs/kdd27_heldout_gene_results.md)
</details>

<details>
<summary>Evaluation corrections and verification</summary>

The original experiment configurations used test files for validation and the
old evaluator fitted thresholds on its supplied labels. The corrected runs use
separate validation data and freeze their thresholds before testing. The
reported comparisons retain the historical architectures and disclose unequal
comparator-search budgets. Historical toolkit scores are excluded from the
corrected ranking. [Evaluation audit](docs/kdd27_rebuttal_results.md)

Run `python -m unittest discover -s tests` for code checks. [Website preview and maintenance](https://github.com/king159/GPSNet/blob/gh-pages/README.md)

</details>

## Citation

If you find GPSNet or GPSBench useful in your research, please cite:

```bibtex
@inproceedings{wang2027gpsnet,
  title     = {GPSNet: Locality-Aware Gene Queries for Scalable Subcellular Gene Spatial Pattern Classification},
  author    = {Wang, Jinghao and Dang, Xilin and Hsieh, Chang-Yu and Gu, Chunbin and Heng, Pheng-Ann},
  booktitle = {Proceedings of the 33rd ACM SIGKDD Conference on Knowledge Discovery and Data Mining V.1 (KDD '27)},
  year      = {2027},
  location  = {San Jose, CA, USA},
  doi       = {10.1145/3862868.3871667}
}
```

## Acknowledgements

We thank the developers of Bento, SPRAWL, ELLA, PointFISH, Point Transformer V3,
and Set Transformer. [Bento](https://github.com/YeoLab/bento-tools) · [SPRAWL](https://github.com/salzman-lab/SPRAWL) · [ELLA](https://github.com/jadexq/ELLA) · [PointFISH](https://github.com/Henley13/PointFISH) · [PTv3](https://github.com/Pointcept/PointTransformerV3) · [Set Transformer](https://github.com/juho-lee/set-transformer)

## License

Original GPSNet code is released under the [MIT License](LICENSE). Integrated
baseline code and site fonts retain their respective licenses. The dataset
card records the terms for each source. [Third-party notices](licenses/README.md) · [Data terms](docs/gpsbench_dataset_card.md#attribution-and-terms)
