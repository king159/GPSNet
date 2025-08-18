# GSPNet for High-Resolution Gene Spatial Pattern Classification

## Dataset Summary Table

| Dataset          | Molecules  | Cells   | Genes | Samples | Slices | Cell Types | Cell Subtypes | Tissue                   | Technology | Condition | Species      | Source Paper                  | Spatial Patterns |
| ---------------- | ---------- | ------- | ----- | ------- | ------ | ---------- | ------------- | ------------------------ | ---------- | --------- | ------------ | ----------------------------- | ---------------- |
| 3T3 cells        | 4,680,210  | 179     | 3,726 | 1       | 17     | -          | -             | NIH/3T3 fibroblast cells | seqFISH+   | Other     | Mus musculus | Eng et al. Nature 2019        | 5                |
| U2OS cells       | 15,294,772 | 1,022   | 130   | 1       | 70     | -          | -             | U2-OS cells              | MERFISH    | Other     | Homo sapiens | Bento toolkit paper           | 5                |
| CosMx_Lung5_Rep1 | 37,226,610 | 100,322 | 980   | 1       | 30     | -          | -             | Lung                     | CosMx SMI  | Cancer    | Homo sapiens | High-plex subcellular imaging | 4                |

## Baseline Summary Table

| Baseline | 描述 | 实现情况                    | Baseline来源                                                                                                                       |
| -------- | ---- | --------------------------- | ---------------------------------------------------------------------------------------------------------------------------------- |
| Bento    |      | 没写，但对这篇paper比较了解 | [Genome Bio-24] Bento: a toolkit for subcellular analysis of spatial transcriptomics data                                          |
| ELLA     |      | 没写，这个月要写            | [arxiv-24] ELLA: Modeling Subcellular Spatial Variation of Gene Expression within Cells in High-Resolution Spatial Transcriptomics |
| SPRAWL   |      | 没写，这个月要写            | [comp & system bio-23] Statistical analysis supports pervasive RNA subcellular localization and alternative 3’ UTR regulation      |

## task definition

multi-label classification

- input: 
    - spatial information (x,y) for each RNA molecule
    - gene identity for each RNA molecule
    - cell segmentation (each RNA molecule belongs to which cell)
- output:
    - for each gene in each cell, output its spatial pattern predictions
    - spatial pattern: nuclear, membrane, nuclear edge, etc.

### Datasets

1. seqFISH+ 3T3 cells
2. merFISH U2OS cells
3. CosMx Lung cancer

### dataloader 设计: 跟建模有关

- 每个item. single cell level. 
    - spatial coordinates and gene identities of all spots for one cell.
    - 一次性预测该cell所有gene的spatial label?

## Environment Setup

``` bash
conda create -n gspcls python=3.13
conda activate gspcls
pip3 install torch==2.8.0  torchvision --index-url https://download.pytorch.org/whl/cu128
pip install accelerate
pip install omegaconf
pip install pyarrow
pip install opencv-python
pip install timm
pip install scipy
pip install scikit-learn
pip install ruff
pip install ipywidgets
pip install pandas
```

## Train

use `data/df2parquet.py` to futher process the data. Then use the following command to train:

``` bash
python -m accelerate.commands.launch --config_file="configs/accelerate/4_gpu.yaml" "src/train/train_main.py" config="configs/train/training_COSMX_Lung.yaml"
``` 