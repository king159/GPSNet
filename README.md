# high resolution spatial omics datasets

## Dataset Overview

Based on the seqFISH+ paper and related spatial transcriptomics technologies, we have compiled the following datasets:

### 1. NIH/3T3 Cell Line (Original seqFISH+ Data)
- **Scale**: 179 cells, 3,726 genes, 4.68 million molecules
- **Platform**: seqFISH+
- **Research value**: Subcellular RNA localization pattern analysis, identified 5 major spatial localization patterns

### 2. U2-OS cells (MERFISH)
- **Scale**: 1022 cells, 130 genes
- **Platform**: MERFISH
- **Content**: same structure as NIH/3T3 cells

### 2. Mouse Primary Motor Cortex (MERFISH)
- **Scale**: 37,885 cells, 252 genes
- **Platform**: MERFISH
- **Content**: Spatially resolved cell atlas of mouse primary motor cortex

### 3. Human Breast Cancer Tissue (Xenium)
- **Scale**: Two replicates, 280,000+ cells total, 313 genes
- **Platform**: 10x Genomics Xenium
- **Application**: High-resolution mapping of tumor microenvironment

### 4. Human Lung Cancer Tissue (CosMx SMI)
- **Scale**: 100,322 cells, 980 genes, 37.22 million molecules
- **Platform**: NanoString CosMx SMI
- **Feature**: Simultaneous RNA and protein detection, 4 subcellular localization patterns

### 5. Alzheimer's Disease Mouse Model (STARmap PLUS)
- **Scale**: Multiple samples covering different ages and disease states
- **Gene range**: From 64 to 2,766 genes
- **Research value**: Spatial transcriptomic changes during disease progression

## Technology Comparison

| Technology | Gene Count | Spatial Resolution | Key Advantages |
|------------|------------|-------------------|----------------|
| seqFISH+ | 10,000+ | Sub-diffraction | High-throughput, ultra-high resolution |
| MERFISH | Hundreds-thousands | Single-cell | Mature and stable, widely adopted |
| Xenium | Hundreds | Subcellular | High commercialization level |
| CosMx SMI | Thousands | Subcellular | Combined RNA-protein detection |
| STARmap PLUS | Thousands | Single-cell | 3D imaging capability |

## Data Access

NIH/3T3 Cell Line seqFISH+
- 已经处理好的 cell adata: https://drive.google.com/file/d/1GMd7dIbY9JWIY7THQmGOg7tyUz6jKllN/view?usp=drive_link
- spot dataframe: https://drive.google.com/file/d/1MV0IC1OD3vcdWmkngSB4qkqmisorQPU7/view?usp=drive_link
- 处理code: peek_seqfish.ipynb

## Dataset Summary Table

| Dataset | Molecules | Cells | Genes | Samples | Slices | Cell Types | Cell Subtypes | Tissue | Technology | Condition | Species | Source Paper | Spatial Patterns |
|---------|-----------|-------|-------|---------|--------|------------|---------------|--------|------------|-----------|---------|--------------|-------------------|
| 3T3 cells | 4,680,210 | 179 | 3,726 | 1 | 17 | - | - | NIH/3T3 fibroblast cells | seqFISH+ | Other | Mus musculus | Eng et al. Nature 2019 | 5 |
| U2OS cells | 15,294,772 | 1,022 | 130 | 1 | 70 | - | - | U2-OS cells | MERFISH | Other | Homo sapiens | Bento toolkit paper | 5 |
| MOp_mouse1_sample1 | 17,130,008 | 37,885 | 252 | 1 | 7 | 4 | 24 | Brain | MERFISH | Other | Mus musculus | Mouse primary motor cortex MERFISH | - |
| Xenium_hbc_Sample1_Rep1 | 42,433,535 | 167,780 | 313 | 1 | - | 20 | - | Breast | Xenium | Cancer | Homo sapiens | Tumor microenvironment mapping | - |
| Xenium_hbc_Sample1_Rep2 | 31,850,389 | 118,711 | 313 | 1 | - | - | - | Breast | Xenium | Cancer | Homo sapiens | Tumor microenvironment mapping | - |
| CosMx_Lung5_Rep1 | 37,226,610 | 100,322 | 980 | 1 | 30 | - | - | Lung | CosMx SMI | Cancer | Homo sapiens | High-plex subcellular imaging | 4 |

# Research Tasks

## gene-level tasks
1. gene spatial pattern classification (又称subcellular localization)
- baselines:
    - Bento
    - ELLA
    - SPRAWL
- 只有高分辨率数据可以做
- datasets:
    - Human Lung Cancer Tissue CosMx
    - NIH/3T3 seqFISH+
    - U2-OS cells merFISH

2. perturbation prediction
最近炒的很火的virtual cell概念。
- baselines:
    - scFoundation (在embedding基础上加GEARS模型)
    - STATE
- 需要有扰动前后的对照数据基因表达, 前述数据都不满足

## cell-level tasks
1. cell annotation (又称cell type classification)
- baselines:
    - TOSICA, cell2location, scSeudoMap, TACCO
- datasets:
    - MOp merFISH
    - Human breast cancer xenium
    - AD STARmap PLUS
    - Human Lung Cancer Tissue CosMx

2. gene imputation
- baselines:
    - Tangram, gimVI, SpaGE, SpotDiff, stDiff, stAI
- datasets:
    - 所有data都可以做
- 有的baseline是为scRNA-seq数据设计的，有的是为低分辨率ST数据设计的，有的是为低分辨率ST数据，但用了scRNA-seq数据作为额外信息

3. cross-omics translation
- baselines:
    - BABEL, cTP-net, JAMIE, Polarbear, sciPENN
- datasets:
    - AD STARmap PLUS
    - Human breast cancer 

## Task Summary Table

| Task | Baseline | 描述 | 实现情况 | Baseline来源 | 
|------|----| --- | --- | --- |
| gene spatial pat cls | Bento |  | 没写，但对这篇paper比较了解 | [Genome Bio-24] Bento: a toolkit for subcellular analysis of spatial transcriptomics data |
| gene spatial pat cls | ELLA | | 没写，这个月要写 | [arxiv-24] ELLA: Modeling Subcellular Spatial Variation of Gene Expression within Cells in High-Resolution Spatial Transcriptomics |
| gene spatial pat cls | SPRAWL | | 没写，这个月要写 | [comp & system bio-23] Statistical analysis supports pervasive RNA subcellular localization and alternative 3’ UTR regulation |
| perturbation pred | scFoundation+GEARS | | 没写，但对这篇paper比较了解 | [NM-24] Large-scale foundation model on single-cell transcriptomics |
| perturbation pred | STATE | | 没写 | Arc institute |
| cell ann | TOSICA | | 没写，这周要写 | [NC-23] Transformer for one stop interpretable cell type annotation |
| cell ann | cell2location | | 没写，这周要写 | [NBT-22] Cell2location maps fine-grained cell types in spatial transcriptomics |
| cell ann | scSeudoMap | | 没写，这周要写 | [Genome Med-23] spSeudoMap: cell type mapping of spatial transcriptomics using unmatched single-cell RNA-seq data |
| cell ann | TACCO | | 没写，这周要写 | [NBT-23] TACCO unifies annotation transfer and decomposition of cell identities for single-cell and spatial omics | 
| gene imp | Tangram | | 写了也跑了效果没问题 | [NM-21] Deep learning and alignment of spatially resolved single-cell transcriptomes with Tangram | 
| gene imp | gimVI | | 写了也跑了效果没问题 | [ICLR workshop-19] A joint model of unpaired data from scRNA-seq and spatial transcriptomics for imputing missing gene expression measurements |
| gene imp | SpaGE | | 写了也跑了效果没问题 | [Nucleic Acids Research-20] SpaGE: Spatial Gene Enhancement using scRNA-seq |
| gene imp | SpotDiff | | 写了也跑了效果没问题 | [AAAI-25] SpotDiff: Spatial Gene Expression Imputation Diffusion with Single-Cell RNA Sequencing Data Integration |
| gene imp | stAI | | 写了也跑了但是效果没达到paper | [Nucleic Acids Research-25] |
| gene imp | stDiff | | 写了也跑了但是效果没达到paper | [Briefings in Bioinformatics-24] |
| cross-omics | BABEL | | Zhikang写了也跑了效果没问题 | [Proc Natl Acad Sci-21] BABEL enables cross-modality translation between multiomic profiles at single-cell resolution |
| cross-omics | cTP-net | | Zhikang写了也跑了效果没问题 | [NC-20] Surface protein imputation from single cell transcriptomes by deep neural networks |
| cross-omics | JAMIE | | Zhikang写了也跑了效果没问题 | [NMI-23] Joint variational autoencoders for multimodal imputation and embedding |
| cross-omics | Polarbear | | Zhikang写了也跑了效果没问题 | [J Comput Biol-22] Multimodal Single-Cell Translation and Alignment with Semi-Supervised Learning |
| cross-omics | sciPENN | | Zhikang写了也跑了效果没问题 | [NMI-22] A multi-use deep learning method for CITE-seq and single-cell RNA-seq data integration with cell surface protein prediction and imputation |


## Spatial task: Gene spatial pattern cls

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