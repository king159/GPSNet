# high resolution spatial omics datasets

## Research Tasks

### Brain Tissue Studies
- **Cortex, subventricular zone, and olfactory bulb**: Successfully mapped spatial cell atlases across different mouse brain regions
- **Cell type identification**: Unbiased identification of cell classes and their spatial organization
- **Subcellular localization**: Revealed mRNA localization patterns within cells

### Cell-Cell Communication
- **Ligand-receptor pairs**: Discovered molecular communication networks between neighboring cells
- **Spatial proximity analysis**: Analyzed spatial contact frequencies between different cell types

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
- 处理code: 


## Dataset Summary Table

| Dataset | Molecules | Cells | Genes | Samples | Slices | Cell Types | Cell Subtypes | Tissue | Technology | Condition | Species | Source Paper | Spatial Patterns |
|---------|-----------|-------|-------|---------|--------|------------|---------------|--------|------------|-----------|---------|--------------|-------------------|
| 3T3 cells | 4,680,210 | 179 | 3,726 | 1 | 17 | - | - | NIH/3T3 fibroblast cells | seqFISH+ | Other | Mus musculus | Eng et al. Nature 2019 | 5 |
| U2OS cells | 15,294,772 | 1,022 | 130 | 1 | 70 | - | - | U2-OS cells | MERFISH | Other | Homo sapiens | Bento toolkit paper | 5 |
| MOp_mouse1_sample1 | 17,130,008 | 37,885 | 252 | 1 | 7 | 4 | 24 | Brain | MERFISH | Other | Mus musculus | Mouse primary motor cortex MERFISH | - |
| Xenium_hbc_Sample1_Rep1 | 42,433,535 | 167,780 | 313 | 1 | - | 20 | - | Breast | Xenium | Cancer | Homo sapiens | Tumor microenvironment mapping | - |
| Xenium_hbc_Sample1_Rep2 | 31,850,389 | 118,711 | 313 | 1 | - | - | - | Breast | Xenium | Cancer | Homo sapiens | Tumor microenvironment mapping | - |
| CosMx_Lung5_Rep1 | 37,226,610 | 100,322 | 980 | 1 | 30 | - | - | Lung | CosMx SMI | Cancer | Homo sapiens | High-plex subcellular imaging | 4 |

## Impact and Significance

- **Transcriptome-scale spatial profiling**: Enabling comprehensive gene expression analysis in spatial context
- **Discovery-driven research**: Facilitating unbiased exploration of biological processes in situ
- **Multi-scale analysis**: From subcellular localization to tissue-level organization
- **Disease understanding**: Providing spatial context to disease mechanisms and progression
