<h1 align="center">GPSBench: Subcellular Gene Spatial Pattern Classification</h1>

<p align="center">GPSBench evaluates gene-level RNA localization from molecular point clouds across seqFISH+, MERFISH, and CosMx imaging data.</p>

<p align="center">
  <a href="https://personal-page.wjh.app/GPSNet/">Project page</a> ·
  <a href="https://github.com/king159/GPSNet">Code</a>
</p>

## Dataset overview

Each task has a separate gene vocabulary and label set. Train, validation,
and test fields of view are disjoint and shared across methods and seeds.
The Hugging Face Dataset Viewer shows one row per cell.
[File inventory](https://huggingface.co/datasets/king159/GPSBench/blob/main/manifest.json) · [Download and preparation](https://github.com/king159/GPSNet#-data-preparation)

## Attribution and terms

NIH/3T3 and U-2 OS use Bento reference labels and retain molecules from
vocabulary-matched cell–gene pairs with finite references and at least one
positive Bento pattern. The Bento distributions are available under the MIT
license. [Eng et al.](https://doi.org/10.1038/s41586-019-1049-y) · [Mah et al.](https://doi.org/10.1186/s13059-024-03217-7) · [Bento data and license](https://figshare.com/articles/dataset/Bento_spatial_AnnData_formatted_datasets/15109236)

**Modified CosMx data.** We modified the NanoString CosMx SMI Lung5 Rep1 data for GPSBench. The Lung split files were organized by field of view. The model input conversion excluded unassigned transcripts and out-of-vocabulary probes, indexed the retained vocabulary, normalized the two spatial coordinates per cell and computed neighbors. The benchmark aggregates the original transcript compartment flags into cell–gene labels and retains the split files’ boundary metadata and original coordinate frames. Use of the Lung subset is subject to the original NanoString data agreement for non-commercial use. [NanoString](https://www.nanostring.com/) · [Lung5 Rep1 source data](https://brukerspatialbiology.com/resources/smi-ffpe-dataset-lung5-rep1-data/) · [He et al.](https://doi.org/10.1038/s41587-022-01483-z) · [Original NanoString data agreement](https://zenodo.org/records/15487520/files/NanoString_Data_License_Agreement.pdf) · [Agreement deposit record](https://zenodo.org/records/15487520)

The benchmark inputs derive from the fixed [st-data-distil snapshot](https://huggingface.co/datasets/IcecreamArtist/st-data-distil/tree/999c83feb172fbfcb12df1cb3fcb13f30f01a856).

<!-- Detailed documentation for the GPSNet repository -->

## Sources and reference labels

| Task | Platform and specimen | Genes | Reference labels in index order |
| --- | --- | ---: | --- |
| `NIH3T3` | seqFISH+, mouse NIH/3T3 fibroblasts | 3,721 | `cell_edge`, `cytoplasmic`, `nuclear`, `nuclear_edge` |
| `U2OS` | MERFISH, human U-2 OS cells | 130 | `cell_edge`, `cytoplasmic`, `nuclear`, `nuclear_edge` |
| `Lung` | CosMx SMI, human NSCLC tissue (Lung5 Rep1) | 960 | `Nuclear`, `Membrane`, `Cytoplasmic` |

- NIH/3T3 was measured by Eng et al. GPSBench uses the retained vocabulary from the Bento-derived processing of the original 10,000-gene assay. [Eng et al.](https://doi.org/10.1038/s41586-019-1049-y) · [Bento data](https://doi.org/10.6084/m9.figshare.15109236.v2)
- The U-2 OS experiment and Bento processing are described by Mah et al. The original experiment measured 130 genes and five blank controls. [Mah et al.](https://doi.org/10.1186/s13059-024-03217-7) · [Bento data](https://doi.org/10.6084/m9.figshare.15109236.v2)
- The Lung assay uses the vendor’s 960-target NSCLC panel. Each cell–gene reference is the union of the three compartment flags on that gene’s assigned transcripts. The processed counts exclude negative-control probes and the three cells containing only those probes. [He et al.](https://doi.org/10.1038/s41587-022-01483-z) · [Bruker Lung5 Rep1 source data](https://brukerspatialbiology.com/resources/smi-ffpe-dataset-lung5-rep1-data/)

NIH/3T3 and U-2 OS retain only molecules in vocabulary-matched cell–gene pairs with finite references and at least one positive Bento pattern. This filtering conditions the benchmark on the supplied labels. Reference-label agreement measures agreement with the respective computation or compartment source. The GPSNet repository documents the separate human-consensus and strict gene-holdout protocols, which use additional preparation.

## Files and use

- `data/<task>_<split>/<task>_<split>_cells.parquet` contains one row per cell. `multi_label` is flattened in gene-major order with the class order above. `reference_valid` flags each gene’s source-reference validity. `fov`, counts, boundary shapes and coordinate normalization statistics are also included. `val` in file names corresponds to `validation` on Hugging Face.
- `vocabularies/<task>.json` lists the gene symbols in model index order. Each split’s `manifest.json` records counts, classes, filtering and source revision.
- `spots/<task>_<split>/*.tar` contains the per-cell Parquet files for NIH/3T3 and U-2 OS. Each spot row includes a gene symbol and ID, normalized `x` and `y`, raw `x_raw` and `y_raw`, and 256 nearest-neighbor row indices in the same cell. Neighbors exclude the spot itself and use `-1` for padding.
- `staging/Lung/fov_<fov>.parquet` contains the filtered Lung molecules with their cell IDs, gene symbols, global and local pixels, `z`, and compartment flags. The GPSNet materializer reconstructs the per-cell Parquet layout and computes the normalized coordinates and 256-neighbor cache. Lung boundary shapes originate from the split annotations in FOV-local pixels, and some are null.
- The root `manifest.json` identifies the input revision, included splits, and archive files. `checksums.sha256` verifies the files in a downloaded snapshot.

With Hugging Face Datasets installed, inspect cell metadata with
`datasets.load_dataset("king159/GPSBench", "NIH3T3", split="train")`.
Download the full bundle into a fresh directory, then verify the snapshot and
unpack the spot archives on Linux.

```python
from huggingface_hub import snapshot_download

snapshot_download(
    repo_id="king159/GPSBench",
    repo_type="dataset",
    local_dir="gpsbench",
    ignore_patterns=[".gitattributes"],
)
```

```bash
(
    set -e
    cd gpsbench
    sha256sum --check checksums.sha256
    if [ -d spots ]; then
        for archive in spots/*/*.tar; do
            tar -xf "$archive" -C data
        done
    fi
)
```

To prepare the Lung model inputs, run `PYTHONPATH=. python scripts/materialize_lung.py --snapshot /path/to/gpsbench` from the GPSNet checkout using `scripts/requirements-data.txt`. Use the resulting `data/` tree as the processed input root. Every `*_spots_<cell_id>.parquet` file sits beside its corresponding `*_cells.parquet`. The reference validity flags and the observed `gene_id` values let downstream code assess which cell–gene pairs are present and evaluable.
