"""Build GPSBench's per-cell Lung inputs from the downloaded FOV shards."""

import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pyarrow.parquet as pq


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.prepare_hf_dataset import SPLITS, bounded_map, write_cell
from src.data.gene2int import LUNG_GENE2INT


CLASSES = ["Nuclear", "Membrane", "Cytoplasmic"]


def materialize_cell(args, output, split, group, reference):
    cell_id = reference["cell_id"]
    genes = group["gene"].map(LUNG_GENE2INT)
    if genes.isna().any() or len(genes) != reference["molecule_count"]:
        raise ValueError(f"Vocabulary or molecule count mismatch for {cell_id}")
    gene_ids = genes.to_numpy(dtype=np.int32)
    labels = group[CLASSES].to_numpy()
    if not np.isin(labels, [0, 1]).all():
        raise ValueError(f"Nonbinary compartment flags for {cell_id}")
    target = np.zeros((len(LUNG_GENE2INT), len(CLASSES)), dtype=np.int8)
    np.maximum.at(target, gene_ids, labels.astype(np.int8))
    if target.ravel().tolist() != reference["multi_label"]:
        raise ValueError(f"Compartment reference mismatch for {cell_id}")
    row = write_cell(
        args, "Lung", split, output, cell_id, group, gene_ids, target,
        np.ones(len(LUNG_GENE2INT), dtype=bool), reference["fov"],
        reference["cell_shape"], reference["nucleus_shape"],
    )
    if row != reference:
        raise ValueError(f"Reconstructed cell metadata mismatch for {cell_id}")


def materialize_split(snapshot, split, workers):
    key = f"Lung_{split}"
    output = snapshot / "data" / key
    staging = snapshot / "staging" / "Lung"
    cells_path = output / f"{key}_cells.parquet"
    manifest = json.loads((output / "manifest.json").read_text())
    if (manifest["dataset"], manifest["split"], manifest["k"], manifest["classes"]) != ("Lung", split, 256, CLASSES):
        raise ValueError(f"Unexpected GPSBench split manifest: {output}")
    fovs = manifest["fovs"]
    if len(fovs) != len(set(fovs)) or any(not fov.isdecimal() for fov in fovs):
        raise ValueError(f"Invalid FOV inventory: {output}")

    args = SimpleNamespace(k=manifest["k"])
    total_cells = total_molecules = 0
    with ThreadPoolExecutor(max_workers=workers) as executor:
        for fov in fovs:
            points = pq.read_table(staging / f"fov_{fov}.parquet").to_pandas(categories=["gene", "cell_index", "CellComp"])
            indices = points.groupby("cell_index", observed=True, sort=False).indices
            references = pq.read_table(cells_path, filters=[("fov", "=", fov)]).to_pylist()
            if list(indices) != [row["cell_id"] for row in references]:
                raise ValueError(f"Molecule and cell table inventories differ for {key} FOV {fov}")

            def export(row):
                materialize_cell(args, output, split, points.iloc[indices[row["cell_id"]]], row)

            for _ in bounded_map(executor, export, references, workers * 2):
                pass
            total_cells += len(references)
            total_molecules += len(points)
            print(f"{key} FOV {fov}: {len(references):,} cells materialized", flush=True)
    if (total_cells, total_molecules) != (manifest["cells"], manifest["molecules"]):
        raise ValueError(f"Reconstructed split totals differ for {key}")
    print(f"{key}: {total_cells:,} cells, {total_molecules:,} molecules", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", type=Path, required=True, help="GPSBench download directory.")
    parser.add_argument("--splits", nargs="+", choices=SPLITS, default=SPLITS)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    for split in args.splits:
        materialize_split(args.snapshot, split, args.workers)


if __name__ == "__main__":
    main()
