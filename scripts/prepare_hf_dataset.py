"""Convert the st-data-distil snapshot to GPSNet Parquet files, preserving source splits.

Run from the repository root with PYTHONPATH=. and the preprocessing environment.
NIH3T3/U2OS retain cell-gene pairs with at least one of the four target patterns,
which reproduces the molecule totals in the paper. Unfiltered sources are retained.
"""

import argparse
import gc
import json
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import NamedTemporaryFile

import h5py
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from anndata.io import read_elem
from scipy.spatial import cKDTree

from src.data.gene2int import LUNG_GENE2INT, NIH3T3_GENE2INT, U2OS_GENE2INT


DATASETS = {
    "NIH3T3": ("NIH3T3", "seqfish+", NIH3T3_GENE2INT),
    "U2OS": ("U2OS", "merfish", U2OS_GENE2INT),
    "Lung": ("CosMx_Lung", "cosmx", LUNG_GENE2INT),
}
PATTERNS = ["cell_edge", "cytoplasmic", "nuclear", "nuclear_edge"]
SPLITS = ["train", "val", "test"]
CELL_SCHEMA = pa.schema([
    ("cell_id", pa.string()), ("multi_label", pa.list_(pa.int8())),
    ("reference_valid", pa.list_(pa.bool_())), ("fov", pa.string()),
    ("molecule_count", pa.int64()), ("gene_count", pa.int32()),
    ("cell_shape", pa.string()), ("nucleus_shape", pa.string()),
    ("coordinate_mean", pa.list_(pa.float64())), ("coordinate_std", pa.list_(pa.float64())),
])


def source_path(raw_root, dataset, split):
    folder, prefix, _ = DATASETS[dataset]
    suffix = "_pattern" if dataset == "Lung" else ""
    return raw_root / folder / f"{prefix}_{split}{suffix}.h5ad"


def load_reference(path, dataset):
    vocabulary = DATASETS[dataset][2]
    genes = [gene for gene, _ in sorted(vocabulary.items(), key=lambda item: item[1])]
    assert sorted(vocabulary.values()) == list(range(len(genes)))
    labels = ["nuclear", "membrane", "cytoplasmic"] if dataset == "Lung" else PATTERNS
    with h5py.File(path, "r") as handle:
        obs, var = read_elem(handle["obs"]), read_elem(handle["var"])
        obs.index = obs.index.astype(str)
        if not obs.index.is_unique:
            raise ValueError(f"Duplicate cell IDs: {path}")
        positions = var.index.get_indexer(genes)
        if (positions < 0).any():
            raise ValueError(f"Vocabulary genes missing from {path}")
        matrices = []
        valid = np.ones((len(obs), len(genes)), dtype=bool)
        for name in labels:
            layer = read_elem(handle["layers"][name])[:, positions]
            layer = layer.toarray() if hasattr(layer, "toarray") else np.asarray(layer)
            valid &= np.isfinite(layer)
            finite = layer[np.isfinite(layer)]
            if not np.isin(finite, [0, 1]).all():
                raise ValueError(f"Nonbinary reference layer {name}: {path}")
            matrices.append((layer > 0).astype(np.int8))
        references = np.stack(matrices, axis=-1)
    return obs, references, valid


def knn_without_self(coords, k):
    """Return local row indices, excluding self even when coordinates are tied."""
    n = len(coords)
    result = np.full((n, k), -1, dtype=np.int32)
    if n <= 1:
        return result
    _, neighbors = cKDTree(coords).query(coords, k=min(n, k + 1), workers=1)
    neighbors = np.asarray(neighbors).reshape(n, -1)
    allowed = neighbors != np.arange(n)[:, None]
    rank = np.cumsum(allowed, axis=1) - 1
    rows, columns = np.nonzero(allowed & (rank < min(k, n - 1)))
    result[rows, rank[rows, columns]] = neighbors[rows, columns]
    if not np.all((result >= 0).sum(axis=1) == min(k, n - 1)):
        raise ValueError("Unexpected KNN degree")
    if ((result >= n) | (result < -1)).any() or (result == np.arange(n)[:, None]).any():
        raise ValueError("Invalid KNN index or self-neighbor")
    return result


def bounded_map(executor, function, iterable, capacity):
    iterator = iter(iterable)
    pending = deque()
    for _ in range(capacity):
        item = next(iterator, None)
        if item is not None:
            pending.append(executor.submit(function, item))
    while pending:
        yield pending.popleft().result()
        item = next(iterator, None)
        if item is not None:
            pending.append(executor.submit(function, item))


def write_cell(args, dataset, split, output, cell_id, group, gene_ids, target, valid, fov, shape, nucleus):
    if Path(cell_id).name != cell_id:
        raise ValueError(f"Unsafe cell ID: {cell_id}")
    coordinate_columns = ["x_global_px", "y_global_px"] if dataset == "Lung" else ["x", "y"]
    raw_coords = group[coordinate_columns].to_numpy(dtype=np.float64)
    if not len(raw_coords) or not np.isfinite(raw_coords).all():
        raise ValueError(f"Empty/nonfinite coordinates: {cell_id}")
    if len(group) > 1:
        mean, std = raw_coords.mean(axis=0), raw_coords.std(axis=0)
        normalized = (raw_coords - mean) / (std + 1e-8)
    else:
        mean, std = np.zeros(2), np.ones(2)
        normalized = raw_coords.copy()
    spot_path = output / f"{dataset}_{split}_spots_{cell_id}.parquet"
    reusable = False
    if spot_path.exists():
        existing = pq.ParquetFile(spot_path)
        if existing.metadata.num_rows == len(group) and existing.schema_arrow.field("knn_indices").type.list_size == args.k:
            previous = existing.read(columns=["x", "y", "gene_id"])
            reusable = (
                np.array_equal(previous["gene_id"].to_numpy(), gene_ids)
                and np.array_equal(previous["x"].to_numpy(), normalized[:, 0])
                and np.array_equal(previous["y"].to_numpy(), normalized[:, 1])
            )
    if not reusable:
        neighbors = knn_without_self(normalized, args.k)
        fields = {
            "x": pa.array(normalized[:, 0]), "y": pa.array(normalized[:, 1]),
            "gene": pa.array(group["gene"].astype(str).tolist()), "gene_id": pa.array(gene_ids),
            "knn_indices": pa.FixedSizeListArray.from_arrays(pa.array(neighbors.reshape(-1)), args.k),
            "x_raw": pa.array(raw_coords[:, 0]), "y_raw": pa.array(raw_coords[:, 1]),
        }
        if dataset == "Lung":
            for name in ["x_local_px", "y_local_px", "z", "CellComp", "Nuclear", "Membrane", "Cytoplasmic", "Extracellular"]:
                fields[name] = pa.array(group[name])
        elif "nucleus" in group:
            fields["nucleus"] = pa.array(group["nucleus"].astype(str).tolist())
        with NamedTemporaryFile(dir=output, suffix=".parquet.tmp", delete=False) as handle:
            temporary = Path(handle.name)
        try:
            pq.write_table(pa.table(fields), temporary, compression="zstd")
            temporary.replace(spot_path)
        finally:
            temporary.unlink(missing_ok=True)
    return {
        "cell_id": cell_id, "multi_label": target.reshape(-1).tolist(),
        "reference_valid": valid.tolist(), "fov": str(fov),
        "molecule_count": len(group), "gene_count": len(np.unique(gene_ids)),
        "cell_shape": shape, "nucleus_shape": nucleus,
        "coordinate_mean": mean.tolist(), "coordinate_std": std.tolist(),
    }


def audit_splits(raw_root):
    audit = {}
    for dataset in DATASETS:
        rows = {}
        for split in SPLITS:
            with h5py.File(source_path(raw_root, dataset, split), "r") as handle:
                obs = read_elem(handle["obs"])
            fov_key = "fov" if dataset == "Lung" else "batch"
            rows[split] = {
                "cells": obs.index.astype(str).tolist(),
                "fovs": sorted(obs[fov_key].astype(str).unique().tolist()),
            }
        for i, first in enumerate(SPLITS):
            for second in SPLITS[i + 1:]:
                for key in ["cells", "fovs"]:
                    overlap = set(rows[first][key]) & set(rows[second][key])
                    if overlap:
                        raise ValueError(f"{dataset} {first}/{second} {key} overlap: {overlap}")
        audit[dataset] = rows
    return audit


def prepare_split(args, dataset, split, shared_points, revision):
    if dataset == "Lung":
        return prepare_lung_split(args, split, revision)
    vocabulary = DATASETS[dataset][2]
    source = source_path(args.raw_root, dataset, split)
    output = args.output / f"{dataset}_{split}"
    output.mkdir(parents=True, exist_ok=True)
    completion = output / "manifest.json"
    fingerprint = {"revision": revision, "dataset": dataset, "split": split, "k": args.k, "format_version": 1}
    if completion.exists():
        existing = json.loads(completion.read_text())
        if any(existing.get(key) != value for key, value in fingerprint.items()):
            raise ValueError(f"Existing output uses different settings: {output}")
        print(f"Reusing completed {dataset}/{split}", flush=True)
        return existing

    obs, references, reference_valid = load_reference(source, dataset)
    classes = PATTERNS
    points_source = source_path(args.raw_root, dataset, "train")
    points = shared_points
    cell_column = "cell"

    # AnnData uns['points'] may retain molecules from every split. Explicitly
    # restrict by the current observation IDs before grouping or exporting.
    points = points.loc[points[cell_column].isin(obs.index) & points["gene"].isin(vocabulary)]
    grouped_indices = points.groupby(cell_column, observed=True, sort=False).indices
    if set(grouped_indices) != set(obs.index):
        raise ValueError(f"Some source cells have no usable molecules: {dataset}/{split}")
    cell_ids = obs.index.tolist()
    fov_column = "fov" if dataset == "Lung" else "batch"
    fovs = obs[fov_column].astype(str).tolist()
    shapes = obs["cell_shape"].astype(str).tolist()
    nuclei = obs["nucleus_shape"].astype(str).tolist()
    cell_schema = CELL_SCHEMA

    def export_cell(item):
        index, cell_id = item
        if Path(cell_id).name != cell_id:
            raise ValueError(f"Unsafe cell ID: {cell_id}")
        group = points.iloc[grouped_indices[cell_id]]
        gene_ids = group["gene"].map(vocabulary).to_numpy(dtype=np.int32)
        original_count = len(group)
        if dataset != "Lung":
            keep = reference_valid[index, gene_ids] & references[index, gene_ids].any(axis=1)
            group = group.iloc[np.flatnonzero(keep)]
            gene_ids = gene_ids[keep]
        if group.empty:
            raise ValueError(f"No molecules left after benchmark filtering: {dataset}/{split}/{cell_id}")
        target = np.zeros_like(references[index])
        present = np.unique(gene_ids)
        target[present] = references[index, present]
        row = write_cell(args, dataset, split, output, cell_id, group, gene_ids, target,
                         reference_valid[index], fovs[index], shapes[index], nuclei[index])
        return row, original_count - len(group), target.sum(axis=0, dtype=np.int64)

    cell_path = output / f"{dataset}_{split}_cells.parquet"
    temporary_cells = cell_path.with_suffix(".parquet.tmp")
    total_molecules = total_filtered = total_present = 0
    positives = np.zeros(len(classes), dtype=np.int64)
    genes_seen = set()
    buffer = []
    print(f"Preparing {dataset}/{split}: {len(obs):,} cells; K={args.k}", flush=True)
    with pq.ParquetWriter(temporary_cells, cell_schema, compression="zstd") as writer:
        with ThreadPoolExecutor(max_workers=args.workers) as executor:
            results = bounded_map(executor, export_cell, enumerate(cell_ids), args.workers * 2)
            for number, (row, filtered, class_counts) in enumerate(results, start=1):
                buffer.append(row)
                total_molecules += row["molecule_count"]
                total_present += row["gene_count"]
                total_filtered += filtered
                positives += class_counts
                # Label support tracks genes retained in the model inputs.
                targets = np.asarray(row["multi_label"]).reshape(len(vocabulary), len(classes))
                genes_seen.update(np.flatnonzero(targets.any(axis=1)).tolist())
                if len(buffer) >= 128:
                    writer.write_table(pa.Table.from_pylist(buffer, schema=cell_schema))
                    buffer.clear()
                if number % 1000 == 0 or number == len(cell_ids):
                    print(f"{dataset}/{split}: {number:,}/{len(cell_ids):,} cells; {total_molecules:,} molecules", flush=True)
        if buffer:
            writer.write_table(pa.Table.from_pylist(buffer, schema=cell_schema))
    temporary_cells.replace(cell_path)
    result = {
        **fingerprint, "reference_source": str(source), "molecule_source": str(points_source),
        "cells": len(cell_ids), "molecules": total_molecules, "present_cell_gene_pairs": total_present,
        "vocabulary_size": len(vocabulary), "genes_with_positive_labels": len(genes_seen),
        "classes": classes, "positive_cell_gene_pairs_per_class": positives.tolist(),
        "excluded_assigned_molecules_without_target_pattern": total_filtered,
        "filtering": "assigned cells and known genes" if dataset == "Lung" else "known genes with a finite reference and at least one positive target pattern in this cell",
        "normalization": "per-cell, per-axis (coordinate - mean) / (std + 1e-8); singletons unchanged",
        "coordinate_frame": "global pixels; local pixels also retained" if dataset == "Lung" else "source RNA coordinate frame",
        "boundary_frame": "FOV-local pixel coordinates" if dataset == "Lung" else "source RNA coordinate frame",
        "knn": "normalized coordinates; self excluded by row index; missing neighbors padded with -1",
        "fovs": sorted(set(fovs)), "cell_file": str(cell_path), "complete": True,
    }
    completion.write_text(json.dumps(result, indent=2) + "\n")
    return result


def stage_lung(args, revision):
    """Read the full molecule table in bounded chunks instead of unpickling GBs."""
    output = args.raw_root.parent / "gpsnet_staging" / "Lung"
    output.mkdir(parents=True, exist_ok=True)
    marker = output / "manifest.json"
    if marker.exists():
        result = json.loads(marker.read_text())
        if result.get("revision") != revision or not result.get("complete"):
            raise ValueError("Staging manifest does not match the requested snapshot")
        return output, result
    source = args.raw_root / "CosMx_Lung" / "cosmx_spatial_adata_with_boundaries.h5ad"
    counts, cells, writers = {}, {}, {}
    fields = ["fov", "cell_ID", "gene", "x_global_px", "y_global_px", "x_local_px", "y_local_px", "z",
              "CellComp", "Nuclear", "Membrane", "Cytoplasmic", "Extracellular"]
    try:
        with h5py.File(source, "r") as handle:
            spots = handle["uns"]["spots"]
            total = len(spots["fov"])
            for start in range(0, total, 250_000):
                stop = min(start + 250_000, total)
                columns = {}
                for name in fields:
                    dataset = spots[name]
                    columns[name] = dataset.asstr()[start:stop] if h5py.check_string_dtype(dataset.dtype) else dataset[start:stop]
                frame = pd.DataFrame(columns)
                frame = frame.loc[(frame["cell_ID"] != 0) & frame["gene"].isin(LUNG_GENE2INT)].copy()
                frame["cell_index"] = frame["fov"].astype(str) + "_" + frame["cell_ID"].astype(str)
                for fov, group in frame.groupby("fov", sort=False, observed=True):
                    fov = str(int(fov))
                    table = pa.Table.from_pandas(group, preserve_index=False)
                    if fov not in writers:
                        writers[fov] = pq.ParquetWriter(output / f"fov_{fov}.parquet.tmp", table.schema, compression="zstd")
                        counts[fov], cells[fov] = 0, set()
                    writers[fov].write_table(table)
                    counts[fov] += len(group)
                    cells[fov].update(group["cell_index"])
                if start % 2_000_000 == 0 or stop == total:
                    print(f"Lung staging: {stop:,}/{total:,} source molecules", flush=True)
    finally:
        for writer in writers.values():
            writer.close()
    for fov in writers:
        (output / f"fov_{fov}.parquet.tmp").replace(output / f"fov_{fov}.parquet")
    result = {"revision": revision, "source": str(source), "complete": True,
              "molecules_by_fov": counts, "cells_by_fov": {fov: len(values) for fov, values in cells.items()}}
    marker.write_text(json.dumps(result, indent=2) + "\n")
    print(f"Lung staging complete: {sum(counts.values()):,} molecules; {sum(result['cells_by_fov'].values()):,} cells", flush=True)
    return output, result


def prepare_lung_split(args, split, revision):
    output = args.output / f"Lung_{split}"
    output.mkdir(parents=True, exist_ok=True)
    completion = output / "manifest.json"
    fingerprint = {"revision": revision, "dataset": "Lung", "split": split, "k": args.k, "format_version": 2}
    if completion.exists():
        existing = json.loads(completion.read_text())
        if any(existing.get(key) != value for key, value in fingerprint.items()):
            raise ValueError(f"Existing output uses different settings: {output}")
        print(f"Reusing completed Lung/{split}", flush=True)
        return existing
    staging_root, staging = stage_lung(args, revision)
    source = source_path(args.raw_root, "Lung", split)
    # Keep the split files' boundary annotations. The full molecule H5AD has
    # different cell polygons and no nucleus shapes, so it is not a substitute.
    obs, references, _ = load_reference(source, "Lung")
    fovs = sorted(obs["fov"].astype(str).unique().tolist(), key=int)
    reference_index = {cell_id: i for i, cell_id in enumerate(obs.index)}
    expected_cells = sum(staging["cells_by_fov"][fov] for fov in fovs)
    expected_molecules = sum(staging["molecules_by_fov"][fov] for fov in fovs)
    classes = ["Nuclear", "Membrane", "Cytoplasmic"]
    validity = np.ones(len(LUNG_GENE2INT), dtype=bool)
    cell_path = output / f"Lung_{split}_cells.parquet"
    temporary_cells = cell_path.with_suffix(".parquet.tmp")
    total_cells = total_molecules = total_present = missing_boundaries = 0
    positives = np.zeros(3, dtype=np.int64)
    seen_cells, seen_genes, buffer = set(), set(), []
    print(f"Preparing Lung/{split}: {expected_cells:,} cells; {expected_molecules:,} molecules; K={args.k}", flush=True)
    with pq.ParquetWriter(temporary_cells, CELL_SCHEMA, compression="zstd") as writer:
        for fov in fovs:
            points = pq.read_table(staging_root / f"fov_{fov}.parquet").to_pandas(categories=["gene", "cell_index", "CellComp"])
            grouped_indices = points.groupby("cell_index", observed=True, sort=False).indices

            def export_cell(cell_id):
                group = points.iloc[grouped_indices[cell_id]]
                gene_ids = group["gene"].map(LUNG_GENE2INT).to_numpy(dtype=np.int32)
                target = np.zeros((len(LUNG_GENE2INT), 3), dtype=np.int8)
                molecule_labels = group[classes].to_numpy(dtype=np.int8)
                if not np.isin(molecule_labels, [0, 1]).all():
                    raise ValueError(f"Nonbinary molecule labels: {cell_id}")
                np.maximum.at(target, gene_ids, molecule_labels)
                source_index = reference_index.get(cell_id)
                shape = nucleus = None
                if source_index is not None:
                    if not np.array_equal(target, references[source_index]):
                        raise ValueError(f"Molecule/H5AD reference disagreement: Lung/{split}/{cell_id}")
                    shape, nucleus = obs.at[cell_id, "cell_shape"], obs.at[cell_id, "nucleus_shape"]
                    shape = None if pd.isna(shape) else str(shape)
                    nucleus = None if pd.isna(nucleus) else str(nucleus)
                row = write_cell(args, "Lung", split, output, str(cell_id), group, gene_ids, target,
                                 validity, fov, shape, nucleus)
                return row, target.sum(axis=0, dtype=np.int64), np.unique(gene_ids).tolist()

            with ThreadPoolExecutor(max_workers=args.workers) as executor:
                for row, class_counts, gene_ids in bounded_map(executor, export_cell, grouped_indices, args.workers * 2):
                    if row["cell_id"] in seen_cells:
                        raise ValueError(f"Duplicate output cell: {row['cell_id']}")
                    seen_cells.add(row["cell_id"])
                    seen_genes.update(gene_ids)
                    total_cells += 1
                    total_molecules += row["molecule_count"]
                    total_present += row["gene_count"]
                    missing_boundaries += row["cell_shape"] is None or row["nucleus_shape"] is None
                    positives += class_counts
                    buffer.append(row)
                    if len(buffer) >= 128:
                        writer.write_table(pa.Table.from_pylist(buffer, schema=CELL_SCHEMA))
                        buffer.clear()
                    if total_cells % 1000 == 0 or total_cells == expected_cells:
                        print(f"Lung/{split}: {total_cells:,}/{expected_cells:,} cells; {total_molecules:,} molecules", flush=True)
            points = grouped_indices = None
            gc.collect()
        if buffer:
            writer.write_table(pa.Table.from_pylist(buffer, schema=CELL_SCHEMA))
    if total_cells != expected_cells or total_molecules != expected_molecules:
        raise ValueError(f"Lung/{split} totals do not match staged data")
    temporary_cells.replace(cell_path)
    result = {
        **fingerprint, "reference_source": str(source), "molecule_source": staging["source"],
        "cells": total_cells, "molecules": total_molecules, "present_cell_gene_pairs": total_present,
        "vocabulary_size": len(LUNG_GENE2INT), "genes_present": len(seen_genes),
        "classes": classes, "positive_cell_gene_pairs_per_class": positives.tolist(),
        "filtering": "cell_ID != 0 and gene in the model vocabulary; original FOV split retained",
        "label_rule": "union of molecule-level Nuclear/Membrane/Cytoplasmic flags for each cell-gene pair",
        "cells_missing_boundary_metadata": int(missing_boundaries),
        "annotation_cells_without_assigned_known_genes": len(set(obs.index) - seen_cells),
        "normalization": "per-cell, per-axis (coordinate - mean) / (std + 1e-8); singletons unchanged",
        "coordinate_frame": "global pixels; local pixels and z also retained",
        "boundary_frame": "FOV-local pixel coordinates; null where not supplied",
        "knn": "normalized coordinates; self excluded by row index; missing neighbors padded with -1",
        "fovs": fovs, "cell_file": str(cell_path), "complete": True,
    }
    completion.write_text(json.dumps(result, indent=2) + "\n")
    return result


def audit_output_splits(output):
    audit = {}
    for dataset in DATASETS:
        rows = {}
        for split in SPLITS:
            path = output / f"{dataset}_{split}" / f"{dataset}_{split}_cells.parquet"
            if not path.exists():
                break
            table = pq.read_table(path, columns=["cell_id", "fov"])
            rows[split] = {"cells": table["cell_id"].to_pylist(), "fovs": sorted(set(table["fov"].to_pylist()))}
        if len(rows) != 3:
            continue
        for i, first in enumerate(SPLITS):
            for second in SPLITS[i + 1:]:
                for key in ["cells", "fovs"]:
                    if set(rows[first][key]) & set(rows[second][key]):
                        raise ValueError(f"Output split overlap: {dataset} {first}/{second} {key}")
        audit[dataset] = rows
    (output / "split_manifest.json").write_text(json.dumps(audit, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-root", type=Path, default=Path("data/st-data-distil"))
    parser.add_argument("--output", type=Path, default=Path("kongzhuan"))
    parser.add_argument("--datasets", nargs="+", choices=DATASETS, default=list(DATASETS))
    parser.add_argument("--splits", nargs="+", choices=SPLITS, default=SPLITS)
    parser.add_argument("--k", type=int, default=256)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    if args.k < 1 or args.workers < 1:
        parser.error("k and workers must be positive")
    args.output.mkdir(parents=True, exist_ok=True)
    download = json.loads((args.raw_root / "download_manifest.json").read_text())
    if not download.get("complete"):
        raise RuntimeError("Finish and verify the source download first.")
    audit = audit_splits(args.raw_root)
    (args.output / "source_split_manifest.json").write_text(json.dumps(audit, indent=2) + "\n")
    report = {"source_repo": download["repo"], "source_revision": download["revision"], "splits": []}
    for dataset in args.datasets:
        shared_points = None
        if dataset != "Lung":
            with h5py.File(source_path(args.raw_root, dataset, "train"), "r") as handle:
                shared_points = read_elem(handle["uns"]["points"])
        for split in args.splits:
            result = prepare_split(args, dataset, split, shared_points, download["revision"])
            report["splits"].append(result)
            (args.output / "preprocessing_report.json").write_text(json.dumps(report, indent=2) + "\n")
            gc.collect()
        del shared_points
        gc.collect()
    audit_output_splits(args.output)
    print("All requested splits prepared; see", args.output / "preprocessing_report.json", flush=True)


if __name__ == "__main__":
    main()
