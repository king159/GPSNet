"""Check prepared split inventories and sample them through GPSNet's data loader."""

import argparse
import gc
import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import torch
from omegaconf import OmegaConf

from src.data.data_reader import SpatialGeneDataset


def validate_split(root, name, split):
    folder = root / f"{name}_{split}"
    manifest = json.loads((folder / "manifest.json").read_text())
    assert manifest["complete"], f"Incomplete split: {folder}"
    config = OmegaConf.create({
        "name": name, "knn": manifest["k"],
        "data_path": [str(folder / f"{name}_{split}_cells.parquet")],
    })
    dataset = SpatialGeneDataset(config)
    table = dataset.table
    cell_ids = table["cell_id"].to_pylist()
    counts = table["molecule_count"].to_numpy()
    assert len(set(cell_ids)) == len(dataset) == manifest["cells"]
    assert int(counts.sum()) == manifest["molecules"]
    assert (counts > 0).all()
    expected_files = {f"{name}_{split}_spots_{cell_id}.parquet" for cell_id in cell_ids}
    actual_files = {path.name for path in folder.glob(f"{name}_{split}_spots_*.parquet")}
    assert actual_files == expected_files, f"Spot file inventory mismatch: {folder}"
    assert not list(folder.glob("*.tmp")), f"Unfinished files: {folder}"
    classes, genes = len(manifest["classes"]), manifest["vocabulary_size"]
    assert pc.all(pc.equal(pc.list_value_length(table["multi_label"]), genes * classes)).as_py()
    assert pc.all(pc.equal(pc.list_value_length(table["reference_valid"]), genes)).as_py()
    labels = pc.list_flatten(table["multi_label"])
    assert pc.all(pc.is_in(labels, value_set=pa.array([0, 1], type=labels.type))).as_py()

    # Include short cells (padding), large cells, and cells throughout the file.
    indices = sorted({0, len(dataset) // 2, len(dataset) - 1, int(counts.argmin()), int(counts.argmax())})
    sampled = []
    for index in indices:
        gene_ids, coords, target, knn = dataset[index]
        n = len(gene_ids)
        assert n == counts[index]
        assert coords.shape == (n, 2) and torch.isfinite(coords).all()
        assert target.shape == (genes, classes)
        assert ((gene_ids >= 0) & (gene_ids < genes)).all()
        assert knn.shape == (n, manifest["k"])
        neighbors = knn.numpy()
        assert ((neighbors >= -1) & (neighbors < n)).all()
        assert (neighbors != np.arange(n)[:, None]).all()
        assert ((neighbors >= 0).sum(axis=1) == min(n - 1, manifest["k"])).all()
        spots = pq.read_table(folder / f"{name}_{split}_spots_{cell_ids[index]}.parquet")
        assert np.array_equal(gene_ids.numpy(), spots["gene_id"].to_numpy())
        xy = np.column_stack([spots[key].to_numpy() for key in ["x", "y"]])
        # Independently compare a few KNN rows with brute-force distances.
        for row in sorted({0, n // 2, n - 1}):
            chosen = neighbors[row][neighbors[row] >= 0]
            assert len(np.unique(chosen)) == len(chosen)
            if len(chosen):
                distances = ((xy - xy[row]) ** 2).sum(axis=1)
                distances[row] = np.inf
                cutoff = np.partition(distances, len(chosen) - 1)[len(chosen) - 1]
                assert np.all(distances[chosen] <= cutoff + 1e-10)
        raw = np.column_stack([spots[key].to_numpy() for key in ["x_raw", "y_raw"]])
        metadata = table.slice(index, 1).to_pylist()[0]
        if n > 1:
            expected = (raw - metadata["coordinate_mean"]) / (np.asarray(metadata["coordinate_std"]) + 1e-8)
            assert np.allclose(xy, expected, rtol=1e-10, atol=1e-10)
        if name == "Lung":
            expected = np.zeros((genes, classes), dtype=np.int64)
            molecule_labels = np.column_stack([spots[key].to_numpy() for key in manifest["classes"]])
            np.maximum.at(expected, gene_ids.numpy(), molecule_labels)
            assert np.array_equal(target.numpy(), expected)
        batch = dataset.collate_fn([dataset[index], dataset[indices[0]]])
        assert batch[0].shape[0] == 2 and batch[2].shape == (2, genes, classes)
        assert int(batch[3].sum()) == n + counts[indices[0]]
        sampled.append(cell_ids[index])
        del batch, spots, gene_ids, coords, target, knn
    result = {
        "dataset": name, "split": split, "cells": len(dataset),
        "molecules": int(counts.sum()), "sampled_cells": sampled,
        "file_inventory_checked": True, "loader_and_collator_checked": True,
        "normalization_and_knn_checked": True, "passed": True,
    }
    fovs = set(table["fov"].to_pylist())
    return result, set(cell_ids), fovs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("kongzhuan"))
    parser.add_argument("--datasets", nargs="+", choices=["NIH3T3", "U2OS", "Lung"], default=["NIH3T3", "U2OS", "Lung"])
    args = parser.parse_args()
    path = args.root / "validation_report.json"
    report = json.loads(path.read_text()) if path.exists() else {}
    for name in args.datasets:
        previous = []
        results = []
        for split in ["train", "val", "test"]:
            result, cells, fovs = validate_split(args.root, name, split)
            for previous_cells, previous_fovs in previous:
                assert not (cells & previous_cells), f"Cell leakage: {name}/{split}"
                assert not (fovs & previous_fovs), f"FOV leakage: {name}/{split}"
            previous.append((cells, fovs))
            results.append(result)
            print(json.dumps(result), flush=True)
            gc.collect()
        report[name] = {"splits": results, "cell_and_fov_splits_disjoint": True}
        path.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
