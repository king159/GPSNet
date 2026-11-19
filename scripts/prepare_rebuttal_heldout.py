"""Build gene-disjoint inputs from raw Lung xy, never using labels to select genes/RNAs."""
import argparse
import hashlib
import json
import sys
from pathlib import Path


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pyarrow.parquet as pq
from numpy.lib.format import open_memmap

from scripts.prepare_hf_dataset import knn_without_self
from src.data.gene2int import LUNG_GENE2INT
from src.rebuttal.heldout import ROOT, SPLIT_SALT, gene_partition
from src.rebuttal.runner import atomic_json


def prepare(root):
    root.mkdir(parents=True, exist_ok=True)
    names = {v: k for k, v in LUNG_GENE2INT.items()}
    original = Path("outputs/rebuttal/cache")
    train_counts = np.load(original / "Lung_train/counts.npy", mmap_mode="r")
    seen, held = gene_partition(train_counts, names)
    partition = {
        "dataset": "Lung", "version": 1, "hash_salt": SPLIT_SALT,
        "split_rule": "SHA256(salt:canonical_gene_name); first floor(20% of training-observed genes)",
        "split_uses_localization_labels": False, "seen_ids": seen, "heldout_ids": held,
        "seen_genes": [names[g] for g in seen], "heldout_genes": [names[g] for g in held],
        "eligible_genes": len(seen) + len(held), "fraction": 0.2,
        "training_seeds": [42, 137, 2026], "fixed_gene_partitions": 1,
        "classes": ["Nuclear", "Membrane", "Cytoplasmic"],
    }
    path = root / "partition.json"
    if path.exists():
        assert json.loads(path.read_text()) == partition, "Existing partition differs."
    else:
        atomic_json(path, partition)
    print(json.dumps({"eligible_genes": partition["eligible_genes"], "heldout_genes": len(held), "seen_genes": len(seen)}), flush=True)
    fov_sets = {}
    for split in ("train", "val", "test"):
        meta = json.loads((original / f"Lung_{split}/metadata.json").read_text())
        fov_sets[split] = set(meta["fovs"])
    assert not (fov_sets["train"] & fov_sets["val"] or fov_sets["train"] & fov_sets["test"] or fov_sets["val"] & fov_sets["test"])

    for split in ("train", "val"):
        cache = original / f"Lung_{split}"
        out = root / "data" / split
        out.mkdir(parents=True, exist_ok=True)
        if (out / "complete.json").exists():
            print("Already prepared", split, flush=True)
            continue
        meta = json.loads((cache / "metadata.json").read_text())
        old_counts = np.load(cache / "counts.npy", mmap_mode="r")
        retained = np.asarray(old_counts).copy()
        retained[:, held] = 0
        valid = np.flatnonzero(retained.sum(axis=1, dtype=np.int64) > 0)
        counts = retained[valid]
        del retained
        cells = [meta["cell_ids"][i] for i in valid]
        fovs = [meta["fovs"][i] for i in valid]
        offsets = np.concatenate([[0], np.cumsum(counts.sum(axis=1, dtype=np.int64))])
        n = int(offsets[-1])
        np.save(out / "counts.npy", counts)
        np.save(out / "offsets.npy", offsets)
        labels = open_memmap(out / "labels.npy", mode="w+", dtype=np.int8, shape=(len(cells), 960, 3))
        labels[:] = 0
        original_labels = np.load(cache / "labels.npy", mmap_mode="r")
        for lo in range(0, len(cells), 1024):
            rows = valid[lo:lo + 1024]
            labels[lo:lo + len(rows), seen] = original_labels[rows[:, None], np.asarray(seen)[None, :]]
        labels.flush()
        xy_out = open_memmap(out / "coords.npy", mode="w+", dtype=np.float32, shape=(n, 2))
        genes_out = open_memmap(out / "genes.npy", mode="w+", dtype=np.int16, shape=(n,))
        graph_out = open_memmap(out / "knn.npy", mode="w+", dtype=np.int16, shape=(n, 256))
        normalization = open_memmap(out / "normalization.npy", mode="w+", dtype=np.float64, shape=(len(cells), 2, 2))
        lookup = {str(c): i for i, c in enumerate(cells)}
        done = np.zeros(len(cells), dtype=bool)
        for fov in sorted(set(fovs), key=int):
            frame = pq.read_table(
                f"data/gpsnet_staging/Lung/fov_{fov}.parquet",
                columns=["cell_index", "gene", "x_global_px", "y_global_px"],
            ).to_pandas()
            gid = frame["gene"].astype(str).map(LUNG_GENE2INT)
            selected = gid.isin(seen)
            frame = frame.loc[selected].copy()
            frame["gene_id"] = gid[selected].astype(np.int16)
            for cell, cloud in frame.groupby("cell_index", observed=True, sort=False):
                if str(cell) not in lookup:
                    continue
                i = lookup[str(cell)]
                assert not done[i]
                genes = cloud["gene_id"].to_numpy(dtype=np.int16)
                raw = cloud[["x_global_px", "y_global_px"]].to_numpy(dtype=np.float64)
                np.testing.assert_array_equal(np.bincount(genes, minlength=960), counts[i])
                assert not np.isin(genes, held).any()
                if len(raw) > 1:
                    mean, std = raw.mean(axis=0), raw.std(axis=0)
                    xy = (raw - mean) / (std + 1e-8)
                else:
                    mean, std, xy = np.zeros(2), np.ones(2), raw
                assert len(raw) < np.iinfo(np.int16).max
                knn = knn_without_self(xy, 256)
                assert not np.any(knn == np.arange(len(raw))[:, None])
                lo, hi = offsets[i:i + 2]
                xy_out[lo:hi], genes_out[lo:hi], graph_out[lo:hi] = xy, genes, knn
                normalization[i] = np.stack([mean, std])
                done[i] = True
            print(json.dumps({"split": split, "fov": fov, "cells_prepared": int(done.sum()), "cells_total": len(cells)}), flush=True)
            del frame
        assert done.all(), "Missing retained cells in raw source."
        for a in (xy_out, genes_out, graph_out, normalization):
            a.flush()
        metadata = {
            "dataset": "Lung", "split": split, "cell_ids": cells, "fovs": fovs,
            "original_cell_indices": valid.tolist(), "molecules": np.diff(offsets).tolist(),
            "classes": partition["classes"],
            "coordinate_rule": "Recompute per-axis mean/std after gene exclusion; singleton unchanged.",
            "source_fields": ["cell_index", "gene", "x_global_px", "y_global_px"],
        }
        atomic_json(out / "metadata.json", metadata)
        files = ["counts.npy", "labels.npy", "coords.npy", "genes.npy", "knn.npy", "normalization.npy", "offsets.npy", "metadata.json"]
        digests = {}
        for name in files:
            h = hashlib.sha256()
            with (out / name).open("rb") as stream:
                for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
                    h.update(chunk)
            digests[name] = h.hexdigest()
        audit = {
            "complete": True, "split": split, "cells": len(cells), "original_cells": len(meta["cell_ids"]),
            "excluded_empty_cells": len(meta["cell_ids"]) - len(cells),
            "retained_molecules": n, "excluded_molecules": int(old_counts.sum(dtype=np.int64)) - n,
            "present_seen_pairs": int((counts > 0).sum()), "heldout_present_pairs": 0,
            "seen_class_support": np.asarray(labels)[counts > 0].sum(0).tolist(),
            "fovs": sorted(set(fovs)), "sha256": digests,
        }
        atomic_json(out / "complete.json", audit)
        print(json.dumps({k: v for k, v in audit.items() if k != "sha256"}), flush=True)
    atomic_json(root / "data/complete.json", {"complete": True, "partition_sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "splits": ["train", "val"]})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=ROOT)
    args = parser.parse_args()
    prepare(args.root)
