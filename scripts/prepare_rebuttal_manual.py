"""Prepare public human consensus annotations with unfiltered known-gene inputs."""

import json
import sys
from pathlib import Path


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import anndata as ad
import h5py
import numpy as np
import pandas as pd
from anndata.io import read_elem

from scripts.prepare_hf_dataset import DATASETS, PATTERNS, knn_without_self, load_reference, source_path
from src.rebuttal.runner import atomic_json


ROOT = Path("outputs/rebuttal")
SOURCE = ROOT / "external_validation_search/bento_manual"


def main():
    data = pd.read_csv(SOURCE / "consensus_labels_600.csv")
    keys = ["dataset", "cell", "gene"]
    assert not (data.groupby(keys).nunique() > 1).any().any(), "Conflicting duplicate annotations."
    data = data.drop_duplicates(keys)  # 403 published rows, 380 unique cell-gene pairs.
    for dataset, label, filename in (
        ("NIH3T3", "seqfish", "seqfish_annot_gold.h5ad"),
        ("U2OS", "merfish", "merfish_annot_gold.h5ad"),
    ):
        out = ROOT / "manual_validation" / dataset / "data"
        out.mkdir(parents=True, exist_ok=True)
        if (out / "complete.json").exists():
            continue
        vocabulary = DATASETS[dataset][2]
        query = data.loc[data.dataset == label].copy()
        cells = sorted(query.cell.unique())
        assert all(cell.rsplit("-", 1)[1] == "0" for cell in cells)
        gold = ad.read_h5ad(SOURCE / filename)
        with h5py.File(source_path(Path("data/st-data-distil"), dataset, "train"), "r") as handle:
            all_points = read_elem(handle["uns"]["points"])
        points = all_points.loc[all_points.cell.isin(cells)].copy()
        del all_points

        # Validate cell identity using gene-coordinate matches, not cell-ID strings alone.
        def hashes(frame):
            frame = frame[["cell", "gene", "x", "y"]].copy()
            for col in ("cell", "gene"):
                frame[col] = frame[col].astype(str)
            for col in ("x", "y"):
                frame[col] = frame[col].astype(float).round(5)
            return pd.util.hash_pandas_object(frame, index=False).to_numpy()

        matching = np.isin(hashes(gold.uns["points"]), hashes(points))
        source_cells = set(points.cell.astype(str))
        verifiable = gold.uns["points"].cell.astype(str).isin(source_cells).to_numpy()
        assert matching[verifiable].all(), (
            dataset,
            "Public annotation coordinates do not match source",
            matching[verifiable].mean(),
        )
        known = points.loc[points.gene.isin(vocabulary)].copy()
        metadata = []
        for cell in cells:
            group = known.loc[known.cell == cell]
            if group.empty:
                continue
            xy = group[["x", "y"]].to_numpy(dtype=np.float64)
            mean, std = xy.mean(0), xy.std(0)
            coords = (xy - mean) / (std + 1e-8) if len(xy) > 1 else xy
            genes = group.gene.map(vocabulary).to_numpy(dtype=np.int64)
            counts = np.bincount(genes, minlength=len(vocabulary))
            np.savez_compressed(
                out / (cell + ".npz"),
                coords=coords.astype(np.float32),
                genes=genes,
                counts=counts,
                knn=knn_without_self(coords, 256),
                mean=mean,
                std=std,
            )
            metadata.append({"cell": cell, "fov": "0", "rna_count": len(genes)})
        available = {r["cell"] for r in metadata}
        obs, bento, valid = load_reference(source_path(Path("data/st-data-distil"), dataset, "val"), dataset)
        reference_indices = {str(cell): i for i, cell in enumerate(obs.index)}
        rows, excluded = [], []
        for _, row in query.iterrows():
            record = {"cell": row.cell, "gene": row.gene}
            reason = None
            if row.gene not in vocabulary:
                reason = "outside fixed model vocabulary"
            elif row.cell not in available:
                reason = "no assigned known-gene RNA cloud"
            else:
                cloud = np.load(out / (row.cell + ".npz"))
                if cloud["counts"][vocabulary[row.gene]] == 0:
                    reason = "annotated gene has no RNA in source cell"
            if reason:
                excluded.append(dict(**record, reason=reason))
                continue
            human = row[PATTERNS].to_numpy(dtype=np.int8)
            assert np.isin(human, [0, 1]).all()
            assert (human.sum() == 0) == bool(row["none"])
            gid = vocabulary[row.gene]
            record.update(gene_index=gid, human=human.tolist(), none=int(row["none"]), bento=None)
            if row.cell in reference_indices and valid[reference_indices[row.cell], gid]:
                record["bento"] = bento[reference_indices[row.cell], gid].tolist()
            rows.append(record)
        atomic_json(out / "annotations.json", rows)
        atomic_json(out / "cells.json", metadata)
        atomic_json(out / "excluded.json", excluded)
        manifest = {
            "dataset": dataset,
            "human_source": str(SOURCE / "consensus_labels_600.csv"),
            "human_unique_pairs_before_vocabulary_filter": len(query),
            "retained_pairs": len(rows),
            "excluded_pairs": len(excluded),
            "cells": len(metadata),
            "fov": "0",
            "matching_public_gold_coordinates_fraction_for_available_cells": float(matching[verifiable].mean()),
            "missing_source_cells": sorted(set(cells) - source_cells),
            "gold_molecules_in_missing_source_cells": int((~verifiable).sum()),
            "input_rule": "all assigned RNAs in the fixed model vocabulary, without human/Bento positive-label filtering",
            "none_rule": "none corresponds to four zero pattern targets",
            "class_order": PATTERNS,
            "human_class_support": np.asarray([r["human"] for r in rows]).sum(0).tolist(),
            "bento_available_pairs": sum(r["bento"] is not None for r in rows),
            "complete": True,
        }
        atomic_json(out / "complete.json", manifest)
        print(json.dumps(manifest), flush=True)


if __name__ == "__main__":
    main()
