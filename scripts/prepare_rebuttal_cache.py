"""Build compact count/label caches and inference-time U2OS boundary geometry."""

import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pyarrow.parquet as pq
import shapely

from src.data.gene2int import LUNG_GENE2INT
from src.rebuttal.data import CLASSES, VOCAB


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="+", choices=VOCAB, default=list(VOCAB))
    parser.add_argument("--lung-staging", type=Path, default=Path("data/gpsnet_staging/Lung"))
    args = parser.parse_args()
    for dataset in args.datasets:
        for split in ("train", "val", "test"):
            root = Path("kongzhuan") / f"{dataset}_{split}"
            target = Path("outputs/rebuttal/cache") / f"{dataset}_{split}"
            target.mkdir(parents=True, exist_ok=True)
            if (target / "complete.json").exists():
                print(dataset, split, "cached", flush=True)
                continue
            table = pq.read_table(root / f"{dataset}_{split}_cells.parquet")
            cells = table["cell_id"].to_pylist()
            labels = (
                table["multi_label"]
                .combine_chunks()
                .values.to_numpy()
                .reshape(len(cells), VOCAB[dataset], len(CLASSES[dataset]))
            )
            np.save(target / "labels.npy", labels)
            counts = np.zeros((len(cells), VOCAB[dataset]), dtype=np.int32)
            fovs = sorted(set(table["fov"].to_pylist()))
            staging_paths = [args.lung_staging / f"fov_{fov}.parquet" for fov in fovs]
            if dataset == "Lung" and all(path.is_file() for path in staging_paths):
                lookup = {cell: i for i, cell in enumerate(cells)}
                for path in staging_paths:
                    staging = pq.read_table(path, columns=["cell_index", "gene"]).to_pandas()
                    cell_ids = staging["cell_index"].astype(str).map(lookup)
                    genes = staging["gene"].astype(str).map(LUNG_GENE2INT)
                    valid = cell_ids.notna() & genes.notna()
                    np.add.at(
                        counts, (cell_ids[valid].to_numpy(dtype=np.int64), genes[valid].to_numpy(dtype=np.int64)), 1
                    )
            else:

                def count(i):
                    t = pq.read_table(
                        root / f"{dataset}_{split}_spots_{cells[i]}.parquet", columns=["gene_id"], use_threads=False
                    )
                    return i, np.bincount(t["gene_id"].to_numpy(), minlength=VOCAB[dataset])

                with ThreadPoolExecutor(max_workers=8) as pool:
                    for i, c in pool.map(count, range(len(cells))):
                        counts[i] = c
            observed = table["molecule_count"].to_numpy()
            if not np.array_equal(counts.sum(1), observed):
                raise ValueError(f"Count mismatch for {dataset} {split}: {np.sum(counts.sum(1) != observed)} cells")
            np.save(target / "counts.npy", counts)
            metadata = {
                "dataset": dataset,
                "split": split,
                "cell_ids": cells,
                "fovs": table["fov"].to_pylist(),
                "classes": CLASSES[dataset],
                "molecules": observed.tolist(),
            }
            (target / "metadata.json").write_text(json.dumps(metadata))
            audit = {"cells": len(cells), "molecules": int(counts.sum()), "present_pairs": int((counts > 0).sum())}
            if dataset == "U2OS":
                (target / "geometry").mkdir(exist_ok=True)
                audits = []
                for i, cell in enumerate(cells):
                    t = pq.read_table(root / f"{dataset}_{split}_spots_{cell}.parquet", columns=["x_raw", "y_raw"])
                    points = shapely.points(np.column_stack([t["x_raw"].to_numpy(), t["y_raw"].to_numpy()]))
                    cell_shape = shapely.from_wkt(table["cell_shape"][i].as_py())
                    nucleus = shapely.from_wkt(table["nucleus_shape"][i].as_py())
                    if not shapely.is_valid(cell_shape) or not shapely.is_valid(nucleus):
                        raise ValueError(f"Invalid supplied polygon {cell}")
                    radius = np.sqrt(shapely.area(cell_shape) / np.pi)
                    in_cell = shapely.covers(cell_shape, points)
                    in_nucleus = shapely.covers(nucleus, points)
                    cell_distance = shapely.distance(points, shapely.boundary(cell_shape)) / max(radius, 1e-8)
                    nucleus_distance = shapely.distance(points, shapely.boundary(nucleus)) / max(radius, 1e-8)
                    features = np.column_stack(
                        [
                            np.where(in_cell, cell_distance, -cell_distance),
                            np.where(in_nucleus, nucleus_distance, -nucleus_distance),
                            in_nucleus.astype(float),
                        ]
                    ).astype(np.float32)
                    np.save(target / "geometry" / f"{cell}.npy", features)
                    audits.append(
                        {
                            "cell": cell,
                            "in_cell_fraction": float(in_cell.mean()),
                            "in_nucleus_fraction": float(in_nucleus.mean()),
                        }
                    )
                audit["geometry"] = audits
                if min(x["in_cell_fraction"] for x in audits) < 0.95:
                    raise ValueError("RNA/polygon coordinate alignment audit failed.")
            (target / "complete.json").write_text(json.dumps(audit, indent=2))
            print(dataset, split, {k: v for k, v in audit.items() if k != "geometry"}, flush=True)


if __name__ == "__main__":
    main()
