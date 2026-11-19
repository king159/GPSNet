"""Read the audited FOV splits, without opening label-generating feature fields."""

import functools
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset


VOCAB = {"NIH3T3": 3721, "U2OS": 130, "Lung": 960}
CLASSES = {
    "NIH3T3": ["cell_edge", "cytoplasmic", "nuclear", "nuclear_edge"],
    "U2OS": ["cell_edge", "cytoplasmic", "nuclear", "nuclear_edge"],
    "Lung": ["Nuclear", "Membrane", "Cytoplasmic"],
}


class RebuttalDataset(Dataset):
    def __init__(self, dataset, split, variant="gpsnet", shuffle_seed=None):
        self.name, self.split, self.variant = dataset, split, variant
        self.root = Path("kongzhuan") / f"{dataset}_{split}"
        self.cache = Path("outputs/rebuttal/cache") / f"{dataset}_{split}"
        self.meta = json.loads((self.cache / "metadata.json").read_text())
        self.labels = np.load(self.cache / "labels.npy", mmap_mode="r")
        self.counts = np.load(self.cache / "counts.npy", mmap_mode="r")
        self.vocab = VOCAB[dataset]
        self.use_knn = variant in ("gpsnet", "shuffle", "boundary")
        self.nonspatial = variant in ("abundance", "gene_only")
        self.shuffle_seed = shuffle_seed
        self.collate_fn = functools.partial(collate, vocab=self.vocab)

    def __len__(self):
        return len(self.meta["cell_ids"])

    def __getitem__(self, idx):
        counts = torch.tensor(self.counts[idx].copy(), dtype=torch.float32)
        common = {"index": idx, "labels": torch.tensor(self.labels[idx].copy(), dtype=torch.float32), "counts": counts}
        if self.nonspatial:
            return common
        cell = self.meta["cell_ids"][idx]
        columns = ["gene_id", "x", "y"] + (["knn_indices"] if self.use_knn else [])
        table = pq.read_table(
            self.root / f"{self.name}_{self.split}_spots_{cell}.parquet", columns=columns, use_threads=False
        )
        ids = torch.tensor(table["gene_id"].to_numpy(), dtype=torch.long)
        xy = np.column_stack([table["x"].to_numpy(), table["y"].to_numpy()])
        if self.variant == "boundary":
            geometry = np.load(self.cache / "geometry" / f"{cell}.npy")
            xy = np.column_stack([xy, geometry])
        coords = torch.tensor(xy, dtype=torch.float32)
        if self.variant == "shuffle":
            if self.shuffle_seed is None:  # Fresh training permutation, driven by worker RNG.
                perm = torch.randperm(len(ids))
            else:  # Identical fixed evaluation permutation across model seeds.
                rng = torch.Generator().manual_seed(self.shuffle_seed + idx * 1009)
                perm = torch.randperm(len(ids), generator=rng)
            ids = ids[perm]
        knn = None
        if self.use_knn:
            values = table["knn_indices"].combine_chunks()
            knn = torch.tensor(values.values.to_numpy().reshape(len(ids), -1), dtype=torch.int32)
        return dict(**common, genes=ids, coords=coords, knn=knn)


def collate(items, vocab):
    batch = {
        "index": torch.tensor([x["index"] for x in items]),
        "labels": torch.stack([x["labels"] for x in items]),
        "counts": torch.stack([x["counts"] for x in items]),
    }
    if "genes" not in items[0]:
        return batch
    batch["genes"] = pad_sequence([x["genes"] for x in items], batch_first=True, padding_value=vocab)
    batch["coords"] = pad_sequence([x["coords"] for x in items], batch_first=True)
    batch["mask"] = batch["genes"] != vocab
    batch["knn"] = (
        None
        if items[0]["knn"] is None
        else pad_sequence([x["knn"] for x in items], batch_first=True, padding_value=-1)
    )
    return batch
