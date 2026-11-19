"""Strict Lung gene holdout, isolated from the original benchmark."""
import functools
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from src.rebuttal.data import RebuttalDataset, collate


ROOT = Path("outputs/rebuttal/heldout_gene/Lung")
SPLIT_SALT = "gpsnet-lung-heldout-v1"


def gene_partition(counts, names, fraction=0.2):
    eligible = np.flatnonzero(np.asarray(counts).sum(axis=0, dtype=np.int64) > 0).tolist()
    ordered = sorted(eligible, key=lambda g: hashlib.sha256(f"{SPLIT_SALT}:{names[g]}".encode()).hexdigest())
    held = sorted(ordered[:int(len(ordered) * fraction)])
    seen = sorted(set(eligible) - set(held))
    return seen, held


class HeldoutDataset(Dataset):
    def __init__(self, split, variant, root=ROOT, shuffle_seed=None):
        self.root, self.split, self.variant = Path(root), split, variant
        self.manifest = json.loads((self.root / "partition.json").read_text())
        self.heldout_ids = np.asarray(self.manifest["heldout_ids"])
        self.vocab = 960
        self.shuffle_seed = shuffle_seed
        self.collate_fn = functools.partial(collate, vocab=self.vocab)
        self.test_data = None
        if split == "test":
            self.test_data = RebuttalDataset("Lung", "test", variant, shuffle_seed)
            self.meta, self.counts, self.labels = self.test_data.meta, self.test_data.counts, self.test_data.labels
            return
        cache = self.root / "data" / split
        if not (cache / "complete.json").exists():
            raise RuntimeError(f"Incomplete held-out input cache: {cache}")
        self.meta = json.loads((cache / "metadata.json").read_text())
        for name in ("counts", "labels", "offsets", "coords", "genes"):
            setattr(self, name, np.load(cache / (name + ".npy"), mmap_mode="r"))
        self.knn = np.load(cache / "knn.npy", mmap_mode="r") if variant in ("gpsnet", "shuffle") else None
        if np.any(self.counts[:, self.heldout_ids]) or np.any(self.labels[:, self.heldout_ids]):
            raise RuntimeError("Held-out training/validation entries were not excluded.")

    def __len__(self):
        return len(self.meta["cell_ids"])

    def __getitem__(self, index):
        if self.test_data is not None:
            return self.test_data[index]
        start, end = self.offsets[index:index + 2]
        genes = torch.tensor(self.genes[start:end].astype(np.int64))
        if self.variant == "shuffle":
            if self.shuffle_seed is None:
                perm = torch.randperm(len(genes))
            else:
                rng = torch.Generator().manual_seed(self.shuffle_seed + index * 1009)
                perm = torch.randperm(len(genes), generator=rng)
            genes = genes[perm]
        return {
            "index": index,
            "labels": torch.tensor(self.labels[index].copy(), dtype=torch.float32),
            "counts": torch.tensor(self.counts[index].copy(), dtype=torch.float32),
            "genes": genes,
            "coords": torch.tensor(self.coords[start:end].copy()),
            "knn": torch.tensor(self.knn[start:end].astype(np.int64)) if self.knn is not None else None,
        }


class FrozenGeneRows:
    """Reject held-out gradients and undo AdamW decay without altering seen rows."""
    def __init__(self, model, heldout_ids):
        self.ids = torch.as_tensor(heldout_ids, dtype=torch.long, device=next(model.parameters()).device)
        self.parameters = {}
        if hasattr(model, "rna_gene_encoder"):
            self.parameters["rna_gene_encoder.weight"] = model.rna_gene_encoder.weight
            self.parameters["gene_queries.weight"] = model.gene_queries.weight
        self.initial = {name: p.detach().index_select(0, self.ids).clone() for name, p in self.parameters.items()}

    def check_gradients(self):
        for name, p in self.parameters.items():
            if p.grad is not None and torch.count_nonzero(p.grad.index_select(0, self.ids)).item():
                raise RuntimeError(f"Held-out parameter gradients are nonzero: {name}")

    @torch.no_grad()
    def restore(self):
        for name, p in self.parameters.items():
            p.index_copy_(0, self.ids, self.initial[name])

    def verify(self):
        for name, p in self.parameters.items():
            if not torch.equal(p.detach().index_select(0, self.ids), self.initial[name]):
                raise RuntimeError(f"Held-out parameter rows changed: {name}")
        return True

    def snapshot(self):
        return {name: x.cpu().clone() for name, x in self.initial.items()}


def subset_predictions(predictions, ids):
    keep = np.isin(predictions["gene_index"], ids)
    result = {name: value[keep] for name, value in predictions.items() if name != "bce"}
    y, p = result["y"], np.clip(result["probability"].astype(np.float64), 1e-12, 1 - 1e-12)
    result["bce"] = float(-(y * np.log(p) + (1 - y) * np.log1p(-p)).mean()) if len(y) else None
    return result
