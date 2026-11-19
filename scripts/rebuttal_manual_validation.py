"""Fresh GPSNet fit excluding human-annotated FOV 0 from model calibration."""

import argparse
import json
import sys
from pathlib import Path


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch

from src.rebuttal import runner
from src.rebuttal.data import CLASSES, VOCAB, RebuttalDataset, collate
from src.rebuttal.metrics import fit_thresholds, score


ROOT = Path("outputs/rebuttal")


class HeldoutFovDataset(RebuttalDataset):
    def __init__(self, dataset, split, variant="gpsnet", shuffle_seed=None):
        if split not in ("train", "val"):
            raise RuntimeError("The human-validation fit must not open the original test split.")
        super().__init__(dataset, split, variant, shuffle_seed)
        fov = np.asarray(self.meta["fovs"]).astype(str)
        if split == "train":
            assert not np.any(fov == "0")
        self.keep = np.flatnonzero(fov != "0")
        assert len(self.keep) > 0

    def __len__(self):
        return len(self.keep)

    def __getitem__(self, index):
        return super().__getitem__(int(self.keep[index]))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", choices=["NIH3T3", "U2OS"], required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--attention-backend", choices=["dense", "optimized"], default="optimized")
    args = p.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("Training and inference require a CUDA GPU.")
    output = ROOT / "manual_validation" / args.dataset / f"seed{args.seed}"
    output.mkdir(parents=True, exist_ok=True)
    if (output / "result.json").exists():
        return
    source = output.parent / "data"
    if not (source / "complete.json").exists():
        raise RuntimeError("Prepare audited manual data first.")
    val = HeldoutFovDataset(args.dataset, "val", "gpsnet")
    protocol = {
        "dataset": args.dataset,
        "seed": args.seed,
        "test_fov": "0",
        "remaining_validation_fovs": sorted({str(val.meta["fovs"][i]) for i in val.keep}),
        "training": "fresh GPSNet; unchanged original training cells, curated inputs and fixed optimization budget",
        "selection": "minimum computational-reference BCE on original validation FOVs excluding all FOV 0 cells",
        "thresholds": "per-class F1 optimum on those remaining validation FOVs, before human test inference",
        "human_test_inputs": "all assigned vocabulary-matched RNAs; no positive-reference or human-label input filtering",
        "domain_shift": "training/calibration inputs remain benchmark-curated, while human test clouds are unfiltered within vocabulary",
        "scope": "public human consensus on one source FOV per platform; same cohort, not independent wet-lab or external-cohort validation",
        "human_labels_used_for_fitting": False,
    }
    runner.atomic_json(output / "manual_protocol.json", protocol)
    if not (output / "validation_result.json").exists():
        runner.RebuttalDataset = HeldoutFovDataset
        runner.run(
            argparse.Namespace(
                dataset=args.dataset,
                variant="gpsnet",
                seed=args.seed,
                output=str(output),
                grid_size=None,
                epochs=None,
                microbatch=None,
                lr=None,
                validation_only=True,
                workers=2,
                smoke_steps=0,
                attention_backend=args.attention_backend,
            )
        )
    thresholds = np.asarray(json.loads((output / "thresholds.json").read_text())["thresholds"])
    runner.seed_all(args.seed)
    model, _ = runner.build_model(args.dataset, "gpsnet", args.seed, attention_backend=args.attention_backend)
    model.load_state_dict(torch.load(output / "best.pt", map_location="cpu", weights_only=True))
    model.cuda().eval()
    rows = json.loads((source / "annotations.json").read_text())
    probability = np.empty((len(rows), len(CLASSES[args.dataset])), dtype=np.float32)
    cell_order = sorted({r["cell"] for r in rows})
    with torch.inference_mode():
        for cell in cell_order:
            with np.load(source / (cell + ".npz")) as cloud:
                item = {
                    "index": 0,
                    "counts": torch.tensor(cloud["counts"], dtype=torch.float32),
                    "labels": torch.zeros((VOCAB[args.dataset], 4)),
                    "coords": torch.tensor(cloud["coords"], dtype=torch.float32),
                    "genes": torch.tensor(cloud["genes"], dtype=torch.long),
                    "knn": torch.tensor(cloud["knn"], dtype=torch.long),
                }
            batch = runner.to_device(collate([item], VOCAB[args.dataset]))
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits, present = runner.forward(model, batch, "gpsnet")
            assert torch.equal(present[0].cpu(), item["counts"] > 0)
            pred = logits[0].float().sigmoid().cpu().numpy()
            for i, row in enumerate(rows):
                if row["cell"] == cell:
                    probability[i] = pred[row["gene_index"]]
    human = np.asarray([r["human"] for r in rows], dtype=np.int8)
    genes = np.asarray([r["gene_index"] for r in rows])
    cells = np.asarray([cell_order.index(r["cell"]) for r in rows])
    prior = np.load(ROOT / "runs" / args.dataset / "gene_only/training_gene_prior.npy")
    # Recalibrate the deterministic prior on the same validation FOV exclusion.
    count = np.asarray(val.counts)[val.keep]
    label = np.asarray(val.labels)[val.keep]
    ri, gi = np.nonzero(count > 0)
    prior_thresholds = fit_thresholds(label[ri, gi], prior[gi])
    paired = np.asarray([r["bento"] is not None for r in rows])
    bento = np.asarray([r["bento"] for r in rows if r["bento"] is not None], dtype=np.int8)
    result = {
        "dataset": args.dataset,
        "seed": args.seed,
        "complete": True,
        "cells": len(cell_order),
        "fovs": 1,
        "pairs": len(rows),
        "human_class_support": human.sum(0).tolist(),
        "thresholds": thresholds.tolist(),
        "gene_prior_thresholds": prior_thresholds.tolist(),
        "gpsnet": score(human, probability, thresholds),
        "gene_prior": score(human, prior[genes], prior_thresholds),
        "bento_common_pairs": int(paired.sum()),
        "bento_on_common": score(human[paired], bento.astype(float), np.full(4, 0.5)),
        "gpsnet_on_common": score(human[paired], probability[paired], thresholds),
        "best": json.loads((output / "best.json").read_text()),
    }
    np.savez_compressed(
        output / "human_predictions.npz",
        y=human,
        probability=probability,
        gene_index=genes,
        cell_index=cells,
        cell_ids=np.asarray(cell_order),
        prior_probability=prior[genes],
        bento_common_mask=paired,
        bento=bento,
    )
    runner.atomic_json(output / "result.json", result)
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
