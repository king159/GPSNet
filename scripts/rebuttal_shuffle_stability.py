"""Evaluate retrained shuffle models over three fixed spatial randomizations."""

import argparse
import json
import os
import sys
import time
from pathlib import Path


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch

from src.rebuttal.data import VOCAB, RebuttalDataset
from src.rebuttal.metrics import fit_thresholds, score
from src.rebuttal.runner import atomic_json, build_model, predict, save_predictions


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", choices=VOCAB, required=True)
    p.add_argument("--seed", type=int, required=True)
    args = p.parse_args()
    if not os.getenv("SLURM_JOB_ID"):
        raise RuntimeError("Compute GPU required.")
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = True
    source = Path(f"outputs/rebuttal/runs/{args.dataset}/shuffle/seed{args.seed}")
    target = Path(f"outputs/rebuttal/shuffle_stability/{args.dataset}/seed{args.seed}")
    target.mkdir(parents=True, exist_ok=True)
    while not (source / "result.json").exists():
        print("Waiting for source", source, flush=True)
        time.sleep(30)
    model, _ = build_model(args.dataset, "shuffle", args.seed)
    model.load_state_dict(torch.load(source / "best.pt", map_location="cpu", weights_only=True))
    model.cuda().eval()
    primary = json.loads((source / "result.json").read_text())
    rows = [
        {
            "permutation_seed": 271828,
            "thresholds": primary["thresholds"],
            "test": primary["test"],
            "source": "primary test predictions",
        }
    ]
    for permutation in (314159, 577215):
        val = RebuttalDataset(args.dataset, "val", "shuffle", shuffle_seed=permutation)
        batch = 16 if args.dataset == "Lung" else 1
        v = predict(model, val, "shuffle", batch)
        thresholds = fit_thresholds(v["y"], v["probability"])
        atomic_json(target / f"thresholds_{permutation}.json", {"split": "val", "thresholds": thresholds.tolist()})
        test = RebuttalDataset(args.dataset, "test", "shuffle", shuffle_seed=permutation)
        t = predict(model, test, "shuffle", batch)
        save_predictions(target / f"test_{permutation}.npz", t)
        rows.append(
            {
                "permutation_seed": permutation,
                "thresholds": thresholds.tolist(),
                "test": score(t["y"], t["probability"], thresholds),
            }
        )
    f1 = [r["test"]["macro_f1"] for r in rows]
    atomic_json(
        target / "result.json",
        {
            "dataset": args.dataset,
            "seed": args.seed,
            "complete": True,
            "draws": rows,
            "mean_macro_f1": float(np.mean(f1)),
            "std_macro_f1": float(np.std(f1, ddof=1)),
            "note": "Same validation-selected model for all draws; calibrate each draw on validation only; no ensembling.",
        },
    )


if __name__ == "__main__":
    main()
