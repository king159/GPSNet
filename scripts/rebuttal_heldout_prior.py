"""Global class prior: no held-out-gene statistics are available during fitting."""
import json
import sys
from pathlib import Path


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np

from src.rebuttal.heldout import ROOT, HeldoutDataset, subset_predictions
from src.rebuttal.metrics import fit_thresholds, score
from src.rebuttal.runner import atomic_json, save_predictions


def main():
    root = ROOT
    out = root / "runs/global_prior"
    out.mkdir(parents=True, exist_ok=True)
    partition = json.loads((root / "partition.json").read_text())
    train = HeldoutDataset("train", "pointfish")
    positives, n = np.zeros(3, dtype=np.float64), 0
    for lo in range(0, len(train), 1024):
        present = np.asarray(train.counts[lo:lo + 1024]) > 0
        positives += np.asarray(train.labels[lo:lo + 1024])[present].sum(0)
        n += int(present.sum())
    prior = positives / n
    np.save(out / "training_global_prior.npy", prior)

    def predict(split):
        data = HeldoutDataset(split, "pointfish")
        rows, genes = np.nonzero(np.asarray(data.counts) > 0)
        return {
            "y": np.asarray(data.labels)[rows, genes],
            "probability": np.broadcast_to(prior, (len(rows), 3)).copy(),
            "cell_index": rows, "gene_index": genes,
        }

    val = predict("val")
    thresholds = fit_thresholds(val["y"], val["probability"])
    atomic_json(out / "thresholds.json", {
        "source_split": "val", "source_genes": "seen_genes_only",
        "thresholds": thresholds.tolist(), "decision_rule": ">=",
    })
    save_predictions(out / "validation_predictions.npz", val)
    test = predict("test")
    held = subset_predictions(test, partition["heldout_ids"])
    seen = subset_predictions(test, partition["seen_ids"])
    save_predictions(out / "test_predictions.npz", held)
    save_predictions(out / "seen_test_predictions.npz", seen)
    result = {
        "dataset": "Lung", "variant": "global_prior", "complete": True,
        "training_only_seen_genes": True, "training_pairs": n, "prior": prior.tolist(),
        "thresholds": thresholds.tolist(), "validation": score(val["y"], val["probability"], thresholds),
        "test": score(held["y"], held["probability"], thresholds),
        "test_seen": score(seen["y"], seen["probability"], thresholds),
    }
    atomic_json(out / "result.json", result)
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
