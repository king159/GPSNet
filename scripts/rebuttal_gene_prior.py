"""Gene-only prior estimated exclusively from present training cell-gene pairs."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.rebuttal.data import VOCAB, RebuttalDataset
from src.rebuttal.metrics import fit_thresholds, score
from src.rebuttal.runner import atomic_json, save_predictions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="+", choices=VOCAB, default=list(VOCAB))
    for dataset in parser.parse_args().datasets:
        out = Path(f"outputs/rebuttal/runs/{dataset}/gene_only")
        out.mkdir(parents=True, exist_ok=True)
        train = RebuttalDataset(dataset, "train", "gene_only")
        present = np.asarray(train.counts) > 0
        labels = np.asarray(train.labels)
        observed = present.sum(0)
        positive = np.einsum("ngc,ng->gc", labels.astype(np.float64), present)
        global_prior = positive.sum(0) / observed.sum()
        prior = (positive + 2 * global_prior[None, :]) / (observed[:, None] + 2)
        np.save(out / "training_gene_prior.npy", prior)

        def predict(split):
            data = RebuttalDataset(dataset, split, "gene_only")
            row, col = np.nonzero(np.asarray(data.counts) > 0)
            return {
                "y": np.asarray(data.labels)[row, col],
                "probability": prior[col],
                "cell_index": row,
                "gene_index": col,
            }

        val = predict("val")
        threshold = fit_thresholds(val["y"], val["probability"])
        atomic_json(
            out / "thresholds.json", {"source_split": "val", "thresholds": threshold.tolist(), "decision_rule": ">="}
        )
        save_predictions(out / "validation_predictions.npz", val)
        test = predict("test")
        save_predictions(out / "test_predictions.npz", test)
        result = {
            "dataset": dataset,
            "variant": "gene_only",
            "complete": True,
            "smoothing": "2 training-global-frequency pseudo observations; absent genes use global prior",
            "training_only": True,
            "thresholds": threshold.tolist(),
            "validation": score(val["y"], val["probability"], threshold),
            "test": score(test["y"], test["probability"], threshold),
        }
        atomic_json(out / "result.json", result)
        print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
