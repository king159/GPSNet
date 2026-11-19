"""Check saved predictions, split provenance, selected comparators and metrics."""

import argparse
import json
import os
from pathlib import Path

import numpy as np


ROOT = Path("outputs/rebuttal")
SEEDS = (42, 137, 2026)
VARIANTS = ("gene_only", "abundance", "shuffle", "gpsnet", "baseline", "full_attention", "boundary", "pointfish")


def load(path):
    return json.loads(path.read_text())


def audit_validation_thresholds(truth, probability, thresholds):
    """Independently enumerate unique-score cutoffs, without sklearn PR curves."""
    for c, threshold in enumerate(thresholds):
        positive_count = int(truth[:, c].sum())
        if positive_count == 0:
            assert threshold > 1.0
            continue
        values, inverse, counts = np.unique(
            probability[:, c], return_inverse=True, return_counts=True
        )
        positives = np.bincount(inverse, weights=truth[:, c], minlength=len(values))
        true_positive = positives[::-1].cumsum()[::-1]
        predicted_positive = counts[::-1].cumsum()[::-1]
        f1 = 2 * true_positive / (predicted_positive + positive_count)
        optimal = values[np.isclose(f1, f1.max(), rtol=0, atol=1e-12)][-1]
        assert float(threshold) == float(optimal), (c, threshold, optimal)


def audit_run(dataset, variant, folder, cache):
    result = load(folder / "result.json")
    assert result["complete"]
    calibration = load(folder / "thresholds.json")
    assert calibration["source_split"] == "val"
    threshold = np.asarray(result["thresholds"])
    assert np.array_equal(threshold, calibration["thresholds"])
    pair_sizes = {}
    for split, name in (("val", "validation"), ("test", "test")):
        with np.load(folder / f"{name}_predictions.npz") as archive:
            truth = archive["y"]
            probability = archive["probability"]
            cells = archive["cell_index"]
            genes = archive["gene_index"]
        labels, counts, meta = cache[split]
        assert probability.shape == truth.shape
        assert np.isfinite(probability).all() and ((probability >= 0) & (probability <= 1)).all()
        assert len(cells) == len(genes) == len(truth)
        assert np.array_equal(truth, labels[cells, genes]), (folder, split, "reference mismatch")
        assert (counts[cells, genes] > 0).all()
        assert len(cells) == np.count_nonzero(counts), (folder, split, "missing present pairs")
        pair_ids = cells.astype(np.int64) * counts.shape[1] + genes
        assert (np.diff(pair_ids) > 0).all(), (folder, split, "duplicate or reordered pairs")
        if split == "val":
            audit_validation_thresholds(truth, probability, threshold)
        predicted = probability >= threshold
        tp = np.sum(predicted & (truth == 1), axis=0)
        fp = np.sum(predicted & (truth == 0), axis=0)
        fn = np.sum(~predicted & (truth == 1), axis=0)
        f1 = 2 * tp / np.maximum(2 * tp + fp + fn, 1)
        expected = result[name] if name in result else calibration["validation"]
        assert np.allclose(f1, expected["class_f1"], atol=1e-12, rtol=0)
        assert abs(f1.mean() - expected["macro_f1"]) < 1e-12
        assert abs(np.mean(predicted == truth) - expected["accuracy"]) < 1e-12
        assert expected["n_pairs"] == len(cells)
        pair_sizes[split] = len(cells)
    if variant != "gene_only":
        protocol = load(folder / "protocol.json")
        best = load(folder / "best.json")
        history = [json.loads(line) for line in (folder / "history.jsonl").read_text().splitlines()]
        assert max(row["epoch"] for row in history) == protocol["epochs"]
        assert best == result["best"]
        assert abs(best["validation_bce"] - min(row["validation_bce"] for row in history)) < 1e-6
        assert (folder / "best.pt").stat().st_size > 0
        assert protocol["dataset"] == dataset and protocol["variant"] == variant
        assert result["seed"] == protocol["seed"]
        assert result["parameters"] == protocol["parameters"]
    return {
        "dataset": dataset,
        "variant": variant,
        "seed": result.get("seed"),
        "pair_counts": pair_sizes,
        "validation_threshold_optimality_verified": True,
        "passed": True,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--require-complete", action="store_true")
    args = parser.parse_args()
    if not os.getenv("SLURM_JOB_ID"):
        raise RuntimeError("Compute node required.")
    report = {
        "checks": [],
        "pending": [],
        "splits": {},
        "selections": {},
        "scope": "Saved artifact consistency; not a biological validation or a reconstruction of historical tuning.",
    }
    for dataset in ("NIH3T3", "U2OS", "Lung"):
        cache = {}
        fovs = {}
        for split in ("train", "val", "test"):
            folder = ROOT / "cache" / f"{dataset}_{split}"
            meta = load(folder / "metadata.json")
            fovs[split] = set(map(str, meta["fovs"]))
            if split != "train":
                cache[split] = (
                    np.load(folder / "labels.npy", mmap_mode="r"),
                    np.load(folder / "counts.npy", mmap_mode="r"),
                    meta,
                )
        assert not (fovs["train"] & fovs["val"] or fovs["train"] & fovs["test"] or fovs["val"] & fovs["test"])
        report["splits"][dataset] = {k: sorted(v) for k, v in fovs.items()}
        for variant in VARIANTS:
            if variant == "boundary" and dataset != "U2OS":
                continue
            paths = [ROOT / "runs" / dataset / variant]
            if variant != "gene_only":
                paths = [paths[0] / f"seed{s}" for s in SEEDS]
            if variant in ("baseline", "pointfish"):
                method = (
                    ("set_transformer" if dataset == "NIH3T3" else "ptv3") if variant == "baseline" else "pointfish"
                )
                selection_path = ROOT / "selections" / f"{dataset}_{method}.json"
                if not selection_path.exists() or not load(selection_path).get("complete"):
                    report["pending"].extend(map(str, paths))
                    continue
                selection = load(selection_path)
                assert selection["test_used_for_selection"] is False
                candidates = selection["mean_validation_bce"]
                assert selection["selected"] == min(candidates, key=candidates.get)
                report["selections"][f"{dataset}_{method}"] = selection["selected"]
                for path in paths:
                    protocol = load(path / "protocol.json")
                    value = (
                        protocol["config"]["model"]["grid_size"]
                        if method == "ptv3"
                        else protocol["config"]["optimizer"]["lr"]
                    )
                    assert float(value) == float(selection["selected"])
            for path in paths:
                if not (path / "result.json").exists():
                    report["pending"].append(str(path))
                    continue
                report["checks"].append(audit_run(dataset, variant, path, cache))
        print("Audited", dataset, flush=True)
    report["complete"] = not report["pending"] and len(report["checks"]) == 60
    (ROOT / "summary/artifact_audit.json").write_text(json.dumps(report, indent=2))
    print(
        json.dumps(
            {"passed_runs": len(report["checks"]), "pending": len(report["pending"]), "complete": report["complete"]}
        )
    )
    if args.require_complete and not report["complete"]:
        raise RuntimeError("Required experiment artifacts are incomplete.")


if __name__ == "__main__":
    main()
