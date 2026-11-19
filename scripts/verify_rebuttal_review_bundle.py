"""Verify exported GPSNet scores/protocol records on CPU; requires NumPy only."""
import argparse
import hashlib
import json
from functools import lru_cache
from pathlib import Path

import numpy as np


def read_json(path):
    return json.loads(Path(path).read_text())


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def auc(truth, probability):
    positives = int(truth.sum())
    negatives = len(truth) - positives
    if not positives or not negatives:
        return None
    values, inverse, counts = np.unique(probability, return_inverse=True, return_counts=True)
    positive = np.bincount(inverse, weights=truth, minlength=len(values))
    negative = counts - positive
    wins = np.sum(positive * (np.cumsum(negative) - negative + 0.5 * negative))
    return float(wins / (positives * negatives))


def metrics(truth, probability, thresholds):
    truth = np.asarray(truth)
    probability = np.asarray(probability)
    require(truth.shape == probability.shape and truth.ndim == 2, "Prediction shape mismatch")
    require(np.isin(truth, [0, 1]).all(), "Nonbinary reference")
    require(np.isfinite(probability).all(), "Nonfinite prediction")
    require(((probability >= 0) & (probability <= 1)).all(), "Probability outside [0,1]")
    decision = probability >= np.asarray(thresholds)
    positive = truth.astype(bool)
    tp = np.sum(decision & positive, axis=0)
    fp = np.sum(decision & ~positive, axis=0)
    fn = np.sum(~decision & positive, axis=0)
    f1 = 2 * tp / np.maximum(2 * tp + fp + fn, 1)
    aurocs = [auc(truth[:, c], probability[:, c]) for c in range(truth.shape[1])]
    defined = [a for a in aurocs if a is not None]
    return {
        "class_f1": f1.tolist(), "macro_f1": float(f1.mean()),
        "class_accuracy": (decision == positive).mean(0).tolist(),
        "accuracy": float((decision == positive).mean()),
        "exact_match": float((decision == positive).all(1).mean()),
        "class_auroc": aurocs, "macro_auroc": float(np.mean(defined)) if defined else None,
        "n_pairs": len(truth),
    }


def equal_metrics(actual, expected):
    for key, value in actual.items():
        other = expected[key]
        if isinstance(value, list):
            require(len(value) == len(other), f"Metric length: {key}")
            for a, b in zip(value, other):
                require((a is None and b is None) or (a is not None and b is not None and np.isclose(a, b, rtol=0, atol=1e-10)), f"Metric mismatch: {key}")
        elif value is None:
            require(other is None, f"Undefined metric: {key}")
        else:
            require(np.isclose(value, other, rtol=0, atol=1e-10), f"Metric mismatch: {key}: {value} != {other}")


def verify_thresholds(truth, probability, thresholds):
    for c, threshold in enumerate(thresholds):
        npos = int(truth[:, c].sum())
        if not npos:
            require(threshold > 1, f"All-negative validation class {c} must predict none")
            continue
        values, inverse, counts = np.unique(probability[:, c], return_inverse=True, return_counts=True)
        positives = np.bincount(inverse, weights=truth[:, c], minlength=len(values))
        tp = positives[::-1].cumsum()[::-1]
        predicted = counts[::-1].cumsum()[::-1]
        f1 = 2 * tp / (predicted + npos)
        optimum = values[np.isclose(f1, f1.max(), rtol=0, atol=1e-12)][-1]
        require(float(threshold) == float(optimum), f"Threshold is not the validation F1 optimum: class {c}")


def training_record(folder):
    protocol = read_json(folder / "protocol.json")
    history = [json.loads(line) for line in (folder / "history.jsonl").read_text().splitlines()]
    best = read_json(folder / "best.json")
    require(sorted({x["epoch"] for x in history}) == list(range(1, protocol["epochs"] + 1)), "Incomplete epoch budget")
    require(abs(best["validation_bce"] - min(x["validation_bce"] for x in history)) < 1e-6, "Checkpoint is not validation-minimum")
    require(protocol["seed"] in [42, 137, 2026], "Unexpected training seed")
    return protocol, best


def verify_bundle(root):
    root = Path(root).resolve()
    manifest = read_json(root / "manifest.json")
    for name, entry in manifest["files"].items():
        path = root / name
        require(path.resolve().is_relative_to(root), "Manifest escapes bundle")
        require(path.is_file() and path.stat().st_size == entry["bytes"], f"Missing/changed file: {name}")
        require(digest(path) == entry["sha256"], f"SHA256 mismatch: {name}")
    report = {"file_hashes": len(manifest["files"]), "core_runs": 0, "human_runs": 0, "heldout_runs": 0, "training_records": 0, "selection_checks": 0}
    base = root / "outputs/rebuttal"

    @lru_cache(maxsize=12)
    def reference(name):
        directory = base / name
        with np.load(directory / "arrays.npz", allow_pickle=False) as z:
            counts, labels = z["counts"], z["labels"]
        meta = read_json(directory / "metadata.json")
        require(counts.shape == labels.shape[:2] and len(counts) == len(meta["cell_ids"]), "Reference shape mismatch")
        return counts, labels, meta

    def check_pairs(folder, filename, ref_name, ids=None, allowed_rows=None):
        counts, labels, meta = reference(ref_name)
        with np.load(folder / filename, allow_pickle=False) as z:
            y, p, rows, genes = [z[k] for k in ("y", "probability", "cell_index", "gene_index")]
        require(np.array_equal(y, labels[rows, genes]), "Reference-label mismatch")
        require((counts[rows, genes] > 0).all(), "Scored absent gene")
        require((np.diff(rows.astype(np.int64) * counts.shape[1] + genes) > 0).all(), "Duplicate/reordered pairs")
        selected = counts
        if allowed_rows is not None:
            require(np.isin(rows, allowed_rows).all(), "Excluded FOV appears in predictions")
            selected = selected[allowed_rows]
        if ids is not None:
            require(np.isin(genes, ids).all(), "Wrong gene subset")
            selected = selected[:, ids]
        require(len(rows) == np.count_nonzero(selected), "Missing evaluated pairs")
        return y, p, meta

    for dataset in ("NIH3T3", "U2OS", "Lung"):
        fovs = [set(map(str, reference(f"cache/{dataset}_{s}")[2]["fovs"])) for s in ("train", "val", "test")]
        require(not (fovs[0] & fovs[1] or fovs[0] & fovs[2] or fovs[1] & fovs[2]), "FOV overlap")
    core = read_json(base / "summary/artifact_audit.json")
    for row in core["checks"]:
        dataset, variant, seed = row["dataset"], row["variant"], row["seed"]
        folder = base / "runs" / dataset / variant
        if seed is not None:
            folder /= f"seed{seed}"
        result = read_json(folder / "result.json")
        calibration = read_json(folder / "thresholds.json")
        require(calibration["source_split"] == "val", "Threshold source is not validation")
        require(result["thresholds"] == calibration["thresholds"], "Changed test thresholds")
        for split, name in (("val", "validation"), ("test", "test")):
            y, p, _ = check_pairs(folder, name + "_predictions.npz", f"cache/{dataset}_{split}")
            if split == "val":
                verify_thresholds(y, p, result["thresholds"])
            equal_metrics(metrics(y, p, result["thresholds"]), result.get(name, calibration.get(name)))
        if seed is not None:
            protocol, best = training_record(folder)
            require(best == result["best"] and protocol["seed"] == seed, "Training/result mismatch")
        report["core_runs"] += 1
    require(report["core_runs"] == 60, "Expected 60 core artifacts")

    inventory = read_json(base / "summary/training_inventory.json")
    for row in inventory["fits"]:
        training_record(root / row["path"])
        report["training_records"] += 1
    require(report["training_records"] == 99, "Expected 99 pre-heldout fits")

    for selection_path in sorted((base / "selections").glob("*.json")):
        selection = read_json(selection_path)
        if "mean_validation_bce" not in selection:
            continue
        means = selection["mean_validation_bce"]
        require(selection["test_used_for_selection"] is False, "Selection claims use of test")
        require(selection["selected"] == min(means, key=means.get), "Setting not validation-minimum")
        dataset, method = selection["dataset"], selection["method"]
        variant = "pointfish" if method == "pointfish" else "baseline"
        candidates = {}
        for record in inventory["fits"]:
            if record["dataset"] != dataset or record["variant"] != variant:
                continue
            folder = root / record["path"]
            protocol = read_json(folder / "protocol.json")
            setting = protocol["config"]["model"]["grid_size"] if method == "ptv3" else protocol["config"]["optimizer"]["lr"]
            # Later candidates use their saved validation-only evaluation event;
            # six initial fixed-setting fits instead use epoch-best validation BCE.
            # PTv3 sparse reductions can differ slightly from epoch-time BCE.
            validation_path = folder / "validation_result.json"
            if validation_path.exists():
                validation = read_json(validation_path)
                require(validation["validation_only"] and validation["complete"], "Candidate is not a complete validation-only evaluation")
                require(validation["seed"] == protocol["seed"] and validation["dataset"] == dataset and validation["variant"] == variant, "Candidate identity mismatch")
                require(float(validation["grid_size"] if method == "ptv3" else validation["lr"]) == float(setting), "Candidate setting mismatch")
                selection_bce = validation["validation_bce"]
            else:
                require(method in {"pointfish", "set_transformer"} and float(setting) == 1e-5, "Unexpected missing validation-only record")
                require(read_json(folder / "result.json")["complete"], "Initial candidate incomplete")
                selection_bce = read_json(folder / "best.json")["validation_bce"]
            candidates.setdefault(float(setting), {})[int(protocol["seed"])] = selection_bce
        for key, values in selection["candidates"].items():
            require(len(values) == 3 and np.isclose(np.mean(values), means[key], atol=1e-12, rtol=0), "Candidate mean mismatch")
            observed = candidates.get(float(key), {})
            require(set(observed) == {42, 137, 2026}, "Candidate missing training records")
            require(np.allclose([observed[s] for s in (42, 137, 2026)], values, atol=1e-12, rtol=0), "Candidate scores differ from validation-only evaluations")
        for seed in (42, 137, 2026):
            protocol = read_json(base / "runs" / dataset / variant / f"seed{seed}/protocol.json")
            actual = protocol["config"]["model"]["grid_size"] if method == "ptv3" else protocol["config"]["optimizer"]["lr"]
            require(float(actual) == float(selection["selected"]), "Selected configuration mismatch")
        report["selection_checks"] += 1
    require(report["selection_checks"] == 6, "Expected six method/dataset selections")

    for dataset in ("NIH3T3", "U2OS"):
        human = base / "manual_validation" / dataset
        annotations = read_json(human / "data/annotations.json")
        counts, _, meta = reference(f"cache/{dataset}_val")
        eligible = np.flatnonzero(np.asarray(meta["fovs"]).astype(str) != "0")
        require("0" not in set(map(str, reference(f"cache/{dataset}_train")[2]["fovs"])), "Human FOV in train")
        for seed in (42, 137, 2026):
            folder = human / f"seed{seed}"
            result = read_json(folder / "result.json")
            protocol = read_json(folder / "manual_protocol.json")
            require(protocol["test_fov"] == "0" and "0" not in protocol["remaining_validation_fovs"], "Human FOV selection leakage")
            require(protocol["human_labels_used_for_fitting"] is False, "Human fitting")
            y, p, _ = check_pairs(folder, "validation_predictions.npz", f"cache/{dataset}_val", allowed_rows=eligible)
            verify_thresholds(y, p, result["thresholds"])
            with np.load(folder / "human_predictions.npz", allow_pickle=False) as pred:
                require(np.array_equal(pred["y"], [a["human"] for a in annotations]), "Human reference mismatch")
                require(np.array_equal(pred["gene_index"], [a["gene_index"] for a in annotations]), "Human gene mapping")
                require([str(pred["cell_ids"][i]) for i in pred["cell_index"]] == [a["cell"] for a in annotations], "Human cell mapping")
                equal_metrics(metrics(pred["y"], pred["probability"], result["thresholds"]), result["gpsnet"])
                equal_metrics(metrics(pred["y"], pred["prior_probability"], result["gene_prior_thresholds"]), result["gene_prior"])
                require(pred["bento_common_mask"].all(), "Human reference coverage")
                equal_metrics(metrics(pred["y"], pred["bento"], [0.5] * 4), result["bento_on_common"])
            report["human_runs"] += 1

    if manifest.get("heldout_artifacts", 0):
        held = base / "heldout_gene/Lung"
        audit_path = manifest.get("heldout_audit_path") or "outputs/rebuttal/heldout_gene/Lung/summary/results.json"
        heldout_audit = read_json(root / audit_path)
        require(all(row["passed"] for row in heldout_audit["checks"]), "Heldout audit failure")
        audited_folders = {(root / row["folder"]).resolve() for row in heldout_audit["checks"]}
        partition = read_json(held / "partition.json")
        for split in ("train", "val"):
            counts, labels, _ = reference(f"heldout_gene/Lung/data/{split}")
            require(not counts[:, partition["heldout_ids"]].any(), "Heldout train/val RNA presence")
            require(not labels[:, partition["heldout_ids"]].any(), "Heldout train/val labels")
        for variant in ("gpsnet", "shuffle", "pointfish", "global_prior"):
            folders = [held / "runs" / variant] if variant == "global_prior" else [held / "runs" / variant / f"seed{s}" for s in (42, 137, 2026)]
            for folder in folders:
                if folder.resolve() not in audited_folders:
                    continue
                result = read_json(folder / "result.json")
                calibration = read_json(folder / "thresholds.json")
                require(calibration["source_split"] == "val" and calibration["source_genes"] == "seen_genes_only", "Heldout calibration source")
                require(result["thresholds"] == calibration["thresholds"], "Heldout changed thresholds")
                for name, key, ref, ids in (
                    ("validation_predictions.npz", "validation", "heldout_gene/Lung/data/val", partition["seen_ids"]),
                    ("test_predictions.npz", "test", "cache/Lung_test", partition["heldout_ids"]),
                    ("seen_test_predictions.npz", "test_seen", "cache/Lung_test", partition["seen_ids"]),
                ):
                    y, p, _ = check_pairs(folder, name, ref, ids=ids)
                    if key == "validation":
                        verify_thresholds(y, p, result["thresholds"])
                    equal_metrics(metrics(y, p, result["thresholds"]), result[key])
                if variant != "global_prior":
                    protocol, best = training_record(folder)
                    report["heldout_training_records"] = report.get("heldout_training_records", 0) + 1
                    require(protocol["heldout_gene_ids"] == partition["heldout_ids"], "Partition mismatch")
                    require(best == result["best"], "Heldout best mismatch")
                    for source, expected in protocol["source_sha256"].items():
                        require(digest(root / source) == expected, f"Training source changed: {source}")
                    if variant != "pointfish":
                        with np.load(folder / "frozen_gene_rows.npz", allow_pickle=False) as z:
                            for name in ("embedding", "query"):
                                require(np.array_equal(z[name + "_initial"], z[name + "_best"]), "Frozen gene rows changed")
                report["heldout_runs"] += 1
        require(report["heldout_runs"] == manifest["heldout_artifacts"] == len(audited_folders), "Heldout artifact count mismatch")
        if manifest["heldout_complete"]:
            require(report["heldout_runs"] == 10 and heldout_audit["complete"], "Expected ten completed heldout artifacts")

    report["total_neural_training_records"] = report["training_records"] + report.get("heldout_training_records", 0)
    report.update({
        "passed": True, "heldout_complete": manifest["heldout_complete"],
        "scope": "File integrity, exact supplied references, per-pair scores, validation-optimal thresholds, disjoint FOVs, saved epoch/selection records and exported frozen-row equality. Full inference/retraining and acquisition history are not independently replayed by this verifier.",
    })
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = verify_bundle(args.bundle)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
