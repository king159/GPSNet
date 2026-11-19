"""Audit and summarize the strict Lung gene-holdout study."""
import hashlib
import json
import sys
from pathlib import Path


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch

from scripts.audit_rebuttal_results import audit_validation_thresholds
from scripts.summarize_rebuttal import cell_stats, macro_f1
from src.rebuttal.heldout import ROOT
from src.rebuttal.metrics import score
from src.rebuttal.runner import atomic_json


SEEDS = (42, 137, 2026)
METHODS = ("gpsnet", "shuffle", "pointfish")
DISPLAY = {"gpsnet": "GPSNet", "shuffle": "Retrained spatial shuffle", "pointfish": "PointFISH (2D RNA-only)", "global_prior": "Global class prior"}


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def load(path):
    return json.loads(Path(path).read_text())


def verify_metrics(y, p, thresholds, expected):
    actual = score(y, p, thresholds)
    for name in ("macro_f1", "class_f1", "macro_auroc", "class_auroc", "accuracy", "class_accuracy", "exact_match", "n_pairs"):
        if isinstance(actual[name], list):
            assert all(a == b or (a is not None and b is not None and np.isclose(a, b, atol=1e-12, rtol=0)) for a, b in zip(actual[name], expected[name]))
        else:
            assert actual[name] == expected[name] or np.isclose(actual[name], expected[name], atol=1e-12, rtol=0), name


def audit(folder, partition, cache):
    result = load(folder / "result.json")
    assert result["complete"]
    calibration = load(folder / "thresholds.json")
    assert calibration["source_split"] == "val" and calibration["source_genes"] == "seen_genes_only"
    thresholds = np.asarray(calibration["thresholds"])
    np.testing.assert_array_equal(thresholds, result["thresholds"])
    sizes = {}
    for split, filename, metric_key, gene_ids in (
        ("val", "validation_predictions", "validation", partition["seen_ids"]),
        ("test", "test_predictions", "test", partition["heldout_ids"]),
        ("test", "seen_test_predictions", "test_seen", partition["seen_ids"]),
    ):
        labels, counts, _ = cache[split]
        with np.load(folder / (filename + ".npz")) as pred:
            y, p, rows, genes = (pred[k] for k in ("y", "probability", "cell_index", "gene_index"))
        assert y.shape == p.shape and np.isfinite(p).all()
        assert ((p >= 0) & (p <= 1)).all()
        assert np.isin(genes, gene_ids).all()
        assert np.array_equal(y, labels[rows, genes])
        assert (counts[rows, genes] > 0).all()
        assert len(rows) == int(np.count_nonzero(counts[:, gene_ids])), (folder, filename)
        assert (np.diff(rows.astype(np.int64) * 960 + genes) > 0).all()
        if split == "val":
            audit_validation_thresholds(y, p, thresholds)
        verify_metrics(y, p, thresholds, result[metric_key])
        sizes[metric_key] = len(rows)
    if result["variant"] != "global_prior":
        protocol = load(folder / "protocol.json")
        assert protocol["heldout_gene_ids"] == partition["heldout_ids"]
        assert protocol["seen_gene_ids"] == partition["seen_ids"]
        assert protocol["partition_sha256"] == digest(ROOT / "partition.json")
        assert protocol["test_selection"] is False
        assert protocol["seed"] == result["seed"] and protocol["epochs"] == 5
        for path, expected in protocol["source_sha256"].items():
            assert digest(path) == expected, path
        for split, expected in protocol["input_cache_sha256"].items():
            assert digest(ROOT / "data" / split / "complete.json") == expected
        history = [json.loads(line) for line in (folder / "history.jsonl").read_text().splitlines()]
        assert {r["epoch"] for r in history} == {1, 2, 3, 4, 5}
        best = load(folder / "best.json")
        assert best == result["best"]
        assert abs(best["validation_bce"] - min(r["validation_bce"] for r in history)) < 1e-8
        assert abs(best["validation_bce"] - calibration["validation_bce"]) < 1e-6
        initial = torch.load(folder / "initial_heldout_rows.pt", map_location="cpu", weights_only=True)
        checkpoint = torch.load(folder / "best.pt", map_location="cpu", weights_only=True)
        expected_keys = set() if result["variant"] == "pointfish" else {"rna_gene_encoder.weight", "gene_queries.weight"}
        assert set(initial) == expected_keys
        for name, values in initial.items():
            assert torch.equal(checkpoint[name][partition["heldout_ids"]], values), name
        assert result["heldout_rows_verified"]
        del checkpoint
    else:
        data_audit = load(ROOT / "data/train/complete.json")
        prior = np.asarray(data_audit["seen_class_support"]) / data_audit["present_seen_pairs"]
        np.testing.assert_allclose(prior, result["prior"], rtol=0, atol=1e-12)
    return {"folder": str(folder), "variant": result["variant"], "seed": result.get("seed"), "passed": True, "pair_counts": sizes, "validation_threshold_optimality_verified": True}


def paired(comparator, meta, bootstrap=2000):
    n = len(meta["cell_ids"])
    groups = [np.flatnonzero(np.asarray(meta["fovs"]).astype(str) == f) for f in sorted(set(map(str, meta["fovs"])))]
    collections, reference = [], None
    for method in ("gpsnet", comparator):
        values = []
        folders = [ROOT / "runs/global_prior"] * 3 if method == "global_prior" else [ROOT / "runs" / method / f"seed{s}" for s in SEEDS]
        for folder in folders:
            stats, cells, genes = cell_stats(folder, n)
            if reference is None:
                reference = (cells, genes)
            else:
                np.testing.assert_array_equal(cells, reference[0])
                np.testing.assert_array_equal(genes, reference[1])
            values.append(stats)
        collections.append(np.stack(values))
    joint = np.concatenate(collections, axis=0)
    f = macro_f1(joint.sum(1))
    difference = f[:3] - f[3:]
    flat = joint.transpose(0, 2, 3, 1).reshape(-1, n).astype(np.float64)
    rng = np.random.default_rng(8047)
    draws = []
    for _ in range(bootstrap):
        selected = rng.integers(0, len(groups), size=len(groups))
        sample = np.concatenate([rng.choice(groups[i], size=len(groups[i]), replace=True) for i in selected])
        weight = np.bincount(sample, minlength=n).astype(np.float64)
        totals = (flat @ weight).reshape(6, 3, 3)
        fs = macro_f1(totals)
        seeds = rng.integers(0, 3, size=3)
        draws.append(float((fs[:3] - fs[3:])[seeds].mean()))
    return {
        "comparator": comparator, "difference_per_seed": difference.tolist(),
        "mean_difference": float(difference.mean()), "seed_sd": float(difference.std(ddof=1)),
        "fovs_then_cells_ci95": np.quantile(draws, [.025, .975]).tolist(),
        "bootstrap_replicates": bootstrap, "test_fovs": len(groups),
        "scope": "Descriptive paired seed/FOV/cell resampling conditional on one fixed gene partition and three existing test FOVs; no gene-partition or cross-platform uncertainty.",
    }


def main():
    partition = load(ROOT / "partition.json")
    cache, audits, fovs = {}, [], {}
    for split in ("train", "val", "test"):
        path = ROOT / "data" / split if split != "test" else Path("outputs/rebuttal/cache/Lung_test")
        meta = load(path / "metadata.json")
        counts = np.load(path / "counts.npy", mmap_mode="r")
        labels = np.load(path / "labels.npy", mmap_mode="r")
        cache[split] = (labels, counts, meta)
        fovs[split] = set(map(str, meta["fovs"]))
        if split != "test":
            complete = load(path / "complete.json")
            for name, expected in complete["sha256"].items():
                assert digest(path / name) == expected, (split, name)
            assert not np.any(counts[:, partition["heldout_ids"]])
            assert not np.any(labels[:, partition["heldout_ids"]])
            genes = np.load(path / "genes.npy", mmap_mode="r")
            allowed = np.zeros(960, dtype=bool)
            allowed[partition["seen_ids"]] = True
            for lo in range(0, len(genes), 1000000):
                assert allowed[genes[lo:lo + 1000000]].all()
            original = Path("outputs/rebuttal/cache") / f"Lung_{split}"
            orig_meta = load(original / "metadata.json")
            rows = np.asarray(meta["original_cell_indices"])
            assert [orig_meta["cell_ids"][i] for i in rows] == meta["cell_ids"]
            original_labels = np.load(original / "labels.npy", mmap_mode="r")
            original_counts = np.load(original / "counts.npy", mmap_mode="r")
            seen = np.asarray(partition["seen_ids"])
            for lo in range(0, len(rows), 1024):
                rr = rows[lo:lo + 1024]
                np.testing.assert_array_equal(labels[lo:lo + len(rr), seen], original_labels[rr[:, None], seen[None, :]])
                np.testing.assert_array_equal(counts[lo:lo + len(rr), seen], original_counts[rr[:, None], seen[None, :]])
    assert not (fovs["train"] & fovs["val"] or fovs["train"] & fovs["test"] or fovs["val"] & fovs["test"])
    aggregate = {}
    for method in (*METHODS, "global_prior"):
        folders = [ROOT / "runs/global_prior"] if method == "global_prior" else [ROOT / "runs" / method / f"seed{s}" for s in SEEDS]
        results = []
        for folder in folders:
            audits.append(audit(folder, partition, cache))
            results.append(load(folder / "result.json"))
            print("Audited", folder, flush=True)
        aggregate[method] = {"fits": len(results), "heldout": {}, "seen": {}}
        for scope, key in (("heldout", "test"), ("seen", "test_seen")):
            for metric in ("macro_f1", "macro_auroc", "accuracy"):
                values = [r[key][metric] for r in results]
                aggregate[method][scope][metric] = {"mean": float(np.mean(values)), "sd": float(np.std(values, ddof=1)) if len(values) > 1 else None}
            aggregate[method][scope]["class_f1"] = np.mean([r[key]["class_f1"] for r in results], axis=0).tolist()
            aggregate[method][scope]["n_pairs"] = results[0][key]["n_pairs"]
    meta = cache["test"][2]
    comparisons = [paired(method, meta) for method in ("shuffle", "pointfish", "global_prior")]
    with np.load(ROOT / "runs/gpsnet/seed42/test_predictions.npz") as pred:
        test_counts = {"genes": int(len(np.unique(pred["gene_index"]))), "pairs": len(pred["y"]), "cells": int(len(np.unique(pred["cell_index"]))), "fovs": len(fovs["test"])}
    result = {
        "complete": len(audits) == 10, "neural_fits": 9, "audited_artifacts": len(audits),
        "partition": partition, "data": {s: load(ROOT / "data" / s / "complete.json") for s in ("train", "val")},
        "test_heldout_counts": test_counts, "metrics": aggregate, "comparisons": comparisons, "checks": audits,
    }
    target = ROOT / "summary"
    target.mkdir(exist_ok=True)
    atomic_json(target / "results.json", result)
    lines = [
        "# Lung held-out-gene results", "",
        f"Strict same-platform cold-start evaluation: {len(partition['seen_ids'])} seen genes, {len(partition['heldout_ids'])} held-out genes; three training seeds and one fixed gene partition.",
        "Held-out RNAs and labels are absent from training and validation; their embedding/query rows retain seeded initialization. Checkpoints and class thresholds use seen-gene validation only.",
        f"Test: {test_counts['genes']} held-out genes, {test_counts['pairs']:,} present pairs, {test_counts['cells']:,} cells, {test_counts['fovs']} source FOVs.", "",
        "| Method | Held-out macro-F1 (%) | Held-out AUROC (%) | Held-out binary accuracy (%) | Seen-gene macro-F1 (%) |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    def fmt(value):
        return f"{value['mean'] * 100:.2f}" if value["sd"] is None else f"{value['mean'] * 100:.2f} ± {value['sd'] * 100:.2f}"
    for method, data in aggregate.items():
        vals = [fmt(data["heldout"][m]) for m in ("macro_f1", "macro_auroc", "accuracy")]
        lines.append(f"| {DISPLAY[method]} | " + " | ".join(vals + [fmt(data["seen"]["macro_f1"])]) + " |")
    lines += ["", "| Paired difference | Macro-F1 difference (pp) | Descriptive 95% interval |", "| --- | ---: | --- |"]
    for comp in comparisons:
        lo, hi = np.asarray(comp["fovs_then_cells_ci95"]) * 100
        lines.append(f"| GPSNet − {DISPLAY[comp['comparator']]} | {comp['mean_difference'] * 100:+.2f} | [{lo:+.2f}, {hi:+.2f}] |")
    lines += ["", "Intervals resample paired training seeds, FOVs and cells, conditional on one fixed gene partition and only three test FOVs. These results do not establish independent-panel, cross-platform or biological generalization. Inherited configurations were fixed before this follow-up; this is an explicitly post-benchmark diagnostic.", "", "All nine neural fits and the global-prior artifact passed input/label exclusion, saved prediction, validation threshold, checkpoint-selection and frozen-parameter checks."]
    Path("docs/kdd27_heldout_gene_results.md").write_text("\n".join(lines) + "\n")
    print(json.dumps({"complete": result["complete"], "neural_fits": 9, "audited_artifacts": len(audits), "metrics": aggregate}), flush=True)


if __name__ == "__main__":
    main()
