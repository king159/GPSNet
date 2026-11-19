"""Summarize the separate public-human-consensus follow-up, including failures."""

import json
import os
from pathlib import Path

import numpy as np


ROOT = Path("outputs/rebuttal")
SEEDS = (42, 137, 2026)


def f1(stats):
    tp, fp, fn = stats[..., 0], stats[..., 1], stats[..., 2]
    return (2 * tp / np.maximum(2 * tp + fp + fn, 1)).mean(-1)


def cell_stats(y, predicted, cells, n):
    values = np.zeros((n, 4, 3), dtype=np.int64)
    for c in range(4):
        for j, mask in enumerate((predicted[:, c] & y[:, c], predicted[:, c] & ~y[:, c], ~predicted[:, c] & y[:, c])):
            values[:, c, j] = np.bincount(cells[mask], minlength=n)
    return values


def summarize(dataset):
    paths = [ROOT / "manual_validation" / dataset / f"seed{s}" for s in SEEDS]
    if not all((p / "result.json").exists() for p in paths):
        return None
    rows = [json.loads((p / "result.json").read_text()) for p in paths]
    first = np.load(paths[0] / "human_predictions.npz")
    y, cells = first["y"].astype(bool), first["cell_index"]
    n = len(first["cell_ids"])
    annotations = json.loads((ROOT / "manual_validation" / dataset / "data/annotations.json").read_text())
    assert np.array_equal(first["y"], np.asarray([r["human"] for r in annotations]))
    assert np.array_equal(first["gene_index"], np.asarray([r["gene_index"] for r in annotations]))
    assert [str(first["cell_ids"][i]) for i in cells] == [r["cell"] for r in annotations]
    train_meta = json.loads((ROOT / "cache" / f"{dataset}_train/metadata.json").read_text())
    assert not any(str(fov) == "0" for fov in train_meta["fovs"])
    assert first["bento_common_mask"].all()
    truth = first["bento"].astype(bool)
    prior = first["prior_probability"] >= np.asarray(rows[0]["gene_prior_thresholds"])
    gps = []
    none_recall = []
    for folder, row in zip(paths, rows):
        arrays = np.load(folder / "human_predictions.npz")
        assert np.array_equal(arrays["y"], first["y"])
        assert np.array_equal(arrays["gene_index"], first["gene_index"])
        assert np.array_equal(arrays["cell_index"], cells)
        predicted = arrays["probability"] >= np.asarray(row["thresholds"])
        gps.append(cell_stats(y, predicted, cells, n))
        none = ~y.any(1)
        none_recall.append(float((~predicted[none].any(1)).mean()) if none.any() else None)
        protocol = json.loads((folder / "manual_protocol.json").read_text())
        assert protocol["test_fov"] == "0" and "0" not in protocol["remaining_validation_fovs"]
        val_arrays = np.load(folder / "validation_predictions.npz")
        meta = json.loads((ROOT / "cache" / f"{dataset}_val/metadata.json").read_text())
        assert not any(str(meta["fovs"][i]) == "0" for i in val_arrays["cell_index"])
        assert protocol["human_labels_used_for_fitting"] is False
    gps = np.stack(gps)
    assert np.allclose(f1(gps.sum(1)), [r["gpsnet"]["macro_f1"] for r in rows], atol=1e-12, rtol=0)
    comparators = {"gene_prior": cell_stats(y, prior, cells, n), "bento_reference": cell_stats(y, truth, cells, n)}
    comparison = {}
    for name, other in comparators.items():
        rng = np.random.default_rng(62417)
        differences = []
        for _ in range(2000):
            chosen = rng.integers(0, n, size=n)
            seed = rng.integers(0, 3, size=3)
            differences.append(float((f1(gps[:, chosen].sum(1)) - f1(other[chosen].sum(0)))[seed].mean()))
        comparison[name] = {
            "difference": float((f1(gps.sum(1)) - f1(other.sum(0))).mean()),
            "seeds_cells_ci95": np.quantile(differences, [0.025, 0.975]).tolist(),
        }
    return {
        "dataset": dataset,
        "pairs": len(y),
        "cells": n,
        "fovs": 1,
        "gpsnet_f1_mean": float(np.mean([r["gpsnet"]["macro_f1"] for r in rows])),
        "gpsnet_f1_sd": float(np.std([r["gpsnet"]["macro_f1"] for r in rows], ddof=1)),
        "gene_prior_f1": rows[0]["gene_prior"]["macro_f1"],
        "bento_f1": rows[0]["bento_on_common"]["macro_f1"],
        "class_support": y.sum(0).tolist(),
        "gpsnet_class_f1_mean": np.mean([r["gpsnet"]["class_f1"] for r in rows], axis=0).tolist(),
        "bento_class_f1": rows[0]["bento_on_common"]["class_f1"],
        "gene_prior_class_f1": rows[0]["gene_prior"]["class_f1"],
        "none_pairs": int((~y.any(1)).sum()),
        "none_recall_gpsnet_per_seed": none_recall,
        "paired": comparison,
        "scope": "One source FOV per platform; cell/seed resampling is descriptive within this cohort, not cross-FOV uncertainty.",
    }


def main():
    if not os.getenv("SLURM_JOB_ID"):
        raise RuntimeError("Compute node required.")
    result = [r for d in ("NIH3T3", "U2OS") if (r := summarize(d)) is not None]
    target = ROOT / "summary"
    target.mkdir(exist_ok=True)
    (target / "manual_validation.json").write_text(json.dumps(result, indent=2))
    lines = [
        "# Public human consensus results",
        "",
        "This is separate from the computational-reference benchmark. All human examples are from source FOV 0. "
        "Six fresh GPSNet fits exclude that FOV from both training and model/threshold selection. "
        "Test clouds use all available vocabulary-matched RNA, without positive-label filtering.",
        "",
        "| Dataset | Pairs / cells / FOVs | GPSNet macro-F1 (%) | Gene-only prior (%) | Original computational reference (%) |",
        "| --- | --- | --- | --- | --- |",
    ]
    for d in ("NIH3T3", "U2OS"):
        row = next((r for r in result if r["dataset"] == d), None)
        if row:
            lines.append(
                f"| {d} | {row['pairs']} / {row['cells']} / 1 | {100 * row['gpsnet_f1_mean']:.2f} ± {100 * row['gpsnet_f1_sd']:.2f} | {100 * row['gene_prior_f1']:.2f} | {100 * row['bento_f1']:.2f} |"
            )
        else:
            lines.append(f"| {d} | [Pending] | [Pending] | [Pending] | [Pending] |")
    lines.extend(
        [
            "",
            "The GPSNet spread is sample SD across seeds 42, 137 and 2026. Both comparators are deterministic. The reference column scores released target labels, not a rerun of the official Bento classifier. "
            "All methods are evaluated on identical eligible human pairs. No human labels fit thresholds.",
            "",
            "## Paired differences",
            "",
            "| Dataset | Comparator | GPSNet difference (pp) | Descriptive 95% cell/seed interval (pp) |",
            "| --- | --- | --- | --- |",
        ]
    )
    for r in result:
        for name, value in r["paired"].items():
            lo, hi = value["seeds_cells_ci95"]
            lines.append(
                f"| {r['dataset']} | {name} | {100 * value['difference']:+.2f} | [{100 * lo:+.2f}, {100 * hi:+.2f}] |"
            )
    lines.extend(
        [
            "",
            "Intervals use 2,000 paired seed/cell resamples, retaining all genes within a cell. Only one FOV exists per platform, so these intervals cannot establish new-FOV or new-cohort generalization.",
            "",
            "## Class support and per-class F1",
            "",
            "| Dataset | Class | Human positives | GPSNet F1 (%) | Gene prior F1 (%) | Computational reference F1 (%) |",
            "| --- | --- | --- | --- | --- | --- |",
        ]
    )
    for r in result:
        for i, cls in enumerate(("cell_edge", "cytoplasmic", "nuclear", "nuclear_edge")):
            lines.append(
                f"| {r['dataset']} | {cls} | {r['class_support'][i]} | {100 * r['gpsnet_class_f1_mean'][i]:.2f} | {100 * r['gene_prior_class_f1'][i]:.2f} | {100 * r['bento_class_f1'][i]:.2f} |"
            )
    lines.extend(
        [
            "",
            "## Human none-pattern cases",
            "",
            "Human 'none' targets map to four zeros and remain in evaluation. They are not a fifth class in macro-F1.",
            "",
            "| Dataset | Human none pairs | Correctly predicting all four zeros (%), by GPSNet seed |",
            "| --- | --- | --- |",
        ]
    )
    for r in result:
        values = " / ".join(
            f"{100 * x:.2f}" if x is not None else "undefined" for x in r["none_recall_gpsnet_per_seed"]
        )
        lines.append(f"| {r['dataset']} | {r['none_pairs']} | {values} |")
    lines.extend(
        [
            "",
            "## Interpretation",
            "",
            "Training and calibration still use benchmark-curated inputs; human-test inputs are unfiltered within vocabulary. "
            "The study therefore changes both annotation source and input distribution. Historical architecture/settings are inherited. "
            "The data are from the same source cohorts and annotators in the Bento study, not a new biological experiment or independent laboratory validation. "
            "Rare classes have very few positives; all failures and exclusions are retained.",
            "",
            "Protocol and source matching: [kdd27_manual_annotation_protocol.md](kdd27_manual_annotation_protocol.md). "
            "Raw per-pair predictions, source hashes and separate models are under outputs/rebuttal/manual_validation/.",
            "",
        ]
    )
    Path("docs/kdd27_manual_annotation_results.md").write_text("\n".join(lines))
    print(json.dumps({"human_validation_complete": len(result) * 3, "expected": 6}))


if __name__ == "__main__":
    main()
