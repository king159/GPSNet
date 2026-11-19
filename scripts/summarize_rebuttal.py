"""Summarize completed runs; never invent missing seeds or substitute smoke results."""

import argparse
import json
import os
import sys
from pathlib import Path


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from src.rebuttal.data import VOCAB
from src.rebuttal.runner import atomic_json


SEEDS = (42, 137, 2026)
VARIANTS = ("gene_only", "abundance", "shuffle", "gpsnet", "baseline", "full_attention", "boundary", "pointfish")
DISPLAY = {
    "gene_only": "Gene-only prior",
    "abundance": "Gene + abundance",
    "shuffle": "Retrained spatial shuffle",
    "gpsnet": "GPSNet",
    "baseline": "Set Transformer / PTv3",
    "full_attention": "Matched full attention",
    "boundary": "GPSNet + boundaries",
    "pointfish": "PointFISH 2D RNA-only",
}
ROOT = Path("outputs/rebuttal")


def paths(dataset, variant):
    folder = ROOT / "runs" / dataset / variant
    if variant == "gene_only":
        return [folder]
    return [folder / f"seed{s}" for s in SEEDS]


def macro_f1(stats):
    tp, fp, fn = stats[..., 0], stats[..., 1], stats[..., 2]
    return (2 * tp / np.maximum(2 * tp + fp + fn, 1)).mean(-1)


def cell_stats(folder, n_cells):
    p = np.load(folder / "test_predictions.npz")
    thresholds = np.asarray(json.loads((folder / "result.json").read_text())["thresholds"])
    truth = p["y"].astype(bool)
    pred = p["probability"] >= thresholds
    cell = p["cell_index"]
    gene = p["gene_index"]
    result = np.zeros((n_cells, truth.shape[1], 3), dtype=np.int64)
    for c in range(truth.shape[1]):
        for j, mask in enumerate((pred[:, c] & truth[:, c], pred[:, c] & ~truth[:, c], ~pred[:, c] & truth[:, c])):
            result[:, c, j] = np.bincount(cell[mask], minlength=n_cells)
    return result, cell, gene


def paired(dataset, variant, bootstrap=2000):
    meta = json.loads((ROOT / "cache" / f"{dataset}_test" / "metadata.json").read_text())
    n = len(meta["cell_ids"])
    gps = []
    other = []
    reference = None
    for folders, collection in ((paths(dataset, "gpsnet"), gps), (paths(dataset, variant), other)):
        for folder in folders:
            stats, cell, gene = cell_stats(folder, n)
            if reference is None:
                reference = (cell, gene)
            elif not (np.array_equal(cell, reference[0]) and np.array_equal(gene, reference[1])):
                raise ValueError("Paired comparisons require identical ordered cell-gene pairs.")
            collection.append(stats)
    if len(other) == 1:
        other = other * 3
    gps = np.stack(gps)
    other = np.stack(other)
    joint = np.concatenate([gps, other], 0)
    flat = joint.transpose(0, 2, 3, 1).reshape(-1, n).astype(np.float64)
    original = macro_f1(joint.sum(1))
    difference = original[:3] - original[3:]
    fovs = np.asarray(meta["fovs"]).astype(str)
    groups = [np.flatnonzero(fovs == f) for f in sorted(set(fovs))]
    rng = np.random.default_rng(8047)
    result = {
        "dataset": dataset,
        "comparator": variant,
        "paired_seeds": list(SEEDS),
        "difference_per_seed": difference.tolist(),
        "mean_difference": float(difference.mean()),
        "seed_sd": float(difference.std(ddof=1)),
        "test_cells": n,
        "test_fovs": len(groups),
        "bootstrap_replicates": bootstrap,
    }
    for mode in ("cells_within_observed_fovs", "fovs_then_cells"):
        draws = []
        for _ in range(bootstrap):
            selected = (
                range(len(groups))
                if mode == "cells_within_observed_fovs"
                else rng.integers(0, len(groups), size=len(groups))
            )
            sample = np.concatenate([rng.choice(groups[i], size=len(groups[i]), replace=True) for i in selected])
            weight = np.bincount(sample, minlength=n).astype(np.float64)
            totals = (flat @ weight).reshape(6, joint.shape[2], 3)
            f = macro_f1(totals)
            seeds = rng.integers(0, 3, size=3)
            draws.append(float((f[:3] - f[3:])[seeds].mean()))
        result[mode + "_ci95"] = np.quantile(draws, [0.025, 0.975]).tolist()
    loo = {}
    for fov in sorted(set(fovs)):
        keep = fovs != fov
        f = macro_f1(joint[:, keep].sum(1))
        loo[fov] = float(np.mean(f[:3] - f[3:]))
    result["leave_one_fov_out_difference"] = loo
    result["scope"] = (
        "Paired training seeds and clustered test sampling; only 2/3/7 FOVs. Intervals do not establish cross-platform or population-level biological generalization."
    )
    return result


def summarize_complexity():
    rows = []
    for g in (130, 960, 3721):
        path = ROOT / "complexity" / f"G{g}" / "measurements.json"
        if path.exists():
            rows.extend(json.loads(path.read_text()))
    if not rows:
        return None
    target = ROOT / "summary"
    target.mkdir(exist_ok=True)
    import csv

    with (target / "complexity.csv").open("w") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "L",
                "G",
                "mode",
                "status",
                "parameters",
                "inference_ms",
                "encoder_ms",
                "decoder_ms",
                "inference_peak_GB",
                "training_step_ms",
                "training_peak_GB",
                "knn_cpu_ms",
                "end_to_end_ms",
            ],
        )
        writer.writeheader()
        for r in rows:
            out = {k: r[k] for k in ("L", "G", "mode", "status", "parameters")}
            if r["status"] == "complete":
                out.update(
                    inference_ms=r["inference"]["full_model_ms"]["median"],
                    encoder_ms=r["inference"]["encoder_ms"]["median"],
                    decoder_ms=r["inference"]["decoder_ms"]["median"],
                    inference_peak_GB=r["inference"]["peak_allocated_bytes"] / 1e9,
                    training_step_ms=r["training"]["median_ms"],
                    training_peak_GB=r["training"]["peak_allocated_bytes"] / 1e9,
                    knn_cpu_ms=r["knn_cpu_ms"],
                    end_to_end_ms=float(np.median(r["end_to_end_wall_ms"])),
                )
            writer.writerow(out)
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 4, figsize=(18, 4), constrained_layout=True)
    colors = {130: "#2878B5", 960: "#C85D17", 3721: "#5A3D9A"}
    for g in colors:
        for mode in ("knn", "full"):
            group = sorted(
                [r for r in rows if r["G"] == g and r["mode"] == mode and r["status"] == "complete"],
                key=lambda r: r["L"],
            )
            if not group:
                continue
            x = [r["L"] for r in group]
            values = [
                [r["inference"]["full_model_ms"]["median"] for r in group],
                [r["inference"]["peak_allocated_bytes"] / 1e9 for r in group],
                [r["training"]["median_ms"] for r in group],
                [float(np.median(r["end_to_end_wall_ms"])) for r in group],
            ]
            for ax, y in zip(axes, values):
                ax.plot(
                    x,
                    y,
                    color=colors[g],
                    linestyle="-" if mode == "knn" else "--",
                    marker="o",
                    ms=3,
                    label=f"G={g}, {mode}",
                )
                ax.set_xscale("log", base=2)
                ax.set_xlabel("RNA molecules L")
                ax.grid(alpha=0.2)
    for ax, title, ylabel in zip(
        axes,
        ["Full forward", "Inference peak allocated", "Forward + backward + AdamW", "CPU KNN + transfer + forward"],
        ["Time (ms)", "Memory (GB)", "Step time (ms)", "Wall time (ms)"],
    ):
        ax.set_title(title)
        ax.set_ylabel(ylabel)
    axes[0].set_yscale("log")
    axes[2].set_yscale("log")
    axes[3].set_yscale("log")
    axes[0].legend(fontsize=7)
    fig.savefig(target / "complexity.pdf")
    fig.savefig(target / "complexity.png", dpi=180)
    plt.close(fig)
    return {
        "cases": len(rows),
        "complete": sum(r["status"] == "complete" for r in rows),
        "oom": sum(r["status"] == "oom" for r in rows),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--bootstrap", type=int, default=2000)
    args = parser.parse_args()
    if not os.getenv("SLURM_JOB_ID"):
        raise RuntimeError("Compute node required.")
    target = ROOT / "summary"
    target.mkdir(exist_ok=True)
    summary = {}
    tables = []
    comparisons = []
    core_complete = 0
    for dataset in VOCAB:
        summary[dataset] = {}
        tables.extend(
            [
                f"## {dataset}",
                "",
                "| Method | Completed | Macro-F1 (%) | AUROC (%) | Binary accuracy (%) |",
                "| --- | --- | --- | --- | --- |",
            ]
        )
        for variant in VARIANTS:
            if variant == "boundary" and dataset != "U2OS":
                continue
            result_paths = paths(dataset, variant)
            done = [json.loads((p / "result.json").read_text()) for p in result_paths if (p / "result.json").exists()]
            if variant in ("baseline", "pointfish"):
                method = (
                    ("set_transformer" if dataset == "NIH3T3" else "ptv3") if variant == "baseline" else "pointfish"
                )
                selection = ROOT / "selections" / f"{dataset}_{method}.json"
                if not selection.exists() or not json.loads(selection.read_text()).get("complete"):
                    done = []  # Do not expose or cache untuned candidates as final comparators.
            entry = {"completed": len(done), "expected": len(result_paths)}
            if variant != "gene_only":
                core_complete += len(done)
            text = []
            for metric in ("macro_f1", "macro_auroc", "accuracy"):
                values = [r["test"][metric] for r in done]
                if values:
                    entry[metric] = {
                        "mean": float(np.mean(values)),
                        "sd": float(np.std(values, ddof=1)) if len(values) > 1 else None,
                    }
                    text.append(
                        f"{100 * np.mean(values):.2f}"
                        + (f" ± {100 * np.std(values, ddof=1):.2f}" if len(values) > 1 else "")
                    )
                else:
                    text.append("[Pending]")
            entry["seeds"] = [r.get("seed") for r in done]
            summary[dataset][variant] = entry
            tables.append(f"| {DISPLAY[variant]} | {len(done)}/{len(result_paths)} | " + " | ".join(text) + " |")
        tables.append("")
        if summary[dataset]["gpsnet"]["completed"] == 3:
            for variant in VARIANTS:
                if variant == "gpsnet" or variant not in summary[dataset]:
                    continue
                entry = summary[dataset][variant]
                if entry["completed"] != entry["expected"]:
                    continue
                path = target / f"paired_{dataset}_{variant}.json"
                if path.exists():
                    comparison = json.loads(path.read_text())
                else:
                    comparison = paired(dataset, variant, args.bootstrap)
                    atomic_json(path, comparison)
                comparisons.append(comparison)
    tables.extend(
        [
            "## Paired macro-F1 differences",
            "",
            "Positive differences favor GPSNet. Confidence intervals resample paired seeds, FOVs and cells. They are limited by the small number of test FOVs.",
            "",
            "| Dataset | Comparator | Difference (pp) | Clustered 95% interval (pp) | Test FOVs |",
            "| --- | --- | --- | --- | --- |",
        ]
    )
    for row in comparisons:
        lo, hi = row["fovs_then_cells_ci95"]
        tables.append(
            f"| {row['dataset']} | {DISPLAY[row['comparator']]} | {100 * row['mean_difference']:+.2f} | [{100 * lo:+.2f}, {100 * hi:+.2f}] | {row['test_fovs']} |"
        )
    complexity = summarize_complexity()
    interp = [json.loads(p.read_text()) for p in (ROOT / "interpretation").glob("*/*/result.json")]
    manual_complete = len(list((ROOT / "manual_validation").glob("*/seed*/result.json")))
    atomic_json(
        target / "results.json",
        {
            "core_training_complete": core_complete,
            "core_training_expected": 57,
            "additional_baseline_training_candidates": 36,
            "manual_training_complete": manual_complete,
            "manual_training_expected": 6,
            "intended_scientific_neural_fits": 99,
            "datasets": summary,
            "paired": comparisons,
            "complexity": complexity,
            "interpretation": interp,
        },
    )
    report = [
        "# Rebuttal results",
        "",
        f"Core training and evaluation complete: **{core_complete}/57**. " + ("All planned core rows are complete." if core_complete == 57 else "Incomplete rows are provisional."),
        "",
        "All reported thresholds are fitted on validation predictions. SD is over training seeds. These scores measure agreement with computational references. NIH3T3/U2OS are conditional on finite-reference, pattern-positive input curation; they are not an unfiltered raw-input evaluation or independent biological validation.",
        "",
        *tables,
        "",
        "## Additional analyses",
        "",
        f"- Full-model complexity: {complexity}. Detailed measurements and figures: outputs/rebuttal/summary/complexity.csv and complexity.pdf.",
        f"- Query/attention analyses completed: {len(interp)}/9. Every selected attention example, including failures, is retained. See [kdd27_rebuttal_interpretation.md](kdd27_rebuttal_interpretation.md).",
        f"- Public-human-consensus follow-up: {manual_complete}/6 fresh fits complete. See [kdd27_manual_annotation_results.md](kdd27_manual_annotation_results.md). This is a same-cohort, single-FOV assessment, not new-cohort or wet-lab validation.",
        "- Total intended neural fits: 99 (57 selected core + 36 extra baseline candidates + 6 human-label follow-ups), excluding discarded attempts.",
        "- External validation audit: [kdd27_external_validation_audit.md](kdd27_external_validation_audit.md).",
        "- Frozen protocol and disclosed baseline fixes: [kdd27_rebuttal_run_protocol.md](kdd27_rebuttal_run_protocol.md).",
        "",
    ]
    Path("docs/kdd27_rebuttal_results.md").write_text("\n".join(report))
    print(
        json.dumps(
            {
                "core_complete": core_complete,
                "paired_comparisons": len(comparisons),
                "complexity": complexity,
                "interpretation": len(interp),
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
