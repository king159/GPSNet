"""Render complete attention examples and summarize paired sensitivity analyses."""

import json
import os
from pathlib import Path

import matplotlib


matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.colors import LogNorm
from sklearn.decomposition import PCA


ROOT = Path("outputs/rebuttal")
SEEDS = (42, 137, 2026)
FIELDS = (
    "normalized_attention_entropy",
    "top_minus_random",
    "top_minus_radial_matched",
    "permuted_query_bce_increase",
    "mean_query_bce_increase",
)


def render(folder, classes):
    rows = json.loads((folder / "cases.json").read_text())
    arrays = np.load(folder / "attention_maps.npz")
    enrichment = [arrays[f"case{i}_weights"] * len(arrays[f"case{i}_positions"]) for i in range(len(rows))]
    norm = LogNorm(
        vmin=min(0.1, min(float(v.min()) for v in enrichment)), vmax=max(2.0, max(float(v.max()) for v in enrichment))
    )
    with PdfPages(folder / "attention_examples.pdf") as pdf:
        for start in range(0, len(rows), 6):
            fig, axes = plt.subplots(2, 3, figsize=(13, 9), constrained_layout=True)
            used = []
            for ax, ci in zip(axes.flat, range(start, min(start + 6, len(rows)))):
                used.append(ax)
                row = rows[ci]
                xy = arrays[f"case{ci}_coords"]
                pos = arrays[f"case{ci}_positions"]
                ax.scatter(xy[:, 0], xy[:, 1], s=0.5, c="#cccccc", rasterized=True)
                pts = ax.scatter(
                    xy[pos, 0], xy[pos, 1], s=12, c=enrichment[ci], cmap="magma", norm=norm, rasterized=True
                )
                for key in arrays.files:
                    if key.startswith(f"case{ci}_") and "_contour" in key:
                        contour = arrays[key]
                        ax.plot(
                            contour[:, 0], contour[:, 1], color="teal" if "_nucleus_" in key else "gray", linewidth=0.7
                        )
                truth = ", ".join(classes[j] for j, v in enumerate(row["labels"]) if v) or "none"
                prediction = ", ".join(classes[j] for j, v in enumerate(row["prediction"]) if v) or "none"
                ax.set_title(
                    f"{row['cell_id']} / {row['gene']}; n={len(pos)}\n"
                    f"Exact match={row['exact_correct']}; entropy={row['normalized_attention_entropy']:.3f}",
                    fontsize=8.5,
                )
                ax.text(
                    0.02,
                    0.02,
                    f"Reference: {truth}\nPrediction: {prediction}",
                    transform=ax.transAxes,
                    fontsize=6.5,
                    va="bottom",
                    bbox={"facecolor": "white", "alpha": 0.8, "edgecolor": "none"},
                )
                ax.set(xlabel="Standardized RNA x", ylabel="Standardized RNA y")
                ax.set_aspect("equal")
            for ax in axes.flat[len(used) :]:
                ax.set_visible(False)
            fig.colorbar(pts, ax=used, shrink=0.7, label="Attention / uniform attention (log scale; 1 = uniform)")
            fig.suptitle(f"{folder.parent.name}, {folder.name}: fixed selection, all cases retained", fontsize=12)
            pdf.savefig(fig)
            if start == 0:
                fig.savefig(folder / "attention_preview.png", dpi=130)
            plt.close(fig)
    query = np.load(folder / "queries.npz")
    fig, axes = plt.subplots(2, 3, figsize=(13, 7), constrained_layout=True)
    dominant = query["training_label_frequency"].argmax(1)
    abundance = np.log1p(query["mean_abundance"])
    for column, (name, data) in enumerate(
        (
            ("Initial query", query["initial"]),
            ("Trained query", query["trained"]),
            ("Query update", query["trained"] - query["initial"]),
        )
    ):
        pca = PCA(n_components=2, svd_solver="full")
        xy = pca.fit_transform(data)
        pts = axes[0, column].scatter(
            xy[:, 0],
            xy[:, 1],
            c=dominant,
            cmap=plt.get_cmap("tab10", len(classes)),
            s=13,
            vmin=-0.5,
            vmax=len(classes) - 0.5,
        )
        axes[0, column].set_title(name)
        points = axes[1, column].scatter(xy[:, 0], xy[:, 1], c=abundance, cmap="viridis", s=13)
        for ax in axes[:, column]:
            ax.set(
                xlabel=f"PC1 ({100 * pca.explained_variance_ratio_[0]:.1f}%)",
                ylabel=f"PC2 ({100 * pca.explained_variance_ratio_[1]:.1f}%)",
            )
    bar = fig.colorbar(pts, ax=list(axes[0]), shrink=0.8, label="Dominant training reference class")
    bar.set_ticks(range(len(classes)), labels=classes)
    fig.colorbar(points, ax=list(axes[1]), shrink=0.8, label="Log(1 + mean abundance)")
    fig.suptitle("Separate descriptive PCA projections; axes are not aligned across columns")
    fig.savefig(folder / "query_initial_trained_update.pdf")
    fig.savefig(folder / "query_initial_trained_update.png", dpi=140)
    plt.close(fig)


def aggregate(dataset, folders):
    cases = [json.loads((p / "cases.json").read_text()) for p in folders]
    keys = [[(r["fov"], r["cell_id"], r["gene_index"]) for r in rows] for rows in cases]
    if not all(k == keys[0] for k in keys):
        raise ValueError("Interpretation aggregation requires identical selected cases across seeds.")
    cell_keys = list(dict.fromkeys(k[:2] for k in keys[0]))
    case_cells = np.asarray([cell_keys.index(k[:2]) for k in keys[0]])
    fovs = np.asarray([k[0] for k in cell_keys])
    groups = [np.flatnonzero(fovs == f) for f in sorted(set(fovs))]
    counts = np.bincount(case_cells, minlength=len(cell_keys))
    result = {
        "dataset": dataset,
        "seeds": list(SEEDS),
        "cells": len(cell_keys),
        "cases_per_seed": len(keys[0]),
        "fovs": len(groups),
    }
    rng = np.random.default_rng(42719)
    for field in FIELDS:
        values = np.asarray([[r[field] for r in rows] for rows in cases])
        sums = np.stack([np.bincount(case_cells, weights=v, minlength=len(cell_keys)) for v in values])
        draws = []
        for _ in range(2000):
            picked = np.concatenate([rng.choice(g, len(g), replace=True) for g in groups])
            weights = np.bincount(picked, minlength=len(cell_keys))
            seed_sample = rng.integers(0, 3, 3)
            draws.append(float(((sums @ weights) / (counts @ weights))[seed_sample].mean()))
        result[field] = {
            "mean": float(values.mean()),
            "seed_means": values.mean(1).tolist(),
            "seed_sd": float(values.mean(1).std(ddof=1)),
            "seeds_and_cells_within_observed_fovs_ci95": np.quantile(draws, [0.025, 0.975]).tolist(),
        }
    result["exact_match_fraction_by_seed"] = [float(np.mean([r["exact_correct"] for r in rows])) for rows in cases]
    result["scope"] = (
        "Case-weighted mean over a fixed small subset. Paired seeds and cells are resampled within observed FOVs; "
        "genes within cells stay together. These are descriptive sensitivity intervals, not biological validation."
    )
    return result


def main():
    if not os.getenv("SLURM_JOB_ID"):
        raise RuntimeError("Compute node required.")
    target = ROOT / "summary"
    target.mkdir(exist_ok=True)
    aggregated = []
    report = [
        "# Query, attention and shuffle diagnostics",
        "",
        "All examples are selected by fixed cell/gene ordering before inspecting predictions. "
        "The analysis measures predictive sensitivity to count-preserving input changes, not a causal biological effect.",
        "",
        "| Dataset | Cells / cases per seed | Attention entropy | Top − random ΔBCE [95% interval] | Top − radial-matched ΔBCE [95% interval] |",
        "| --- | --- | --- | --- | --- |",
    ]
    for dataset in ("NIH3T3", "U2OS", "Lung"):
        folders = [ROOT / "interpretation" / dataset / f"seed{s}" for s in SEEDS]
        classes = json.loads((ROOT / "cache" / f"{dataset}_test/metadata.json").read_text())["classes"]
        for folder in folders:
            if (folder / "result.json").exists() and not (folder / "render_complete.json").exists():
                render(folder, classes)
                (folder / "render_complete.json").write_text(
                    json.dumps(
                        {
                            "all_selected_cases": True,
                            "color_scale": "attention / uniform, common across report, logarithmic",
                        }
                    )
                )
        if not all((p / "result.json").exists() for p in folders):
            report.append(f"| {dataset} | [Pending] | [Pending] | [Pending] | [Pending] |")
            continue
        result = aggregate(dataset, folders)
        aggregated.append(result)
        values = []
        for field in ("top_minus_random", "top_minus_radial_matched"):
            value = result[field]
            lo, hi = value["seeds_and_cells_within_observed_fovs_ci95"]
            values.append(f"{value['mean']:+.4f} [{lo:+.4f}, {hi:+.4f}]")
        report.append(
            f"| {dataset} | {result['cells']} / {result['cases_per_seed']} | {result['normalized_attention_entropy']['mean']:.4f} | "
            + " | ".join(values)
            + " |"
        )
    report.extend(
        [
            "",
            "Intervals resample matched model seeds and cells within the observed FOVs (2,000 repetitions), preserving all selected genes within a cell. "
            "The selected subset is small. Per-seed SD can also include Monte Carlo variation from the three perturbation controls; it is not pure training uncertainty.",
            "",
            "Attention is the final cross-attention averaged over heads. Entropy is normalized by log(number of target-gene RNAs), so 1 is uniform. "
            "Maps use attention divided by uniform attention with a shared logarithmic color scale within each report. All selected successes and failures are included.",
            "",
            "Initial, trained and update-query PCA plots are descriptive and use separate projections. Correlations with training label profiles "
            "are identity-prior diagnostics, not independent biological annotations or independent-pair significance tests.",
            "",
            "## Query substitutions",
            "",
            "| Dataset | Permuted-query ΔBCE [95% interval] | Mean-query ΔBCE [95% interval] | Exact label-set match across selected cases, by seed |",
            "| --- | --- | --- | --- |",
        ]
    )
    for result in aggregated:
        values = []
        for field in ("permuted_query_bce_increase", "mean_query_bce_increase"):
            value = result[field]
            lo, hi = value["seeds_and_cells_within_observed_fovs_ci95"]
            values.append(f"{value['mean']:+.4f} [{lo:+.4f}, {hi:+.4f}]")
        fractions = ", ".join(f"{100 * x:.1f}%" for x in result["exact_match_fraction_by_seed"])
        report.append(f"| {result['dataset']} | " + " | ".join(values) + f" | {fractions} |")

    report.extend(
        [
            "",
            "## Query representation correlations",
            "",
            "Partial rank correlations with training label-profile similarity, controlling abundance and detection prevalence. Values are mean ± SD over seeds; gene pairs are dependent.",
            "",
            "| Dataset | Initial query | Trained query | Query update | Sampled genes |",
            "| --- | --- | --- | --- | --- |",
        ]
    )
    for dataset in ("NIH3T3", "U2OS", "Lung"):
        files = [ROOT / "interpretation" / dataset / f"seed{s}/query_diagnostics.json" for s in SEEDS]
        if not all(p.exists() for p in files):
            continue
        diagnostics = [json.loads(p.read_text()) for p in files]
        values = []
        for kind in ("initial", "trained", "update"):
            x = [r[kind]["partial_rank_correlation"] for r in diagnostics]
            values.append(f"{np.mean(x):+.4f} ± {np.std(x, ddof=1):.4f}")
        report.append(f"| {dataset} | " + " | ".join(values) + f" | {diagnostics[0]['sampled_genes']} |")
    stability = []
    report.extend(
        [
            "",
            "## Shuffle realization sensitivity",
            "",
            "Each draw uses the same validation-selected checkpoint, with its own validation-only thresholds. Predictions are not ensembled.",
            "",
            "| Dataset | Training seed | Macro-F1 (%) for draws 271828 / 314159 / 577215 | Range (pp) |",
            "| --- | --- | --- | --- |",
        ]
    )
    for path in sorted((ROOT / "shuffle_stability").glob("*/*/result.json")):
        row = json.loads(path.read_text())
        values = [draw["test"]["macro_f1"] for draw in row["draws"]]
        stability.append(
            {"dataset": row["dataset"], "seed": row["seed"], "f1": values, "range": max(values) - min(values)}
        )
        report.append(
            f"| {row['dataset']} | {row['seed']} | "
            + " / ".join(f"{100 * v:.2f}" for v in values)
            + f" | {100 * (max(values) - min(values)):.2f} |"
        )
    report.extend(
        [
            "",
            "## Artifacts",
            "",
            "- Each run: outputs/rebuttal/interpretation/<dataset>/seed<seed>/ (all attention examples, query plots, raw arrays and case-level perturbations).",
            "- Aggregate sensitivity results: outputs/rebuttal/summary/interpretation.json.",
            "- Shuffle results: outputs/rebuttal/shuffle_stability/<dataset>/seed<seed>/result.json.",
            "",
        ]
    )
    (target / "interpretation.json").write_text(json.dumps(aggregated, indent=2))
    (target / "shuffle_stability.json").write_text(json.dumps(stability, indent=2))
    Path("docs/kdd27_rebuttal_interpretation.md").write_text("\n".join(report))
    print(json.dumps({"interpretation_datasets_complete": len(aggregated), "shuffle_stability_runs": len(stability)}))


if __name__ == "__main__":
    main()
