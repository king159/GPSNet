"""Predeclared query diagnostics and held-out attention/perturbation analysis."""

import argparse
import hashlib
import json
import os
import sys
import time
from collections import defaultdict
from pathlib import Path


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pyarrow.parquet as pq
import shapely
import torch
from scipy.stats import rankdata
from sklearn.decomposition import PCA

from src.data.gene2int import LUNG_GENE2INT, NIH3T3_GENE2INT, U2OS_GENE2INT
from src.rebuttal.data import VOCAB, RebuttalDataset
from src.rebuttal.runner import atomic_json, build_model, forward, seed_all, to_device


def key(text):
    return hashlib.sha256(str(text).encode()).hexdigest()


def selected_cases(data):
    """Round-robin FOVs, deterministic SHA256 cell/gene order, no labels/scores."""
    groups = defaultdict(list)
    for i, (cell, fov) in enumerate(zip(data.meta["cell_ids"], data.meta["fovs"])):
        candidates = np.flatnonzero(np.asarray(data.counts[i]) >= 10)
        if len(candidates) >= 2:
            groups[str(fov)].append(i)
    for fov in groups:
        groups[fov].sort(key=lambda i: key(data.meta["cell_ids"][i]))
    ordered = []
    for offset in range(4):
        for fov in sorted(groups):
            if len(groups[fov]) > offset:
                ordered.append(groups[fov][offset])
    cases = []
    for i in ordered[:12]:
        candidates = np.flatnonzero(np.asarray(data.counts[i]) >= 10).tolist()
        candidates.sort(key=lambda g: key(f"{data.meta['cell_ids'][i]}:{g}"))
        for g in candidates[:2]:
            count = int(data.counts[i, g])
            if int(data.counts[i].sum()) - count >= max(1, int(0.2 * count)):
                cases.append(
                    {
                        "cell_index": i,
                        "cell_id": data.meta["cell_ids"][i],
                        "fov": str(data.meta["fovs"][i]),
                        "gene_index": g,
                        "molecules": count,
                    }
                )
    return cases


def residual_correlation(x, y, controls):
    a = np.column_stack([np.ones(len(x)), controls])
    rx = x - a @ np.linalg.lstsq(a, x, rcond=None)[0]
    ry = y - a @ np.linalg.lstsq(a, y, rcond=None)[0]
    return float(np.corrcoef(rx, ry)[0, 1])


def query_diagnostics(model, initial, train, output):
    queries = model.gene_queries.weight.detach().float().cpu().numpy()
    seen = np.asarray(train.counts) > 0
    n = seen.sum(0)
    target = np.einsum("ngc,ng->gc", np.asarray(train.labels).astype(np.float64), seen) / np.maximum(n[:, None], 1)
    abundance = np.asarray(train.counts, dtype=np.float64).sum(0) / np.maximum(n, 1)
    eligible = np.flatnonzero(n >= 5)
    rng = np.random.default_rng(811)
    chosen = np.sort(rng.choice(eligible, size=min(256, len(eligible)), replace=False))
    left, right = np.triu_indices(len(chosen), 1)
    ids_a, ids_b = chosen[left], chosen[right]
    label_similarity = -np.linalg.norm(target[ids_a] - target[ids_b], axis=1)
    controls = np.column_stack(
        [
            np.abs(np.log1p(abundance[ids_a]) - np.log1p(abundance[ids_b])),
            np.abs(np.log1p(n[ids_a]) - np.log1p(n[ids_b])),
        ]
    )
    controls = np.column_stack([rankdata(controls[:, j]) for j in range(controls.shape[1])])
    summary = {
        "eligible_genes": len(eligible),
        "sampled_genes": len(chosen),
        "gene_pairs": len(left),
        "selection": "fixed RNG 811; at least five training cells; up to 256 genes",
        "interpretation": "descriptive pairwise correlations, not independent-pair hypothesis tests",
        "nuisance_controls": [
            "difference in log mean detected-gene abundance",
            "difference in log training detection prevalence",
        ],
    }
    for name, q in [("initial", initial), ("trained", queries), ("update", queries - initial)]:
        unit = q / np.maximum(np.linalg.norm(q, axis=1, keepdims=True), 1e-12)
        similarity = np.einsum("nd,nd->n", unit[ids_a], unit[ids_b])
        summary[name] = {
            "spearman_with_training_label_profile": float(
                np.corrcoef(rankdata(similarity), rankdata(label_similarity))[0, 1]
            ),
            "partial_rank_correlation": residual_correlation(
                rankdata(similarity), rankdata(label_similarity), controls
            ),
        }
    displacement = np.linalg.norm(queries - initial, axis=1)
    summary["query_update_norm"] = {"mean": float(displacement.mean()), "median": float(np.median(displacement))}
    atomic_json(output / "query_diagnostics.json", summary)
    np.savez_compressed(
        output / "queries.npz",
        gene_index=chosen,
        initial=initial[chosen],
        trained=queries[chosen],
        training_label_frequency=target[chosen],
        mean_abundance=abundance[chosen],
        training_detection_cells=n[chosen],
    )
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    xy = PCA(n_components=2).fit_transform(queries[chosen])
    fig, axes = plt.subplots(1, 2, figsize=(9, 4), constrained_layout=True)
    for ax, color, title in zip(
        axes,
        [target[chosen].argmax(1), np.log1p(abundance[chosen])],
        ["Dominant training reference class", "Log mean abundance"],
    ):
        if title == "Dominant training reference class":
            pts = ax.scatter(
                xy[:, 0],
                xy[:, 1],
                c=color,
                s=12,
                cmap=plt.get_cmap("tab10", len(train.meta["classes"])),
                vmin=-0.5,
                vmax=len(train.meta["classes"]) - 0.5,
            )
        else:
            pts = ax.scatter(xy[:, 0], xy[:, 1], c=color, s=12, cmap="viridis")

        ax.set(title=title, xlabel="Query PC1", ylabel="Query PC2")
        colorbar = fig.colorbar(pts, ax=ax)
        if title == "Dominant training reference class":
            colorbar.set_ticks(range(len(train.meta["classes"])), labels=train.meta["classes"])

    fig.savefig(output / "query_pca.pdf")
    fig.savefig(output / "query_pca.png", dpi=160)
    plt.close(fig)
    return summary


@torch.inference_mode()
def attention(model, batch, gene):
    captured = {}
    module = model.decoder_blocks[-1].cross_attn

    def hook(_module, args, kwargs):
        captured["q"] = args[0]
        captured["encoder"] = args[1] if len(args) > 1 else kwargs["encoder_hidden_states"]

    handle = module.register_forward_pre_hook(hook, with_kwargs=True)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        logits, _ = forward(model, batch, "gpsnet")
    handle.remove()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        q = module.q_proj(captured["q"])[0, gene].reshape(module.num_heads, module.head_dim)
        k = module.k_proj(captured["encoder"])[0].reshape(-1, module.num_heads, module.head_dim)
    positions = (batch["genes"][0] == gene).nonzero().flatten()
    score = torch.einsum("hd,mhd->hm", q.float(), k[positions].float()) / (module.head_dim**0.5)
    weights = score.softmax(-1).mean(0)
    return logits[0, gene].float().cpu().numpy(), positions.cpu().numpy(), weights.cpu().numpy()


@torch.inference_mode()
def predict_logits(model, batch, gene):
    with torch.autocast("cuda", dtype=torch.bfloat16):
        logits, _ = forward(model, batch, "gpsnet")
    return logits[0, gene].float().cpu().numpy()


def perturbation(model, batch, gene, positions, weights, rng):
    amount = max(1, int(0.2 * len(positions)))
    top = positions[np.argsort(weights, kind="stable")[-amount:]]
    all_genes = batch["genes"][0].cpu().numpy()
    others = np.flatnonzero((all_genes != gene) & (all_genes < VOCAB[model.rebuttal_dataset]))
    partner = rng.choice(others, size=amount, replace=False)
    coords = batch["coords"][0].cpu().numpy()
    radius = np.linalg.norm(coords[positions] - coords.mean(0), axis=1)
    bins = np.minimum(np.searchsorted(np.quantile(radius, [0.2, 0.4, 0.6, 0.8]), radius, side="right"), 4)
    top_local = np.argsort(weights, kind="stable")[-amount:]
    selections = [("top_attention", top)]
    for r in range(3):
        selections.append((f"random_{r}", rng.choice(positions, size=amount, replace=False)))
        matched = []
        for b in range(5):
            number = int(np.sum(bins[top_local] == b))
            pool = positions[bins == b]
            if number:
                matched.extend(rng.choice(pool, size=number, replace=False).tolist())
        selections.append((f"radial_matched_{r}", np.asarray(matched, dtype=int)))
    outputs = {}
    original = batch["genes"]
    for name, selected in selections:
        changed = original.clone()
        source = torch.as_tensor(selected, device="cuda")
        dest = torch.as_tensor(partner, device="cuda")
        changed[0, source] = original[0, dest]
        changed[0, dest] = original[0, source]
        # Coordinates, cell point cloud, KNN, gene counts and target presence unchanged.
        edited = {**batch, "genes": changed}
        outputs[name] = {
            "logits": predict_logits(model, edited, gene).tolist(),
            "target_positions": selected.tolist(),
            "partner_positions": partner.tolist(),
        }
    return outputs


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", choices=VOCAB, required=True)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    if not os.getenv("SLURM_JOB_ID"):
        raise RuntimeError("Compute GPU required.")
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = True
    source = Path(f"outputs/rebuttal/runs/{args.dataset}/gpsnet/seed{args.seed}")
    output = Path(f"outputs/rebuttal/interpretation/{args.dataset}/seed{args.seed}")
    output.mkdir(parents=True, exist_ok=True)
    # Sources may still be finishing when this follow-up reaches the GPU queue.
    while not (source / "result.json").exists():
        print("Waiting for final validation-selected source model", source, flush=True)
        time.sleep(30)
    seed_all(args.seed)
    model, _ = build_model(args.dataset, "gpsnet", args.seed)
    initial = model.gene_queries.weight.detach().numpy().copy()
    model.load_state_dict(torch.load(source / "best.pt", map_location="cpu", weights_only=True))
    model.cuda().eval()
    model.rebuttal_dataset = args.dataset
    train = RebuttalDataset(args.dataset, "train", "gene_only")
    query_summary = query_diagnostics(model, initial, train, output)
    data = RebuttalDataset(args.dataset, "test", "gpsnet")
    cases = selected_cases(data)
    geometry_table = pq.read_table(
        data.root / f"{args.dataset}_test_cells.parquet",
        columns=["cell_shape", "nucleus_shape", "coordinate_mean", "coordinate_std"],
    )
    protocol = {
        "cases": cases,
        "selection": "FOV round-robin with at most four cells per FOV and twelve cells total; SHA256 cell/gene order; two genes per cell with >=10 RNAs; labels and predictions not used",
        "attention": "final decoder cross-attention, corresponding gene only, average over 12 heads",
        "perturbation": "swap gene identities at 20% of target-gene positions with other-gene positions; preserve all gene counts, point cloud, KNN, target presence",
        "controls": "three uniform random selections and three target-gene radial-quintile-matched selections; identical partner positions across arms",
        "query_controls": "gene-query permutation and replacement with the mean query; RNA IDs and decoder gene mask unchanged",
        "causal_claim": False,
        "source_checkpoint": str(source / "best.pt"),
        "source_best": json.loads((source / "best.json").read_text()),
    }
    atomic_json(output / "protocol.json", protocol)
    vocab = {"NIH3T3": NIH3T3_GENE2INT, "U2OS": U2OS_GENE2INT, "Lung": LUNG_GENE2INT}[args.dataset]
    inverse = {v: k for k, v in vocab.items()}
    thresholds = np.asarray(json.loads((source / "thresholds.json").read_text())["thresholds"])
    original_queries = model.gene_queries.weight.detach().clone()
    permutation = torch.randperm(len(original_queries), generator=torch.Generator().manual_seed(412)).cuda()
    rng = np.random.default_rng(905)
    rows = []
    arrays = {}
    for ci, case in enumerate(cases):
        item = data[case["cell_index"]]
        batch = to_device(data.collate_fn([item]))
        gene = case["gene_index"]
        original, positions, weights = attention(model, batch, gene)
        y = item["labels"][gene].numpy()
        probability = 1 / (1 + np.exp(-original))
        interventions = perturbation(model, batch, gene, positions, weights, rng)
        with torch.no_grad():
            model.gene_queries.weight.copy_(original_queries[permutation])
            permuted = predict_logits(model, batch, gene)
            model.gene_queries.weight.copy_(original_queries.mean(0, keepdim=True).expand_as(original_queries))
            mean_query = predict_logits(model, batch, gene)
            model.gene_queries.weight.copy_(original_queries)

        def bce(z):
            z = np.asarray(z, dtype=np.float64)
            return float(np.mean(np.logaddexp(0, z) - y * z))

        changes = {name: bce(x["logits"]) - bce(original) for name, x in interventions.items()}
        row = {
            **case,
            "gene": inverse[gene],
            "labels": y.astype(int).tolist(),
            "logits": original.tolist(),
            "probability": probability.tolist(),
            "prediction": (probability >= thresholds).astype(int).tolist(),
            "baseline_bce": bce(original),
            "exact_correct": bool(np.all((probability >= thresholds) == y)),
            "normalized_attention_entropy": float(
                -np.sum(weights * np.log(np.maximum(weights, 1e-30))) / np.log(len(weights))
            ),
            "interventions": interventions,
            "bce_increases": changes,
            "top_minus_random": changes["top_attention"] - float(np.mean([changes[f"random_{i}"] for i in range(3)])),
            "top_minus_radial_matched": changes["top_attention"]
            - float(np.mean([changes[f"radial_matched_{i}"] for i in range(3)])),
            "permuted_query_bce_increase": bce(permuted) - bce(original),
            "mean_query_bce_increase": bce(mean_query) - bce(original),
        }
        meta = geometry_table.slice(case["cell_index"], 1).to_pylist()[0]
        mean = np.asarray(meta["coordinate_mean"])
        scale = np.asarray(meta["coordinate_std"]) + 1e-8
        raw_xy = item["coords"].numpy() * scale + mean
        cell_geometry = shapely.from_wkt(meta["cell_shape"]) if meta["cell_shape"] else None
        row["contours_displayed"] = False
        if cell_geometry is not None and not cell_geometry.is_empty:
            aligned = float(shapely.covers(cell_geometry, shapely.points(raw_xy)).mean()) >= 0.95
            if aligned:
                row["contours_displayed"] = True
                for name, wkt in (("cell", meta["cell_shape"]), ("nucleus", meta["nucleus_shape"])):
                    if not wkt:
                        continue
                    geometry = shapely.from_wkt(wkt)
                    if geometry.is_empty:
                        continue
                    pieces = list(geometry.geoms) if hasattr(geometry, "geoms") else [geometry]
                    for j, piece in enumerate(pieces):
                        if hasattr(piece, "exterior"):
                            arrays[f"case{ci}_{name}_contour{j}"] = (np.asarray(piece.exterior.coords) - mean) / scale
        rows.append(row)
        arrays[f"case{ci}_coords"] = item["coords"].numpy()
        arrays[f"case{ci}_genes"] = item["genes"].numpy()
        arrays[f"case{ci}_positions"] = positions
        arrays[f"case{ci}_weights"] = weights
        atomic_json(output / "cases.json", rows)
        print(json.dumps({k: v for k, v in row.items() if k not in ("interventions", "bce_increases")}), flush=True)
    np.savez_compressed(output / "attention_maps.npz", **arrays)
    # All selected examples are plotted; order is independent of performance.
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages

    with PdfPages(output / "attention_examples.pdf") as pdf:
        for start in range(0, len(rows), 6):
            fig, axes = plt.subplots(2, 3, figsize=(12, 8), constrained_layout=True)
            for ax, ci in zip(axes.flat, range(start, min(start + 6, len(rows)))):
                row = rows[ci]
                xy = arrays[f"case{ci}_coords"]
                pos = arrays[f"case{ci}_positions"]
                w = arrays[f"case{ci}_weights"]
                ax.scatter(xy[:, 0], xy[:, 1], s=0.2, c="lightgray", rasterized=True)
                ax.scatter(xy[pos, 0], xy[pos, 1], s=8, c=w, cmap="magma", rasterized=True)
                for contour_key, contour in arrays.items():
                    if contour_key.startswith(f"case{ci}_") and "_contour" in contour_key:
                        ax.plot(
                            contour[:, 0],
                            contour[:, 1],
                            color="teal" if "_nucleus_" in contour_key else "gray",
                            linewidth=0.7,
                            alpha=0.8,
                        )
                ax.set_aspect("equal")
                ax.set_title(
                    f"{row['cell_id']} / {row['gene']}\nexact match={row['exact_correct']}; BCE={row['baseline_bce']:.3f}",
                    fontsize=9,
                )
                names = data.meta["classes"]
                truth_names = ", ".join(names[j] for j, value in enumerate(row["labels"]) if value) or "none"
                prediction_names = ", ".join(names[j] for j, value in enumerate(row["prediction"]) if value) or "none"
                ax.text(
                    0.02,
                    0.02,
                    f"Reference: {truth_names}\nPrediction: {prediction_names}",
                    transform=ax.transAxes,
                    fontsize=6,
                    va="bottom",
                    bbox={"facecolor": "white", "alpha": 0.8, "edgecolor": "none"},
                )
                ax.set(xlabel="Standardized RNA x", ylabel="Standardized RNA y")
            pdf.savefig(fig)
            plt.close(fig)
    summary = {
        "dataset": args.dataset,
        "seed": args.seed,
        "complete": True,
        "cases": len(rows),
        "cells": len({r["cell_id"] for r in rows}),
        "fovs": len({r["fov"] for r in rows}),
        "query_diagnostics": query_summary,
    }
    for field in (
        "normalized_attention_entropy",
        "top_minus_random",
        "top_minus_radial_matched",
        "permuted_query_bce_increase",
        "mean_query_bce_increase",
    ):
        summary[field] = float(np.mean([r[field] for r in rows]))
    # Cell-cluster resampling within FOV, descriptive finite-test-set sensitivity only.
    for field in ("top_minus_random", "top_minus_radial_matched"):
        by_cell = defaultdict(list)
        for row in rows:
            by_cell[(row["fov"], row["cell_id"])].append(row[field])
        by_fov = defaultdict(list)
        for (fov, _), values in by_cell.items():
            by_fov[fov].append(float(np.mean(values)))
        bootstrap = []
        for _ in range(2000):
            values = []
            for fov, cell_values in by_fov.items():
                values.extend(rng.choice(cell_values, size=len(cell_values), replace=True).tolist())
            bootstrap.append(float(np.mean(values)))
        summary[field + "_cell_bootstrap_ci95"] = np.quantile(bootstrap, [0.025, 0.975]).tolist()
    summary["interval_scope"] = (
        "cells resampled within the fixed test FOVs; few FOVs and predeclared small subset limit generalization"
    )
    atomic_json(output / "result.json", summary)


if __name__ == "__main__":
    main()
