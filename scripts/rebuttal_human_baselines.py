"""FOV-excluded baseline selection and matched public-human-label evaluation."""

import argparse
import hashlib
import json
import sys
from pathlib import Path


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch

from scripts.rebuttal_manual_validation import HeldoutFovDataset
from src.rebuttal import runner
from src.rebuttal.data import CLASSES, VOCAB, collate
from src.rebuttal.metrics import fit_thresholds, score


ROOT = Path("outputs/rebuttal/manual_baselines")
HUMAN = Path("outputs/rebuttal/manual_validation")
DATASETS = ("NIH3T3", "U2OS")
METHODS = ("set_transformer", "ptv3", "pointfish")
SEEDS = (42, 137, 2026)
NAMES = {"set_transformer": "Set Transformer", "ptv3": "PTv3", "pointfish": "PointFISH adaptation"}
GRIDS = {"set_transformer": (1e-5, 3e-5, 1e-4), "ptv3": (0.01, 0.1, 3.0), "pointfish": (1e-5, 1e-4, 1e-3)}


def load(path):
    return json.loads(Path(path).read_text())


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def tasks():
    return [
        {"dataset": d, "method": m, "candidate": i, "seed": s, "value": v}
        for d in DATASETS
        for m in METHODS
        for i, v in enumerate(GRIDS[m])
        for s in SEEDS
    ]


def folder(task):
    return ROOT / task["dataset"] / task["method"] / f"candidate{task['candidate']}" / f"seed{task['seed']}"


def ensure_same(path, value):
    if path.exists():
        if load(path) != value:
            raise RuntimeError(f"Refusing to change a recorded protocol/selection: {path}")
    else:
        runner.atomic_json(path, value)


def prepare():
    ROOT.mkdir(parents=True, exist_ok=True)
    (ROOT / "logs").mkdir(exist_ok=True)
    splits = {}
    for ds in DATASETS:
        train, val = HeldoutFovDataset(ds, "train"), HeldoutFovDataset(ds, "val")

        def fovs(x):
            return sorted({str(x.meta["fovs"][i]) for i in x.keep})

        assert "0" not in fovs(train) + fovs(val)
        assert not set(fovs(train)) & set(fovs(val))
        splits[ds] = {
            "train_fovs": fovs(train),
            "validation_fovs": fovs(val),
            "train_cells": len(train),
            "validation_cells": len(val),
        }
    ensure_same(
        ROOT / "protocol.json",
        {
            "datasets": list(DATASETS),
            "methods": list(METHODS),
            "seeds": list(SEEDS),
            "tasks": tasks(),
            "human_fov": "0",
            "splits": splits,
            "epochs": {"NIH3T3": 10, "U2OS": 5},
            "selection": "One setting per method/dataset minimizes mean best validation BCE over three seeds, excluding FOV 0",
            "thresholds": "Per-seed class thresholds fit on the same FOV-excluded computational-reference validation only",
            "training": "Fresh initialization for every candidate; existing architecture and optimizer family; no human-label tuning",
            "scope": "Same-source-cohort human annotation comparison; all three neural baselines on both datasets",
            "expected_training_fits": 54,
            "expected_selected_human_evaluations": 18,
        },
    )
    print(
        json.dumps({"prepared": True, "training_fits": 54, "selected_evaluations": 18, "splits": splits}), flush=True
    )


def train(index, smoke=False):
    task = tasks()[index]
    assert load(ROOT / "protocol.json")["tasks"][index] == task
    out = (
        folder(task)
        if not smoke
        else ROOT / "smoke" / task["dataset"] / task["method"] / f"candidate{task['candidate']}"
    )
    out.mkdir(parents=True, exist_ok=True)
    if (out / "validation_result.json").exists() and not smoke:
        print("Training already complete", out, flush=True)
        return
    if not smoke and (out / "history.jsonl").exists() and not (out / "last.pt").exists():
        raise RuntimeError(f"Partial attempt requires a separate output directory: {out}")
    ensure_same(
        out / "human_protocol.json",
        {
            **task,
            "test_fov": "0",
            "human_labels_used_for_fitting": False,
            "split": load(ROOT / "protocol.json")["splits"][task["dataset"]],
            "study_protocol_sha256": digest(ROOT / "protocol.json"),
            "source_sha256": {
                p: digest(p) for p in ("scripts/rebuttal_human_baselines.py", "scripts/rebuttal_manual_validation.py")
            },
        },
    )
    original = runner.RebuttalDataset
    runner.RebuttalDataset = HeldoutFovDataset
    try:
        runner.run(
            argparse.Namespace(
                dataset=task["dataset"],
                variant=task["method"],
                seed=task["seed"],
                output=str(out),
                grid_size=task["value"] if task["method"] == "ptv3" else None,
                lr=None if task["method"] == "ptv3" else task["value"],
                epochs=None,
                microbatch=None,
                validation_only=True,
                workers=2,
                smoke_steps=1 if smoke else 0,
                no_recovery_checkpoint=True,
            )
        )
    finally:
        runner.RebuttalDataset = original


def audit_validation(task):
    out = folder(task)
    result, protocol, best = load(out / "validation_result.json"), load(out / "protocol.json"), load(out / "best.json")
    assert result["complete"] and result["validation_only"] and protocol["test_selection"] is False
    assert result["seed"] == task["seed"] and result["variant"] == task["method"]
    history = [json.loads(x) for x in (out / "history.jsonl").read_text().splitlines()]
    assert len(history) == protocol["epochs"] == {"NIH3T3": 10, "U2OS": 5}[task["dataset"]]
    assert best["validation_bce"] == min(r["validation_bce"] for r in history)
    assert np.isfinite([result["validation_bce"], best["validation_bce"]]).all()
    assert result["validation_bce"] == load(out / "thresholds.json")["validation_bce"]
    meta = load(Path("outputs/rebuttal/cache") / f"{task['dataset']}_val/metadata.json")
    with np.load(out / "validation_predictions.npz") as a:
        assert all(str(meta["fovs"][i]) != "0" for i in np.unique(a["cell_index"]))
        threshold = fit_thresholds(a["y"], a["probability"])
        np.testing.assert_array_equal(threshold, load(out / "thresholds.json")["thresholds"])
    return best["validation_bce"]


def select():
    selected = []
    for ds in DATASETS:
        for method in METHODS:
            candidates = []
            for i, value in enumerate(GRIDS[method]):
                rows = [t for t in tasks() if t["dataset"] == ds and t["method"] == method and t["candidate"] == i]
                bce = [audit_validation(t) for t in rows]
                candidates.append(
                    {"candidate": i, "value": value, "validation_bce": bce, "mean_validation_bce": float(np.mean(bce))}
                )
            best = min(candidates, key=lambda r: (r["mean_validation_bce"], r["candidate"]))
            selected.append({"dataset": ds, "method": method, **best, "candidates": candidates})
    ensure_same(ROOT / "selection.json", {"selection_uses_human_labels": False, "selected": selected})
    print(json.dumps(selected), flush=True)


def evaluate(index):
    selection = load(ROOT / "selection.json")["selected"][index]
    ds, method = selection["dataset"], selection["method"]
    source = HUMAN / ds / "data"
    rows = load(source / "annotations.json")
    cells = sorted({r["cell"] for r in rows})
    y = np.asarray([r["human"] for r in rows], dtype=np.int8)
    gene = np.asarray([r["gene_index"] for r in rows])
    cell_index = np.asarray([cells.index(r["cell"]) for r in rows])
    for seed in SEEDS:
        task = {
            "dataset": ds,
            "method": method,
            "seed": seed,
            "candidate": selection["candidate"],
            "value": selection["value"],
        }
        out = folder(task)
        if (out / "human_result.json").exists():
            continue
        audit_validation(task)
        with np.load(HUMAN / ds / f"seed{seed}" / "human_predictions.npz") as ref:
            for key, value in (
                ("y", y),
                ("gene_index", gene),
                ("cell_index", cell_index),
                ("cell_ids", np.asarray(cells)),
            ):
                np.testing.assert_array_equal(ref[key], value)
        threshold = np.asarray(load(out / "thresholds.json")["thresholds"])
        runner.seed_all(seed)
        model, _ = runner.build_model(ds, method, seed, grid_size=task["value"] if method == "ptv3" else None)
        model.load_state_dict(torch.load(out / "best.pt", map_location="cpu", weights_only=True), strict=True)
        model.cuda().eval()
        prob = np.empty(y.shape, dtype=np.float32)
        with torch.inference_mode():
            for cell in cells:
                with np.load(source / f"{cell}.npz") as a:
                    item = {
                        "index": 0,
                        "counts": torch.tensor(a["counts"], dtype=torch.float32),
                        "labels": torch.zeros((VOCAB[ds], len(CLASSES[ds]))),
                        "coords": torch.tensor(a["coords"], dtype=torch.float32),
                        "genes": torch.tensor(a["genes"], dtype=torch.long),
                        "knn": None,
                    }
                batch = runner.to_device(collate([item], VOCAB[ds]))
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    logits, present = runner.forward(model, batch, method)
                assert torch.equal(present[0].cpu(), item["counts"] > 0)
                prediction = logits[0].float().sigmoid().cpu().numpy()
                ix = np.flatnonzero(cell_index == cells.index(cell))
                prob[ix] = prediction[gene[ix]]
        assert np.isfinite(prob).all()
        np.savez_compressed(
            out / "human_predictions.npz",
            y=y,
            probability=prob,
            gene_index=gene,
            cell_index=cell_index,
            cell_ids=np.asarray(cells),
        )
        result = {
            **task,
            "complete": True,
            "human": score(y, prob, threshold),
            "thresholds": threshold.tolist(),
            "pairs": len(rows),
            "cells": len(cells),
            "human_labels_used_for_fitting": False,
            "exact_gpsnet_pairs": True,
            "test_fov": "0",
            "best": load(out / "best.json"),
            "checkpoint_sha256": digest(out / "best.pt"),
            "selection_sha256": digest(ROOT / "selection.json"),
            "annotation_sha256": digest(source / "annotations.json"),
            "input_sha256": {c: digest(source / f"{c}.npz") for c in cells},
        }
        runner.atomic_json(out / "human_result.json", result)
        print(json.dumps(result), flush=True)
        del model
        torch.cuda.empty_cache()


def summarize():
    selections = load(ROOT / "selection.json")["selected"]
    summary = {"complete": True, "training_fits": len(tasks()), "selected_evaluations": 18, "datasets": {}}
    for ds in DATASETS:
        gps = [load(HUMAN / ds / f"seed{s}/result.json") for s in SEEDS]
        values = {
            "GPSNet": [r["gpsnet"]["macro_f1"] for r in gps],
            "Gene prior": [gps[0]["gene_prior"]["macro_f1"]],
            "Stored references": [gps[0]["bento_on_common"]["macro_f1"]],
        }
        for selected in (s for s in selections if s["dataset"] == ds):
            scores = []
            for seed in SEEDS:
                task = {**selected, "seed": seed}
                out = folder(task)
                result = load(out / "human_result.json")
                assert result["complete"] and not result["human_labels_used_for_fitting"]
                assert result["checkpoint_sha256"] == digest(out / "best.pt")
                assert result["selection_sha256"] == digest(ROOT / "selection.json")
                with (
                    np.load(out / "human_predictions.npz") as pred,
                    np.load(HUMAN / ds / f"seed{seed}/human_predictions.npz") as ref,
                ):
                    for key in ("y", "gene_index", "cell_index", "cell_ids"):
                        np.testing.assert_array_equal(pred[key], ref[key])
                    actual = score(pred["y"], pred["probability"], np.asarray(result["thresholds"]))
                    assert actual == result["human"]
                scores.append(actual["macro_f1"])
            values[NAMES[selected["method"]]] = scores
        summary["datasets"][ds] = {
            "pairs": gps[0]["pairs"],
            "cells": gps[0]["cells"],
            "methods": {
                name: {
                    "f1_per_seed": vals,
                    "mean": float(np.mean(vals)),
                    "sample_sd": float(np.std(vals, ddof=1)) if len(vals) > 1 else None,
                }
                for name, vals in values.items()
            },
        }
    runner.atomic_json(ROOT / "summary.json", summary)
    lines = [
        "# Matched human-annotation baseline comparison",
        "",
        "All neural methods exclude human-annotated FOV 0 from training, checkpoint selection and calibration. The three added baselines also select hyperparameters using only the remaining validation FOVs. All methods score exactly the same 137 NIH/3T3 and 214 U-2 OS cell–gene pairs; human inputs are identical.",
        "",
        "| Macro-F1 (%) | NIH/3T3 | U-2 OS |",
        "| --- | ---: | ---: |",
    ]
    for name in ("GPSNet", "Set Transformer", "PTv3", "PointFISH adaptation", "Gene prior", "Stored references"):
        cells = []
        for ds in DATASETS:
            methods = summary["datasets"][ds]["methods"]
            r = methods[name]
            value = f"{100 * r['mean']:.2f}" + (f" ± {100 * r['sample_sd']:.2f}" if r["sample_sd"] is not None else "")
            cells.append(f"**{value}**" if r["mean"] == max(m["mean"] for m in methods.values()) else value)
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    lines += [
        "",
        "Neural values are three-seed means ± sample SD (42, 137, 2026). Other comparators are deterministic. Stored references are scored released labels, not a Bento rerun. Human annotations are limited and come from the existing cohorts.",
        "",
        "## Baseline selection",
        "",
        "Three settings × three seeds per method/dataset gives 54 candidate fits and 18 selected human evaluations. Epoch budgets are 10 for NIH/3T3 and 5 for U-2 OS. One setting minimizes three-seed mean validation BCE. Class thresholds are fitted per seed on the same FOV-excluded validation split and frozen before human evaluation.",
        "",
        "| Dataset | Method | Setting | Mean validation BCE |",
        "| --- | --- | --- | ---: |",
    ]
    for s in selections:
        param = "voxel size" if s["method"] == "ptv3" else "learning rate"
        lines.append(
            f"| {s['dataset']} | {NAMES[s['method']]} | {param} = {s['value']} | {s['mean_validation_bce']:.6f} |"
        )
    lines += [
        "",
        "Searches: Set Transformer learning rates {1e-5, 3e-5, 1e-4}; PTv3 voxel sizes {0.01, 0.1, 3.0}; PointFISH learning rates {1e-5, 1e-4, 1e-3}. GPSNet reuses its six existing FOV-excluded fits. Historical architecture and other settings are inherited; this is a supplementary evaluation, not independent-cohort validation.",
        "",
        "Artifacts: [protocol](../outputs/rebuttal/manual_baselines/protocol.json), [selection](../outputs/rebuttal/manual_baselines/selection.json), [summary](../outputs/rebuttal/manual_baselines/summary.json), [script](../scripts/rebuttal_human_baselines.py).",
        "",
    ]
    Path("docs/kdd27_human_baseline_results.md").write_text("\n".join(lines))
    print(json.dumps(summary), flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=("prepare", "train", "smoke", "select", "evaluate", "summarize"))
    p.add_argument("--index", type=int, default=0)
    args = p.parse_args()
    torch.set_num_threads(4)
    if args.stage in ("train", "smoke", "evaluate") and not torch.cuda.is_available():
        raise RuntimeError("GPU required.")
    if args.stage == "prepare":
        prepare()
    elif args.stage == "train":
        train(args.index)
    elif args.stage == "smoke":
        train(args.index, smoke=True)
    elif args.stage == "select":
        select()
    elif args.stage == "evaluate":
        evaluate(args.index)
    else:
        summarize()


if __name__ == "__main__":
    main()
