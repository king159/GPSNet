"""Fresh strict held-out-gene training, isolated from the original results."""
import argparse
import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from omegaconf import OmegaConf

from src.rebuttal.data import CLASSES
from src.rebuttal.heldout import ROOT, FrozenGeneRows, HeldoutDataset, subset_predictions
from src.rebuttal.metrics import fit_thresholds, score
from src.rebuttal.runner import (
    atomic_json,
    build_model,
    forward,
    make_loader,
    microbatches,
    predict,
    save_predictions,
    seed_all,
    to_device,
)


def run(args):
    if not torch.cuda.is_available():
        raise RuntimeError("Training requires a CUDA GPU.")
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    seed_all(args.seed)
    root = Path(args.root)
    partition = json.loads((root / "partition.json").read_text())
    heldout_ids, seen_ids = partition["heldout_ids"], partition["seen_ids"]
    output = Path(args.output or root / "runs" / args.variant / f"seed{args.seed}")
    output.mkdir(parents=True, exist_ok=True)
    if (output / "result.json").exists():
        print("Already complete", output, flush=True)
        return
    model, cfg = build_model(
        args.dataset, args.variant, args.seed, grid_size=args.grid_size,
        attention_backend=getattr(args, "attention_backend", None),
    )
    effective_batch = 32
    micro = 32 if args.variant == "pointfish" else 8
    eval_batch = 16
    epochs = 5
    cfg.optimizer.lr = 1e-4
    cfg.training.epoch = epochs
    cfg.experiment.output_dir = str(output)
    protocol = {
        "dataset": args.dataset,
        "variant": args.variant,
        "seed": args.seed,
        "epochs": epochs,
        "effective_batch": effective_batch,
        "microbatch": micro,
        "eval_batch": eval_batch,
        "checkpoint_selection": "minimum validation BCE after each epoch",
        "threshold_selection": "per-class maximum validation F1; largest threshold on ties",
        "decision_rule": "probability >= validation threshold",
        "test_selection": False,
        "save_recovery_checkpoint": not args.no_recovery_checkpoint,
        "experiment": "strict_gene_holdout",
        "root": str(root),
        "heldout_gene_ids": heldout_ids,
        "seen_gene_ids": seen_ids,
        "partition_sha256": hashlib.sha256((root / "partition.json").read_bytes()).hexdigest(),
        "input_cache_sha256": {s: hashlib.sha256((root / "data" / s / "complete.json").read_bytes()).hexdigest() for s in ("train", "val")},
        "heldout_initialization": "Seeded initial RNA embedding/query rows, frozen including AdamW decay; no full-panel checkpoint",
        "selection_scope": "Seen-gene validation only; fixed inherited settings",
        "precision": "bf16 autocast; float32 parameters and loss",
        "classes": CLASSES[args.dataset],
        "config": OmegaConf.to_container(cfg, resolve=True),
        "gpu": torch.cuda.get_device_name(),
        "torch": torch.__version__,
        "node": os.uname().nodename,
        "slurm_job": os.getenv("SLURM_JOB_ID"),
        "parameters": sum(x.numel() for x in model.parameters()),
    }
    source_files = [
        "src/rebuttal/heldout.py",
        "src/rebuttal/heldout_runner.py",
        "scripts/prepare_rebuttal_heldout.py",
        "src/rebuttal/runner.py",
        "src/rebuttal/data.py",
        "src/rebuttal/metrics.py",
        "src/rebuttal/controls.py",
        "src/models/gpsnet.py",
        "src/models/model_factory.py",
        "configs/train/Lung/gpsnet_hf.yaml",
        "configs/train/Lung/pointfish_hf.yaml",
        "src/models/pointfish.py",
    ]
    protocol["source_sha256"] = {f: hashlib.sha256(Path(f).read_bytes()).hexdigest() for f in source_files}
    atomic_json(output / "protocol.json", protocol)
    model.cuda()
    frozen = FrozenGeneRows(model, heldout_ids)
    torch.save(frozen.snapshot(), output / "initial_heldout_rows.pt")
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(cfg.optimizer.lr),
        betas=tuple(cfg.optimizer.betas),
        weight_decay=float(cfg.optimizer.weight_decay),
    )
    warmup = int(cfg.lr_scheduler.warmup_steps)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda s: min((s + 1) / warmup, 1.0) if warmup else 1.0)
    train = HeldoutDataset("train", args.variant, root=root)
    val = HeldoutDataset("val", args.variant, root=root, shuffle_seed=271828)
    start_epoch, step, best = 0, 0, float("inf")
    if (output / "last.pt").exists():
        state = torch.load(output / "last.pt", map_location="cpu", weights_only=False)
        model.load_state_dict(state["model"])
        frozen.verify()
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        start_epoch, step, best = state["epoch"] + 1, state["step"], state["best"]
        torch.set_rng_state(state["rng"])
        torch.cuda.set_rng_state_all(state["cuda_rng"])
        del state
    started = time.time()
    for epoch in range(start_epoch, epochs):
        model.train()
        atomic_json(output / "status.json", {"phase": "training", "epoch": epoch + 1, "epochs": epochs})
        train.shuffle_seed = 161803 + epoch * 1000003 if args.variant == "shuffle" else None
        loader = make_loader(
            train,
            effective_batch,
            args.seed + epoch * 10007,
            True,
            workers=args.workers,
        )
        epoch_loss, epoch_elements = 0.0, 0
        t0 = time.time()
        for bi, batch in enumerate(loader):
            optimizer.zero_grad(set_to_none=True)
            denominator = (batch["counts"] > 0).sum().item() * len(CLASSES[args.dataset])
            for part in microbatches(batch, micro):
                part = to_device(part)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    logits, present = forward(model, part, args.variant)
                    if not torch.equal(present, part["counts"] > 0):
                        raise RuntimeError("Training presence mask differs from retained RNA counts.")
                    loss = F.binary_cross_entropy_with_logits(
                        logits.float()[present], part["labels"][present], reduction="sum"
                    )
                    scaled_loss = loss / denominator
                if not torch.isfinite(scaled_loss):
                    raise RuntimeError("Non-finite training loss.")
                scaled_loss.backward()
                epoch_loss += loss.item()
                epoch_elements += present.sum().item() * len(CLASSES[args.dataset])
            frozen.check_gradients()
            grad = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            frozen.restore()
            scheduler.step()
            step += 1
            if bi == 0 or step % 100 == 0:
                progress = {
                    "epoch": epoch + 1,
                    "epochs": epochs,
                    "batch": bi + 1,
                    "batches": len(loader),
                    "step": step,
                    "train_bce": epoch_loss / epoch_elements,
                    "seconds": time.time() - started,
                    "lr": scheduler.get_last_lr()[0],
                    "grad_norm": float(grad),
                    "peak_allocated": torch.cuda.max_memory_allocated(),
                }
                atomic_json(output / "progress.json", progress)
                print(json.dumps(progress), flush=True)
            if args.smoke_steps and bi + 1 >= args.smoke_steps:
                frozen.verify()
                atomic_json(output / "smoke.json", dict(passed=True, formal_training=False, frozen_rows_verified=True, **progress))
                return
        atomic_json(output / "status.json", {"phase": "validation", "epoch": epoch + 1, "epochs": epochs})
        validation = predict(model, val, args.variant, eval_batch, args.workers)
        current = validation["bce"]
        frozen.verify()
        if current < best:
            best = current
            torch.save(model.state_dict(), output / "best.pt.tmp")
            (output / "best.pt.tmp").replace(output / "best.pt")
            atomic_json(output / "best.json", {"epoch": epoch + 1, "validation_bce": best, "step": step})
        row = {
            "epoch": epoch + 1,
            "train_bce": epoch_loss / epoch_elements,
            "validation_bce": current,
            "best_validation_bce": best,
            "epoch_seconds": time.time() - t0,
            "step": step,
        }
        with (output / "history.jsonl").open("a") as f:
            f.write(json.dumps(row) + "\n")
        print(json.dumps(row), flush=True)
        if not args.no_recovery_checkpoint:
            torch.save(
                {
                    "model": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(),
                    "epoch": epoch,
                    "step": step,
                    "best": best,
                    "rng": torch.get_rng_state(),
                    "cuda_rng": torch.cuda.get_rng_state_all(),
                },
                output / "last.pt.tmp",
            )
            (output / "last.pt.tmp").replace(output / "last.pt")
    model.load_state_dict(torch.load(output / "best.pt", map_location="cuda", weights_only=True))
    frozen.verify()
    validation = predict(model, val, args.variant, eval_batch, args.workers)
    thresholds = fit_thresholds(validation["y"], validation["probability"])
    calibration = {
        "source_split": "val",
        "source_genes": "seen_genes_only",
        "heldout_gene_ids": heldout_ids,
        "thresholds": thresholds.tolist(),
        "decision_rule": ">=",
        "validation_bce": validation["bce"],
        "validation": score(validation["y"], validation["probability"], thresholds),
    }
    atomic_json(output / "thresholds.json", calibration)  # Written BEFORE opening test data.
    save_predictions(output / "validation_predictions.npz", validation)
    atomic_json(output / "status.json", {"phase": "test", "thresholds_frozen": True})
    test = HeldoutDataset("test", args.variant, root=root, shuffle_seed=271828)
    predictions = predict(model, test, args.variant, eval_batch, args.workers)
    seen_predictions = subset_predictions(predictions, seen_ids)
    predictions = subset_predictions(predictions, heldout_ids)
    save_predictions(output / "test_predictions.npz", predictions)
    save_predictions(output / "seen_test_predictions.npz", seen_predictions)
    result = {
        "dataset": args.dataset,
        "variant": args.variant,
        "seed": args.seed,
        "complete": True,
        "thresholds": thresholds.tolist(),
        "test": score(predictions["y"], predictions["probability"], thresholds),
        "test_seen": score(seen_predictions["y"], seen_predictions["probability"], thresholds),
        "heldout_rows_verified": frozen.verify(),
        "heldout_gene_ids": heldout_ids,
        "evaluated_heldout_genes": np.unique(predictions["gene_index"]).tolist(),
        "evaluated_heldout_cells": len(np.unique(predictions["cell_index"])),
        "fixed_gene_partitions": 1,
        "validation": calibration["validation"],
        "test_bce": predictions["bce"],
        "best": json.loads((output / "best.json").read_text()),
        "parameters": protocol["parameters"],
        "seconds_this_invocation": time.time() - started,
        "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
        "independent_test_fovs": len(set(test.meta["fovs"])),
    }
    atomic_json(output / "result.json", result)
    atomic_json(output / "status.json", {"phase": "complete", "epochs": epochs})
    print(json.dumps(result), flush=True)



def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", choices=["gpsnet", "shuffle", "pointfish"], required=True)
    parser.add_argument("--seed", type=int, choices=[42, 137, 2026], required=True)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--output")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--attention-backend", choices=["dense", "optimized"], default="optimized")
    parser.add_argument("--smoke-steps", type=int, default=0)
    parser.add_argument("--no-recovery-checkpoint", action="store_true", help="Keep validation-selected best.pt but omit redundant optimizer recovery snapshots.")
    parser.set_defaults(dataset="Lung", grid_size=None)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
