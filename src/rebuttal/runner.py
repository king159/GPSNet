"""Fresh rebuttal training with independent validation and frozen test thresholds."""

import argparse
import hashlib
import json
import os
import random
import time
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import torch.utils.checkpoint
from omegaconf import OmegaConf
from torch.utils.data import DataLoader

from src.models.model_factory import get_model_by_name
from src.rebuttal.controls import GeneAbundance
from src.rebuttal.data import CLASSES, VOCAB, RebuttalDataset
from src.rebuttal.metrics import fit_thresholds, score


def atomic_json(path, value):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False))
    tmp.replace(path)


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def configuration(dataset, variant, seed):
    filename = "pointfish_hf.yaml" if variant == "pointfish" else "gpsnet_hf.yaml"
    cfg = OmegaConf.load(f"configs/train/{dataset}/{filename}")
    cfg.training.seed = seed
    cfg.training.enable_wandb = False
    cfg.model.gradient_checkpointing = True
    if variant not in ("pointfish", "abundance", "gene_only"):
        cfg.model.decoder_depth = 6  # Archived submitted GPSNet training logs, all datasets.
        cfg.model.knn_backend = "sparse"
        cfg.model.cross_attention_backend = "auto"
        cfg.model.grouped_cross_attention_min_pairs = 8_000_000
    if variant == "boundary":
        cfg.model.coordinate_dim = 5
    if variant in ("baseline", "set_transformer", "ptv3"):
        baseline = ("set_transformer" if dataset == "NIH3T3" else "point_transformer") if variant == "baseline" else ("point_transformer" if variant == "ptv3" else variant)
        original = OmegaConf.load(f"configs/train/{dataset}/ablation/{baseline}.yaml")
        cfg.model = original.model
        cfg.optimizer = original.optimizer
        cfg.model.gradient_checkpointing = True
    return cfg


def build_model(dataset, variant, seed, grid_size=None, *, attention_backend=None):
    cfg = configuration(dataset, variant, seed)
    if grid_size is not None:
        cfg.model.grid_size = grid_size
    if cfg.model.name == "gpsnet" and attention_backend == "dense":
        cfg.model.knn_backend = "dense"
        cfg.model.cross_attention_backend = "dense"
    model = GeneAbundance(VOCAB[dataset], len(CLASSES[dataset])) if variant == "abundance" else get_model_by_name(cfg)
    if hasattr(model, "enable_gradient_checkpointing"):
        model.enable_gradient_checkpointing()
    return model, cfg


def forward(model, batch, variant):
    if variant == "abundance":
        return model(batch["counts"])
    return model(
        rna_coords=batch["coords"],
        rna_genes=batch["genes"],
        attention_mask=batch["mask"],
        knn_indices=batch["knn"],
        return_shown_gene_mask=True,
    )


def to_device(batch, device="cuda"):
    return {k: v.to(device, non_blocking=True) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}


def microbatches(batch, size):
    starts = list(range(0, len(batch["index"]), size))
    if size > 1 and len(starts) > 1 and len(batch["index"]) - starts[-1] == 1:
        starts.pop()  # Avoid singleton BatchNorm microbatches in the PTv3 baseline.
    for j, i in enumerate(starts):
        end = starts[j + 1] if j + 1 < len(starts) else len(batch["index"])
        part = {k: v[i:end] if isinstance(v, torch.Tensor) else v for k, v in batch.items()}
        if "mask" in part:
            length = int(part["mask"].sum(-1).max())
            for k in ("mask", "coords", "genes", "knn"):
                if part[k] is not None:
                    part[k] = part[k][:, :length]
        yield part


def backward_batch(model, batch, variant, micro, n_classes, *, full_precision=False):
    denominator = (batch["counts"] > 0).sum().item() * n_classes
    loss_sum = 0.0
    elements = 0
    # The math attention backend avoids fused low-precision backward kernels on retry.
    attention = (
        torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH)
        if full_precision else nullcontext()
    )
    with attention:
        for part in microbatches(batch, micro):
            part = to_device(part)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=not full_precision):
                logits, present = forward(model, part, variant)
                loss = F.binary_cross_entropy_with_logits(
                    logits.float()[present], part["labels"][present], reduction="sum"
                )
                scaled_loss = loss / denominator
            if not torch.isfinite(scaled_loss):
                raise FloatingPointError("Non-finite training loss.")
            scaled_loss.backward()
            loss_sum += loss.item()
            elements += present.sum().item() * n_classes
    return loss_sum, elements


def make_loader(data, batch_size, seed=0, shuffle=False, workers=2):
    return DataLoader(
        data,
        batch_size=batch_size,
        shuffle=shuffle,
        drop_last=False,
        num_workers=workers,
        pin_memory=True,
        persistent_workers=False,
        generator=torch.Generator().manual_seed(seed),
        collate_fn=data.collate_fn,
    )


@torch.inference_mode()
def predict(model, data, variant, batch_size, workers=2):
    model.eval()
    ys, ps, cells, genes = [], [], [], []
    loss_sum, count = 0.0, 0
    for batch in make_loader(data, batch_size, workers=workers):
        batch = to_device(batch)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits, present = forward(model, batch, variant)
        expected = batch["counts"] > 0
        if not torch.equal(present, expected):
            raise RuntimeError("Present-gene mask does not match audited count cache.")
        y, logit = batch["labels"][present], logits.float()[present]
        loss_sum += F.binary_cross_entropy_with_logits(logit, y, reduction="sum").item()
        count += y.numel()
        rows, cols = present.nonzero(as_tuple=True)
        ys.append(y.to(torch.int8).cpu().numpy())
        ps.append(logit.sigmoid().cpu().numpy())
        cells.append(batch["index"][rows].cpu().numpy())
        genes.append(cols.cpu().numpy())
    return {
        "y": np.concatenate(ys),
        "probability": np.concatenate(ps),
        "cell_index": np.concatenate(cells),
        "gene_index": np.concatenate(genes),
        "bce": loss_sum / count,
    }


def save_predictions(path, predictions):
    np.savez_compressed(path, **predictions)


def run(args):
    if not torch.cuda.is_available():
        raise RuntimeError("Training requires a CUDA GPU.")
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    seed_all(args.seed)
    output = Path(args.output or f"outputs/rebuttal/runs/{args.dataset}/{args.variant}/seed{args.seed}")
    output.mkdir(parents=True, exist_ok=True)
    if (output / "result.json").exists():
        print("Already complete", output, flush=True)
        return
    model, cfg = build_model(
        args.dataset, args.variant, args.seed, grid_size=args.grid_size,
        attention_backend=getattr(args, "attention_backend", None),
    )
    effective_batch = 32 if args.dataset == "Lung" else 4
    micro = 8 if args.dataset == "Lung" else 1
    if args.variant in ("pointfish", "abundance"):
        micro = effective_batch
    if args.variant == "ptv3" or (args.variant == "baseline" and args.dataset == "U2OS"):
        micro = effective_batch  # Keep coarse-grid BatchNorm batches non-singleton.
    eval_batch = 16 if args.dataset == "Lung" else 1
    if args.variant == "abundance":
        eval_batch = 64
    epochs = int(cfg.training.epoch)
    if args.variant == "abundance":
        epochs = {"NIH3T3": 100, "U2OS": 30, "Lung": 10}[args.dataset]
        cfg.optimizer.lr = 1e-3
        cfg.optimizer.weight_decay = 0.01
        cfg.lr_scheduler.warmup_steps = 0
    if args.epochs:
        epochs = args.epochs
    if args.microbatch:
        micro = args.microbatch
    if args.lr:
        cfg.optimizer.lr = args.lr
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
        "save_recovery_checkpoint": not getattr(args, "no_recovery_checkpoint", False),
        "precision": "bf16 training autocast, float32 parameters and loss; PTv3 evaluation FP32, other evaluations bf16",
        "classes": CLASSES[args.dataset],
        "config": OmegaConf.to_container(cfg, resolve=True),
        "gpu": torch.cuda.get_device_name(),
        "torch": torch.__version__,
        "node": os.uname().nodename,
        "slurm_job": os.getenv("SLURM_JOB_ID"),
        "parameters": sum(x.numel() for x in model.parameters()),
    }
    retry_nonfinite = getattr(args, "retry_nonfinite_fp32", False)
    if retry_nonfinite:
        protocol["nonfinite_batch_retry"] = "retry identical batch in float32 with math SDPA before optimizer step"
    source_files = [
        "src/rebuttal/runner.py",
        "src/rebuttal/data.py",
        "src/rebuttal/metrics.py",
        "src/rebuttal/controls.py",
        "src/models/gpsnet.py",
        "src/models/knn_attention.py",
        "src/models/gene_cross_attention.py",
        "src/models/set_transformer.py",
        "src/models/point_transformer.py",
        "src/models/ptv3/model.py",
        "src/models/pointfish.py",
    ]
    protocol["source_sha256"] = {f: hashlib.sha256(Path(f).read_bytes()).hexdigest() for f in source_files}
    atomic_json(output / "protocol.json", protocol)
    model.cuda()
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(cfg.optimizer.lr),
        betas=tuple(cfg.optimizer.betas),
        weight_decay=float(cfg.optimizer.weight_decay),
    )
    warmup = int(cfg.lr_scheduler.warmup_steps)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda s: min((s + 1) / warmup, 1.0) if warmup else 1.0)
    train = RebuttalDataset(args.dataset, "train", args.variant)
    val = RebuttalDataset(args.dataset, "val", args.variant, shuffle_seed=271828)
    start_epoch, step, best = 0, 0, float("inf")
    if (output / "last.pt").exists():
        state = torch.load(output / "last.pt", map_location="cpu", weights_only=False)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        start_epoch, step, best = state["epoch"] + 1, state["step"], state["best"]
        torch.set_rng_state(state["rng"])
        torch.cuda.set_rng_state_all(state["cuda_rng"])
        del state
    started = time.time()
    for epoch in range(start_epoch, epochs):
        model.train()
        train.shuffle_seed = 161803 + epoch * 1000003 if args.variant == "shuffle" else None
        loader = make_loader(
            train,
            effective_batch,
            args.seed + epoch * 10007,
            True,
            workers=0 if args.variant == "abundance" else args.workers,
        )
        epoch_loss, epoch_elements = 0.0, 0
        t0 = time.time()
        for bi, batch in enumerate(loader):
            optimizer.zero_grad(set_to_none=True)
            if retry_nonfinite:
                cuda_rng = torch.cuda.get_rng_state()
                cpu_rng = torch.get_rng_state()
            batch_args = (model, batch, args.variant, micro, len(CLASSES[args.dataset]))
            try:
                batch_loss, batch_elements = backward_batch(*batch_args)
                grad = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            except (RuntimeError, FloatingPointError) as exc:
                if not retry_nonfinite or "non-finite" not in str(exc).lower():
                    raise
                print(f"Retrying epoch {epoch + 1} batch {bi + 1} in float32: {exc}", flush=True)
                optimizer.zero_grad(set_to_none=True)
                torch.cuda.set_rng_state(cuda_rng)
                torch.set_rng_state(cpu_rng)
                batch_loss, batch_elements = backward_batch(*batch_args, full_precision=True)
                grad = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            epoch_loss += batch_loss
            epoch_elements += batch_elements
            optimizer.step()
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
                atomic_json(output / "smoke.json", dict(passed=True, formal_training=False, **progress))
                return
        validation = predict(model, val, args.variant, eval_batch, args.workers)
        current = validation["bce"]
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
        if not getattr(args, "no_recovery_checkpoint", False):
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
    validation = predict(model, val, args.variant, eval_batch, args.workers)
    thresholds = fit_thresholds(validation["y"], validation["probability"])
    calibration = {
        "source_split": "val",
        "thresholds": thresholds.tolist(),
        "decision_rule": ">=",
        "validation_bce": validation["bce"],
        "validation": score(validation["y"], validation["probability"], thresholds),
    }
    atomic_json(output / "thresholds.json", calibration)  # Written BEFORE opening test data.
    save_predictions(output / "validation_predictions.npz", validation)
    if args.validation_only:
        result = {
            "dataset": args.dataset,
            "variant": args.variant,
            "seed": args.seed,
            "complete": True,
            "validation_only": True,
            "validation_bce": validation["bce"],
            "validation": calibration["validation"],
            "grid_size": args.grid_size,
            "lr": float(cfg.optimizer.lr),
        }
        atomic_json(output / "validation_result.json", result)
        print(json.dumps(result), flush=True)
        return
    test = RebuttalDataset(args.dataset, "test", args.variant, shuffle_seed=271828)
    predictions = predict(model, test, args.variant, eval_batch, args.workers)
    save_predictions(output / "test_predictions.npz", predictions)
    result = {
        "dataset": args.dataset,
        "variant": args.variant,
        "seed": args.seed,
        "complete": True,
        "thresholds": thresholds.tolist(),
        "test": score(predictions["y"], predictions["probability"], thresholds),
        "validation": calibration["validation"],
        "test_bce": predictions["bce"],
        "best": json.loads((output / "best.json").read_text()),
        "parameters": protocol["parameters"],
        "seconds_this_invocation": time.time() - started,
        "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
        "independent_test_fovs": len(set(test.meta["fovs"])),
    }
    atomic_json(output / "result.json", result)
    print(json.dumps(result), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=VOCAB, required=True)
    parser.add_argument(
        "--variant",
        choices=["gpsnet", "shuffle", "full_attention", "boundary", "pointfish", "baseline", "set_transformer", "ptv3", "abundance"],
        required=True,
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output")
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--lr", type=float)
    parser.add_argument("--grid-size", type=float)
    parser.add_argument(
        "--attention-backend", choices=["dense", "optimized"], default="optimized",
        help="Use the original dense GPSNet backends or the current optimized implementation.",
    )
    parser.add_argument("--validation-only", action="store_true")
    parser.add_argument("--microbatch", type=int)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--retry-nonfinite-fp32", action="store_true",
                        help="For Set Transformer, retry a nonfinite batch in float32 with math attention.")
    parser.add_argument("--smoke-steps", type=int, default=0)
    parser.add_argument("--no-recovery-checkpoint", action="store_true")
    args = parser.parse_args()
    if args.retry_nonfinite_fp32 and args.variant != "set_transformer":
        parser.error("--retry-nonfinite-fp32 requires --variant set_transformer")
    run(args)


if __name__ == "__main__":
    main()
