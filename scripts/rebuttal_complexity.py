"""Measure sparse KNN, the original dense mask, and full GPSNet attention."""

import argparse
import gc
import hashlib
import json
import os
import sys
import time
from pathlib import Path


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch
import torch.nn.functional as F
from omegaconf import OmegaConf
from scipy.spatial import cKDTree

from src.models.gpsnet import GPSNet
from src.rebuttal.runner import atomic_json


def knn(xy, k=256):
    n = len(xy)
    indices = cKDTree(xy).query(xy, k=min(n, k + 1), workers=1)[1]
    if indices.ndim == 1:
        indices = indices[:, None]
    # Synthetic continuous coordinates have no duplicates; exclude self explicitly.
    rows = [row[row != i][:k] for i, row in enumerate(indices)]
    out = np.full((n, k), -1, dtype=np.int64)
    for i, row in enumerate(rows):
        out[i, : len(row)] = row
    return out


class Regions:
    def __init__(self, model):
        self.events = {
            k: torch.cuda.Event(enable_timing=True)
            for k in ("encoder_start", "encoder_end", "decoder_start", "decoder_end")
        }
        self.handles = [
            model.encoder_blocks[0].register_forward_pre_hook(lambda *_: self.events["encoder_start"].record()),
            model.encoder_blocks[-1].register_forward_hook(lambda *_: self.events["encoder_end"].record()),
            model.decoder_blocks[0].register_forward_pre_hook(lambda *_: self.events["decoder_start"].record()),
            model.decoder_blocks[-1].register_forward_hook(lambda *_: self.events["decoder_end"].record()),
        ]

    def times(self):
        return {
            name + "_ms": self.events[name + "_start"].elapsed_time(self.events[name + "_end"])
            for name in ("encoder", "decoder")
        }

    def close(self):
        for handle in self.handles:
            handle.remove()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--genes", type=int, required=True)
    p.add_argument("--lengths", type=int, nargs="+", default=[256, 1024, 4096, 8192, 16384, 32768])
    p.add_argument("--repeats", type=int, default=7)
    p.add_argument("--modes", nargs="+", choices=["sparse", "dense", "full"], default=["sparse", "dense", "full"])
    p.add_argument("--training-repeats", type=int, default=3)
    p.add_argument("--warmups", type=int, default=10)
    p.add_argument("--output-root", default="outputs/rebuttal/sparse_knn/complexity")
    args = p.parse_args()
    if not os.getenv("SLURM_JOB_ID") or not torch.cuda.is_available():
        raise RuntimeError("Compute GPU required.")
    torch.set_num_threads(4)
    torch.manual_seed(101)
    torch.backends.cuda.matmul.allow_tf32 = True
    target = Path(args.output_root) / f"G{args.genes}"
    target.mkdir(parents=True, exist_ok=True)
    config = OmegaConf.create(
        {
            "hidden_size": 768,
            "num_heads": 12,
            "depth": 6,
            "decoder_depth": 6,
            "gene_vocab_size": args.genes,
            "num_labels": 4,
            "cross_attention_backend": "dense",  # Historical encoder-only scaling protocol.
        }
    )
    metadata = {
        "gpu": torch.cuda.get_device_name(),
        "uuid": str(torch.cuda.get_device_properties(0).uuid),
        "torch": torch.__version__,
        "node": os.uname().nodename,
        "slurm_job": os.environ["SLURM_JOB_ID"],
        "config": OmegaConf.to_container(config),
        "batch_size": 1,
        "knn": 256,
        "precision": "bf16 autocast",
        "inference_warmups": args.warmups,
        "inference_repeats": args.repeats,
        "training_warmups": 2,
        "training_repeats": args.training_repeats,
        "train_timing": "forward + BCE + backward + AdamW step, activation checkpointing enabled",
        "gpu_timing": "CUDA events, synchronized; resident input, preprocessing excluded",
        "end_to_end_timing": "wall clock, CPU synthetic coordinates -> KNN if used -> host-to-device -> forward -> synchronization; file I/O excluded",
        "cached_input_timing": "wall clock, CPU coordinates/genes/precomputed KNN -> host-to-device -> forward -> synchronization; disk I/O excluded; KNN preparation reported separately",
        "modes": args.modes,
        "implementation": {
            "sparse": "fused Triton gather/reduce over B*L*K explicit neighbor indices; no L*L encoder mask",
            "dense": "original dense L*L boolean KNN mask with SDPA",
            "full": "full attention with SDPA; all-valid encoder omits redundant mask so FlashAttention is eligible",
            "decoder": "unchanged dense gene-masked G*L cross-attention and G*G query attention",
        },
        "same_initial_weights_per_condition": True,
        "source_sha256": {p: hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in
                          ("src/models/gpsnet.py", "src/models/knn_attention.py", "scripts/rebuttal_complexity.py")},
    }
    atomic_json(target / "protocol.json", metadata)
    rows = []
    for length in args.lengths:
        xy = np.random.default_rng(101 + length).normal(size=(length, 2)).astype(np.float32)
        cpu_gene = torch.from_numpy(np.random.default_rng(59).integers(0, args.genes, size=(1, length))).long()
        cpu_coords = torch.from_numpy(xy).unsqueeze(0)
        t = time.perf_counter()
        neighbors = knn(xy)
        knn_ms = (time.perf_counter() - t) * 1000
        for mode in args.modes:
            torch.manual_seed(101)
            config.knn_backend = "sparse" if mode == "sparse" else "dense"
            model = GPSNet(config).cuda().eval()
            coords = cpu_coords.cuda()
            genes = cpu_gene.cuda()
            mask = torch.ones_like(genes, dtype=torch.bool)
            neighbor_tensor = torch.from_numpy(neighbors).unsqueeze(0).cuda() if mode != "full" else None
            row = {
                "L": length,
                "G": args.genes,
                "mode": mode,
                "parameters": sum(p.numel() for p in model.parameters()),
                "knn_cpu_ms": knn_ms if mode != "full" else 0.0,
            }
            regions = None
            optimizer = None
            try:

                @torch.inference_mode()
                def inference():
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        return model(coords, genes, mask, neighbor_tensor, return_shown_gene_mask=True)

                for _ in range(args.warmups):
                    inference()
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                base = torch.cuda.memory_allocated()
                regions = Regions(model)
                timings = []
                for _ in range(args.repeats):
                    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                    start.record()
                    inference()
                    end.record()
                    torch.cuda.synchronize()
                    timings.append(dict(full_model_ms=start.elapsed_time(end), **regions.times()))
                row["inference"] = {
                    key: {
                        "median": float(np.median([r[key] for r in timings])),
                        "min": float(min(r[key] for r in timings)),
                        "max": float(max(r[key] for r in timings)),
                    }
                    for key in timings[0]
                }
                row["inference"].update(
                    peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                    resident_allocated_bytes=base,
                    peak_reserved_bytes=torch.cuda.max_memory_reserved(),
                    raw=timings,
                )
                regions.close()
                regions = None
                cached = []
                for _ in range(args.repeats):
                    torch.cuda.synchronize()
                    t = time.perf_counter()
                    neighbor = torch.from_numpy(neighbors).unsqueeze(0).cuda() if mode != "full" else None
                    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                        model(cpu_coords.cuda(), cpu_gene.cuda(), mask, neighbor)
                    torch.cuda.synchronize()
                    cached.append((time.perf_counter() - t) * 1000)
                    del neighbor
                row["cached_input_wall_ms"] = cached
                e2e = []
                for _ in range(3):
                    torch.cuda.synchronize()
                    t = time.perf_counter()
                    neighbor = torch.from_numpy(knn(xy)).unsqueeze(0).cuda() if mode != "full" else None
                    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                        model(cpu_coords.cuda(), cpu_gene.cuda(), mask, neighbor)
                    torch.cuda.synchronize()
                    e2e.append((time.perf_counter() - t) * 1000)
                    del neighbor
                row["end_to_end_wall_ms"] = e2e
                model.train()
                model.enable_gradient_checkpointing()
                optimizer = torch.optim.AdamW(model.parameters(), lr=1e-5)
                target_y = torch.zeros(1, args.genes, 4, device="cuda")

                def training():
                    optimizer.zero_grad(set_to_none=True)
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        logits, present = model(coords, genes, mask, neighbor_tensor, return_shown_gene_mask=True)
                        loss = F.binary_cross_entropy_with_logits(logits.float()[present], target_y[present])
                    loss.backward()
                    optimizer.step()

                for _ in range(2):
                    training()
                optimizer.zero_grad(set_to_none=True)
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                base = torch.cuda.memory_allocated()
                training_ms = []
                for _ in range(args.training_repeats):
                    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                    start.record()
                    training()
                    end.record()
                    torch.cuda.synchronize()
                    training_ms.append(start.elapsed_time(end))
                row["training"] = {
                    "step_ms": training_ms,
                    "median_ms": float(np.median(training_ms)),
                    "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
                    "resident_allocated_bytes": base,
                    "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
                }
                row["status"] = "complete"
            except torch.cuda.OutOfMemoryError as exc:
                row["status"] = "oom"
                row["error"] = str(exc)[:600]
            finally:
                if regions is not None:
                    regions.close()
                model = optimizer = coords = genes = mask = neighbor_tensor = None
                gc.collect()
                torch.cuda.empty_cache()
            rows.append(row)
            atomic_json(target / "measurements.json", rows)
            print(json.dumps(row), flush=True)
    atomic_json(
        target / "complete.json",
        {"complete": True, "cases": len(rows), "oom": sum(x["status"] == "oom" for x in rows)},
    )


if __name__ == "__main__":
    main()
