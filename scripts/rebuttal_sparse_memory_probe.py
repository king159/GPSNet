"""Diagnose largest-cell inference memory in a fresh process per backend."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
from torch.profiler import ProfilerActivity, profile

from src.rebuttal.data import RebuttalDataset
from src.models.knn_attention import prepare_neighbors
from src.rebuttal.runner import atomic_json, build_model, seed_all


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("full", "sparse"), required=True)
    parser.add_argument("--index-bits", type=int, choices=(32, 64), default=64)
    parser.add_argument("--root", default="outputs/rebuttal/sparse_knn/largest_cell")
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("A CUDA GPU is required.")
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    seed_all(42)
    root = Path(args.root)
    cell = json.loads((root / "selection.json").read_text())["largest"]
    data = RebuttalDataset(cell["dataset"], cell["split"], "gpsnet")
    cpu = data.collate_fn([data[cell["index"]]])
    model, _ = build_model(cell["dataset"], "gpsnet", 42)
    checkpoint = Path("outputs/rebuttal/runs") / cell["dataset"] / "gpsnet/seed42/best.pt"
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    model.knn_backend = "sparse"
    model.cross_attention_backend = "dense"  # Isolate the original encoder graph overhead.
    model.cuda().eval()
    batch = {name: cpu[name].cuda() for name in ("coords", "genes", "mask", "labels", "counts")}
    batch["knn"] = (cpu["knn"].to(torch.int32 if args.index_bits == 32 else torch.int64).cuda()
                    if args.mode == "sparse" else None)

    @torch.inference_mode()
    def forward():
        with torch.autocast("cuda", dtype=torch.bfloat16):
            return model(batch["coords"], batch["genes"], batch["mask"], batch["knn"])

    for _ in range(10):
        forward()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    resident = torch.cuda.memory_allocated()
    for _ in range(3):
        forward()
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated()
    prepared_bytes = 0
    if batch["knn"] is not None:
        prepared = prepare_neighbors(batch["knn"], batch["mask"])
        if prepared.data_ptr() != batch["knn"].data_ptr():
            prepared_bytes = prepared.numel() * prepared.element_size()
        del prepared
    with profile(activities=[ProfilerActivity.CPU]) as prof:
        forward()
        torch.cuda.synchronize()
    operators = {event.key: event.count for event in prof.key_averages()
                 if any(word in event.key for word in ("scaled_dot_product", "flash_attention", "efficient_attention"))}
    edge_count = int(cpu["knn"].numel())
    row = dict(mode=args.mode, input_index_bits=args.index_bits, cell=cell,
               gpu=torch.cuda.get_device_name(), job=os.getenv("SLURM_JOB_ID"),
               resident_allocated_bytes=resident, peak_allocated_bytes=peak,
               incremental_peak_bytes=peak-resident,
               input_neighbor_bytes=0 if args.mode == "full" else edge_count * (args.index_bits // 8),
               prepared_int32_neighbor_bytes=prepared_bytes,
               edges=edge_count, attention_operators=operators,
               scope="Fresh process, inference only; profiler runs after memory measurement",
               source_sha256={name: hashlib.sha256(Path(name).read_bytes()).hexdigest() for name in (
                   "src/models/gpsnet.py", "src/models/knn_attention.py", "src/rebuttal/data.py")})
    output = root / "memory_probe"
    output.mkdir(parents=True, exist_ok=True)
    atomic_json(output / f"{args.mode}_int{args.index_bits}.json", row)
    print(json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
