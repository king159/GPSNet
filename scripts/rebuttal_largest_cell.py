"""Benchmark all attention backends on GPSBench's largest processed cell.

Run on one allocated GPU with the existing rebuttal environment. The cell is
selected only by RNA count across all three datasets and all original splits.
Training steps are disposable timing probes; no checkpoint is modified/saved.
"""

import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from omegaconf import OmegaConf
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F

from scripts.prepare_hf_dataset import knn_without_self
from scripts.rebuttal_complexity import Regions
from src.rebuttal.data import RebuttalDataset, VOCAB
from src.rebuttal.runner import atomic_json, build_model, seed_all


def summary(values):
    return dict(median=float(np.median(values)), min=float(min(values)),
                max=float(max(values)), raw=[float(v) for v in values])


def select_cell():
    rows = []
    for dataset in VOCAB:
        for split in ("train", "val", "test"):
            cache = Path("outputs/rebuttal/cache") / f"{dataset}_{split}"
            meta = json.loads((cache / "metadata.json").read_text())
            counts = np.load(cache / "counts.npy", mmap_mode="r")
            lengths = counts.sum(axis=1, dtype=np.int64)
            index = int(lengths.argmax())
            cell = meta["cell_ids"][index]
            spot = Path("kongzhuan") / f"{dataset}_{split}" / f"{dataset}_{split}_spots_{cell}.parquet"
            assert pq.ParquetFile(spot).metadata.num_rows == int(lengths[index])
            rows.append(dict(dataset=dataset, split=split, cell_id=cell, index=index,
                             fov=meta["fovs"][index], rnas=int(lengths[index]),
                             present_genes=int((counts[index] > 0).sum()),
                             cells_scanned=len(lengths), spot_file=str(spot)))
    return dict(selection="Maximum processed model-input RNA count across all train/val/test cells; no subsampling",
                splits=rows, largest=max(rows, key=lambda row: row["rnas"]),
                cells_scanned=sum(row["cells_scanned"] for row in rows))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="outputs/rebuttal/sparse_knn/largest_cell")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--warmups", type=int, default=10)
    parser.add_argument("--repeats", type=int, default=30)
    parser.add_argument("--training-repeats", type=int, default=10)
    parser.add_argument("--cross-backends", nargs="+", choices=("dense", "grouped", "auto"), default=["dense"])
    parser.add_argument("--modes", nargs="+", choices=("full", "sparse", "dense"), default=["full", "sparse", "dense"])
    parser.add_argument("--selection", help="Optional explicit cell-selection JSON, using the selection.json schema")
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("Timing requires a CUDA GPU.")
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    selection = json.loads(Path(args.selection).read_text()) if args.selection else select_cell()
    atomic_json(output / "selection.json", selection)
    cell = selection["largest"]
    print("Selected " + json.dumps(cell), flush=True)

    data = RebuttalDataset(cell["dataset"], cell["split"], "gpsnet")
    cpu = data.collate_fn([data[cell["index"]]])
    assert cpu["genes"].shape[1] == cell["rnas"]
    assert int((cpu["counts"] > 0).sum()) == cell["present_genes"]
    table = pq.read_table(cell["spot_file"], columns=["x", "y"], use_threads=False)
    normalized_xy = np.column_stack([table["x"].to_numpy(), table["y"].to_numpy()])
    neighbors = cpu["knn"][0].numpy()
    k = neighbors.shape[1]
    knn_times = []
    for _ in range(5):
        started = time.perf_counter()
        rebuilt = knn_without_self(normalized_xy, k).astype(neighbors.dtype, copy=False)
        knn_times.append((time.perf_counter() - started) * 1000)
        assert np.array_equal(rebuilt, neighbors), "Online KNN differs from the prepared graph"
    del rebuilt

    source = Path("outputs/rebuttal/runs") / cell["dataset"] / "gpsnet" / f"seed{args.seed}"
    state = torch.load(source / "best.pt", map_location="cpu", weights_only=True)
    _, cfg = build_model(cell["dataset"], "gpsnet", args.seed)
    protocol = dict(
        cell=cell, selection_scope=selection["selection"], cells_scanned=selection["cells_scanned"],
        checkpoint=str(source / "best.pt"),
        checkpoint_sha256=hashlib.sha256((source / "best.pt").read_bytes()).hexdigest(),
        checkpoint_selection=json.loads((source / "best.json").read_text()),
        input_sha256=hashlib.sha256(Path(cell["spot_file"]).read_bytes()).hexdigest(),
        config=OmegaConf.to_container(cfg.model), batch_size=1, knn=k,
        neighbor_input_dtype=str(cpu["knn"].dtype),
        vocabulary=VOCAB[cell["dataset"]], precision="BF16 autocast, FP32 weights",
        gpu=torch.cuda.get_device_name(), gpu_uuid=str(torch.cuda.get_device_properties(0).uuid),
        node=os.uname().nodename, job=os.getenv("SLURM_JOB_ID"), torch=torch.__version__,
        inference_warmups=args.warmups, inference_repeats=args.repeats,
        training_warmups=3, training_repeats=args.training_repeats,
        modes=args.modes, cross_backends=args.cross_backends, same_checkpoint_for_all_modes=True,
        gpu_timing="Synchronized CUDA events; entire model, GPU-resident real inputs",
        cached_timing="CPU preprocessed coordinates/genes/cached KNN -> GPU -> model -> synchronization",
        online_timing="CPU normalized real coordinates -> single-threaded exact KNN -> GPU -> model -> synchronization",
        excluded="File I/O, normalization, checkpoint loading and kernel compilation",
        training_timing="Forward + BCE on present genes + backward + AdamW; activation checkpointing; disposable model copy",
        graph_rebuild_matches_cached=True, knn_cpu_ms=summary(knn_times),
        source_sha256={name: hashlib.sha256(Path(name).read_bytes()).hexdigest() for name in (
            "src/models/gpsnet.py", "src/models/knn_attention.py", "src/models/gene_cross_attention.py",
            "src/rebuttal/data.py", "scripts/rebuttal_largest_cell.py",
            "scripts/prepare_hf_dataset.py", "scripts/rebuttal_complexity.py")},
    )
    del _
    atomic_json(output / "protocol.json", protocol)
    results = []
    probabilities = {}
    for cross_backend, mode in [(cross, mode) for cross in args.cross_backends for mode in args.modes]:
        case = f"{mode}_{cross_backend}"
        seed_all(args.seed)
        model, _ = build_model(cell["dataset"], "gpsnet", args.seed)
        model.load_state_dict(state, strict=True)
        model.knn_backend = "sparse" if mode == "sparse" else "dense"
        model.cross_attention_backend = cross_backend
        model.cuda().eval()
        keys = ("coords", "genes", "mask", "labels", "counts")
        batch = {name: cpu[name].cuda() for name in keys}
        batch["knn"] = cpu["knn"].cuda() if mode != "full" else None
        row = dict(mode=mode, cross_backend=cross_backend, case=case,
                   resolved_cross_backend="grouped" if model._use_grouped_cross_attention(batch["coords"]) else "dense",
                   parameters=sum(p.numel() for p in model.parameters()))
        optimizer = regions = None
        print("Starting " + case, flush=True)
        try:
            @torch.inference_mode()
            def inference():
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    return model(batch["coords"], batch["genes"], batch["mask"], batch["knn"],
                                 return_shown_gene_mask=True)

            for _ in range(args.warmups):
                inference()
            logits, present = inference()
            assert torch.equal(present, batch["counts"] > 0)
            assert torch.isfinite(logits).all()
            probabilities[case] = logits.float().sigmoid().cpu().numpy()
            np.save(output / f"{case}_probabilities.npy", probabilities[case])
            del logits, present
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            resident = torch.cuda.memory_allocated()
            regions = Regions(model)
            timings = []
            for _ in range(args.repeats):
                start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                start.record()
                inference()
                end.record()
                torch.cuda.synchronize()
                timings.append(dict(full_model_ms=start.elapsed_time(end), **regions.times()))
            row["inference"] = {name: summary([r[name] for r in timings]) for name in timings[0]}
            row["inference"].update(peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                                    resident_allocated_bytes=resident)
            regions.close()
            regions = None
            for online in (False, True):
                elapsed = []
                for _ in range(5 if online else args.repeats):
                    torch.cuda.synchronize()
                    started = time.perf_counter()
                    graph = None
                    if mode != "full":
                        graph = (torch.from_numpy(knn_without_self(normalized_xy, k).astype(neighbors.dtype, copy=False)).unsqueeze(0)
                                 if online else cpu["knn"])
                        graph = graph.cuda()
                    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                        model(cpu["coords"].cuda(), cpu["genes"].cuda(), cpu["mask"].cuda(), graph)
                    torch.cuda.synchronize()
                    elapsed.append((time.perf_counter() - started) * 1000)
                    del graph
                row["online_knn_ms" if online else "cached_input_ms"] = summary(elapsed)
            print(case + " inference_ms=" + str(row["inference"]["full_model_ms"]["median"]), flush=True)

            model.train()
            model.enable_gradient_checkpointing()
            optimizer = torch.optim.AdamW(model.parameters(), lr=1e-5)

            def train_step():
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    logits, present = model(batch["coords"], batch["genes"], batch["mask"], batch["knn"],
                                            return_shown_gene_mask=True)
                    loss = F.binary_cross_entropy_with_logits(logits.float()[present], batch["labels"][present])
                loss.backward()
                optimizer.step()
                return loss.detach()

            for _ in range(3):
                loss = train_step()
            assert torch.isfinite(loss)
            del loss
            optimizer.zero_grad(set_to_none=True)
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            elapsed = []
            for _ in range(args.training_repeats):
                start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                start.record()
                train_step()
                end.record()
                torch.cuda.synchronize()
                elapsed.append(start.elapsed_time(end))
            row["training"] = dict(step_ms=summary(elapsed), peak_allocated_bytes=torch.cuda.max_memory_allocated())
            row["status"] = "complete"
        except torch.cuda.OutOfMemoryError as exc:
            row.update(status="oom", error=str(exc)[:500])
        finally:
            if regions is not None:
                regions.close()
            model = optimizer = batch = None
            gc.collect()
            torch.cuda.empty_cache()
        results.append(row)
        atomic_json(output / "measurements.json", results)
        print(json.dumps({"case": case, "status": row["status"]}), flush=True)

    comparison = {}
    selected = cpu["counts"].numpy() > 0
    thresholds = np.asarray(json.loads((source / "thresholds.json").read_text())["thresholds"])
    pairs = [(f"{mode}_{cross}", f"{mode}_dense") for mode in args.modes for cross in ("grouped", "auto")]
    pairs += [(f"sparse_{cross}", f"dense_{cross}") for cross in args.cross_backends]
    for new, ref in pairs:
        if new not in probabilities or ref not in probabilities:
            continue
        differences = np.abs(probabilities[new][selected] - probabilities[ref][selected])
        comparison[f"{new}_vs_{ref}"] = dict(max_probability_difference=float(differences.max()),
            mean_probability_difference=float(differences.mean()),
            binary_disagreement=float(np.mean((probabilities[new][selected] >= thresholds) !=
                                              (probabilities[ref][selected] >= thresholds))))
    atomic_json(output / "complete.json", dict(complete=all(r["status"] == "complete" for r in results),
                cases=len(results), cell=cell, numerical_agreement=comparison))
    print("DONE " + json.dumps(comparison), flush=True)


if __name__ == "__main__":
    main()
