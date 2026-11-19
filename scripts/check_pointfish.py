"""Run PointFISH adapter checks on real training cells inside a Slurm GPU job."""

import argparse
import json
import os
import socket
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from omegaconf import OmegaConf

from src.data.data_reader import SpatialGeneDataset
from src.models.model_factory import get_model_by_name
from src.models.pointfish import UPSTREAM_REVISION


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("outputs/rebuttal/pointfish_adapter_check.json"))
    parser.add_argument("--datasets", nargs="+", default=["NIH3T3", "U2OS", "Lung"])
    args = parser.parse_args()
    if not os.environ.get("SLURM_JOB_ID") or not torch.cuda.is_available():
        raise RuntimeError("Run this check on an allocated GPU compute node.")
    torch.set_num_threads(min(4, int(os.environ.get("SLURM_CPUS_PER_TASK", 4))))
    report = {
        "host": socket.gethostname(), "slurm_job_id": os.environ["SLURM_JOB_ID"],
        "python": sys.executable, "torch": torch.__version__, "gpu": torch.cuda.get_device_name(),
        "upstream_revision": UPSTREAM_REVISION, "formal_training": False, "datasets": [],
    }
    for name in args.datasets:
        torch.manual_seed(42)
        config = OmegaConf.load(f"configs/train/{name}/pointfish_hf.yaml")
        config.dataset.data_path = config.dataset.train_path
        dataset = SpatialGeneDataset(config.dataset)
        sample_indices = sorted({0, len(dataset) // 2})
        model = get_model_by_name(config).cuda().train()
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        start = time.perf_counter()
        result = {"name": name, "parameters": sum(p.numel() for p in model.parameters()), "samples": []}
        for index in sample_indices:
            cell_id = dataset.table["cell_id"][index].as_py()
            batch = [tensor.cuda() for tensor in dataset.collate_fn([dataset[index]])]
            genes, coords, labels, mask, knn = batch
            assert knn.shape[-1] == 0
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits, present = model(
                    rna_coords=coords, rna_genes=genes, attention_mask=mask,
                    knn_indices=knn, return_shown_gene_mask=True,
                )
                loss = F.binary_cross_entropy_with_logits(logits[present], labels[present].float())
            assert logits.shape == labels.shape
            assert int(present.sum()) == int(torch.unique(genes[mask]).numel())
            assert torch.isfinite(logits).all() and torch.isfinite(loss)
            loss.backward()
            gradients = [p.grad for p in model.parameters() if p.requires_grad]
            assert all(g is not None and torch.isfinite(g).all() for g in gradients)
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            assert torch.isfinite(norm), "Nonfinite gradient norm"
            optimizer.step()
            result["samples"].append({
                "cell_id": cell_id, "molecules": int(mask.sum()),
                "present_genes": int(present.sum()), "loss": float(loss.detach()),
                "gradient_norm": float(norm),
            })
        model.eval()
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            joint = [tensor.cuda() for tensor in dataset.collate_fn([dataset[i] for i in sample_indices])]
            joint_logits, joint_present = model(
                rna_coords=joint[1], rna_genes=joint[0], attention_mask=joint[3],
                return_shown_gene_mask=True,
            )
            assert joint_logits.shape == joint[2].shape and torch.isfinite(joint_logits).all()
            assert int(joint_present.sum()) == sum(s["present_genes"] for s in result["samples"])
        result["variable_length_multi_cell_batch_passed"] = True
        torch.cuda.synchronize()
        result.update(
            elapsed_seconds=time.perf_counter() - start,
            peak_gpu_memory_bytes=torch.cuda.max_memory_allocated(),
            finite_forward_backward=True,
        )
        report["datasets"].append(result)
        print(json.dumps(result), flush=True)
        del optimizer, model, dataset, batch, logits, labels, loss, gradients, joint, joint_logits
        torch.cuda.empty_cache()
    assert "tensorflow" not in sys.modules
    report["tensorflow_imported"] = False
    report["passed"] = True
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
