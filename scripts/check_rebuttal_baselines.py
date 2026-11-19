"""Real-data checks of PTv3 train/eval behavior in the project GPU environment."""

import json
import os
import sys
from pathlib import Path


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
import torch.nn.functional as F

from src.rebuttal.data import RebuttalDataset
from src.rebuttal.runner import atomic_json, build_model, forward, to_device


def main():
    if not os.getenv("SLURM_JOB_ID"):
        raise RuntimeError("Compute GPU required.")
    torch.set_num_threads(4)
    results = []
    for dataset in ("U2OS", "Lung"):
        data = RebuttalDataset(dataset, "train", "baseline")
        batch = to_device(data.collate_fn([data[0], data[len(data) // 2]]))
        model, _ = build_model(dataset, "baseline", 42)
        model.cuda().eval()
        bn = [m for m in model.modules() if isinstance(m, torch.nn.BatchNorm1d)]
        before = [(m.running_mean.clone(), m.running_var.clone()) for m in bn]
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            a, mask = forward(model, batch, "baseline")
            b, mask2 = forward(model, batch, "baseline")
        torch.testing.assert_close(a, b, rtol=1e-3, atol=5e-4)
        assert torch.equal(mask, batch["counts"] > 0)
        assert torch.equal(mask, mask2)
        assert not any(m.training for m in model.modules())
        for m, (mean, var) in zip(bn, before):
            torch.testing.assert_close(m.running_mean, mean)
            torch.testing.assert_close(m.running_var, var)
        model.train()
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-5)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits, present = forward(model, batch, "baseline")
            loss = F.binary_cross_entropy_with_logits(logits.float()[present], batch["labels"][present])
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1, error_if_nonfinite=True)
        optimizer.step()
        results.append(
            {
                "dataset": dataset,
                "passed": True,
                "formal_training": False,
                "repeated_eval_max_difference": float((a - b).abs().max()),
                "train_loss": float(loss.detach()),
                "grad_norm": float(norm),
                "batch_norm_layers": len(bn),
                "eval_updates_running_statistics": False,
            }
        )
        print(json.dumps(results[-1]), flush=True)
        del model, optimizer, batch
        torch.cuda.empty_cache()
    atomic_json("outputs/rebuttal/baseline_adapter_check.json", results)


if __name__ == "__main__":
    main()
