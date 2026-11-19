"""Select one shared hyperparameter by mean validation BCE over matched seeds."""

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.rebuttal.runner import atomic_json


SEEDS = (42, 137, 2026)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", required=True)
    p.add_argument("--method", choices=["ptv3", "pointfish", "set_transformer"], required=True)
    p.add_argument(
        "--evaluation-gpus", nargs=3, help="Three distinct allocated GPU UUIDs for parallel frozen-model evaluation."
    )
    args = p.parse_args()
    if not os.getenv("SLURM_JOB_ID"):
        raise RuntimeError("Compute GPU required.")
    completed_selection = Path(f"outputs/rebuttal/selections/{args.dataset}_{args.method}.json")
    if completed_selection.exists() and json.loads(completed_selection.read_text()).get("complete"):
        print("Selection and final evaluation already complete", completed_selection, flush=True)
        return
    variant = "pointfish" if args.method == "pointfish" else "baseline"
    candidates = {
        "ptv3": ("0.01", "0.1", "3.0"),
        "pointfish": ("1e-05", "0.0001", "0.001"),
        "set_transformer": ("1e-05", "3e-05", "0.0001"),
    }[args.method]

    def folder(value, seed):
        if args.method in ("pointfish", "set_transformer") and value == "1e-05":
            archived = Path(f"outputs/rebuttal/trials/{args.dataset}/{args.method}/unselected_default/seed{seed}")
            return (
                archived if archived.exists() else Path(f"outputs/rebuttal/runs/{args.dataset}/{variant}/seed{seed}")
            )
        prefix = "grid" if args.method == "ptv3" else "lr"
        return Path(f"outputs/rebuttal/trials/{args.dataset}/{args.method}/{prefix}{value}/seed{seed}")

    def validation(path):
        if (path / "validation_result.json").exists():
            return json.loads((path / "validation_result.json").read_text())["validation_bce"]
        if args.method in ("pointfish", "set_transformer") and (path / "result.json").exists():
            # Never inspect its test metrics when selecting the learning rate.
            return json.loads((path / "best.json").read_text())["validation_bce"]
        return None

    while True:
        values = {candidate: [validation(folder(candidate, seed)) for seed in SEEDS] for candidate in candidates}
        if all(all(v is not None for v in row) for row in values.values()):
            break
        print("Waiting for all validation-only candidates", values, flush=True)
        time.sleep(30)
    # Preserve the training invocation before frozen evaluation refreshes protocol.json.
    for candidate in candidates:
        for seed in SEEDS:
            trial = folder(candidate, seed)
            snapshot = trial / "training_protocol.json"
            if not snapshot.exists():
                atomic_json(snapshot, json.loads((trial / "protocol.json").read_text()))
    means = {k: sum(v) / len(v) for k, v in values.items()}
    selected = min(candidates, key=lambda x: means[x])  # Fixed candidate-order tie break.
    target = Path(f"outputs/rebuttal/selections/{args.dataset}_{args.method}.json")
    target.parent.mkdir(parents=True, exist_ok=True)
    atomic_json(
        target,
        {
            "dataset": args.dataset,
            "method": args.method,
            "criterion": "minimum mean validation BCE over seeds 42,137,2026",
            "candidates": values,
            "mean_validation_bce": means,
            "selected": selected,
            "test_used_for_selection": False,
        },
    )
    print("SELECTED", args.dataset, args.method, selected, means, flush=True)

    if args.evaluation_gpus:
        if len(set(args.evaluation_gpus)) != 3:
            raise ValueError("Parallel evaluations require three distinct allocated GPUs.")
        logs = target.parent / "evaluation_logs"
        logs.mkdir(exist_ok=True)
        processes = []
        for seed, gpu in zip(SEEDS, args.evaluation_gpus):
            trained = folder(selected, seed)
            if (trained / "result.json").exists():
                continue
            option = "--grid-size" if args.method == "ptv3" else "--lr"
            command = [
                sys.executable,
                "-m",
                "src.rebuttal.runner",
                "--dataset",
                args.dataset,
                "--variant",
                variant,
                "--seed",
                str(seed),
                option,
                selected,
                "--output",
                str(trained),
            ]
            log_path = logs / f"{args.dataset}_{args.method}_seed{seed}.log"
            handle = log_path.open("a")
            process = subprocess.Popen(
                command,
                stdout=handle,
                stderr=subprocess.STDOUT,
                env={
                    **os.environ,
                    "CUDA_VISIBLE_DEVICES": gpu,
                    "OMP_NUM_THREADS": "4",
                    "OPENBLAS_NUM_THREADS": "1",
                    "MKL_NUM_THREADS": "4",
                },
            )
            processes.append((seed, process, handle, log_path))
        errors = []
        for seed, process, handle, log_path in processes:
            code = process.wait()
            handle.close()
            print("FROZEN EVALUATION", seed, code, log_path, flush=True)
            if code:
                errors.append((seed, code, str(log_path)))
        if errors:
            raise RuntimeError(f"Frozen evaluations failed: {errors}")
    for seed in SEEDS:
        trained = folder(selected, seed)
        if not (trained / "result.json").exists():
            option = "--grid-size" if args.method == "ptv3" else "--lr"
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "src.rebuttal.runner",
                    "--dataset",
                    args.dataset,
                    "--variant",
                    variant,
                    "--seed",
                    str(seed),
                    option,
                    selected,
                    "--output",
                    str(trained),
                ],
                check=True,
            )
        destination = Path(f"outputs/rebuttal/runs/{args.dataset}/{variant}/seed{seed}")
        if trained.resolve() == destination.resolve():
            continue
        if destination.exists() or destination.is_symlink():
            archive = Path(f"outputs/rebuttal/trials/{args.dataset}/{args.method}/unselected_default/seed{seed}")
            archive.parent.mkdir(parents=True, exist_ok=True)
            destination.rename(archive)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.symlink_to(trained.resolve(), target_is_directory=True)
    paired = Path(f"outputs/rebuttal/summary/paired_{args.dataset}_{variant}.json")
    if paired.exists():
        archived_stats = paired.parent / "superseded"
        archived_stats.mkdir(exist_ok=True)
        paired.rename(archived_stats / (str(time.time_ns()) + "_" + paired.name))
    selection = json.loads(target.read_text())
    selection["complete"] = True
    atomic_json(target, selection)


if __name__ == "__main__":
    main()
