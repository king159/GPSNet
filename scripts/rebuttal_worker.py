"""One Slurm GPU worker; atomically claims independent experiment tasks."""

import json
import os
import socket
import subprocess
import sys
import time
from pathlib import Path


QUEUE = Path(os.environ.get("REBUTTAL_QUEUE", "outputs/rebuttal/queue"))


def claim():
    tasks = json.loads((QUEUE / "tasks.json").read_text())
    for task in tasks:
        marker = QUEUE / "claims" / task["id"]
        try:
            marker.mkdir()
        except FileExistsError:
            continue
        state = {
            "status": "running",
            "node": socket.gethostname(),
            "rank": os.getenv("SLURM_PROCID"),
            "gpu": os.getenv("CUDA_VISIBLE_DEVICES"),
            "start": time.time(),
            "pid": os.getpid(),
        }
        (marker / "status.json").write_text(json.dumps(state, indent=2))
        return task
    return None


def finish(task, code):
    path = QUEUE / "claims" / task["id"] / "status.json"
    state = json.loads(path.read_text())
    state.update(status="complete" if code == 0 else "failed", exit_code=code, end=time.time())
    path.write_text(json.dumps(state, indent=2))


def main():
    import torch

    if not os.getenv("SLURM_PROCID") or not torch.cuda.is_available():
        raise RuntimeError("Launch via the 24-task Slurm step.")
    if torch.cuda.device_count() != 1:
        raise RuntimeError(f"Expected exactly one assigned GPU, saw {torch.cuda.device_count()}")
    print(
        json.dumps(
            {
                "node": socket.gethostname(),
                "rank": os.getenv("SLURM_PROCID"),
                "gpu": os.getenv("CUDA_VISIBLE_DEVICES"),
                "torch": torch.__version__,
                "uuid": str(torch.cuda.get_device_properties(0).uuid),
            }
        ),
        flush=True,
    )
    while task := claim():
        print("START", task["id"], flush=True)
        with (QUEUE / "logs" / (task["id"] + ".log")).open("a") as log:
            process = subprocess.run(
                [sys.executable, *task["args"]],
                stdout=log,
                stderr=subprocess.STDOUT,
                env={
                    **os.environ,
                    "OMP_NUM_THREADS": "4",
                    "OPENBLAS_NUM_THREADS": "1",
                    "MKL_NUM_THREADS": "4",
                    "PYTHONUNBUFFERED": "1",
                },
            )
        finish(task, process.returncode)
        print("FINISH", task["id"], process.returncode, flush=True)


if __name__ == "__main__":
    main()
