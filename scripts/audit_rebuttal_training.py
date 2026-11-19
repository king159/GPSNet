"""Inventory distinct neural fits, including unselected validation candidates."""

import argparse
import json
import os
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--require-complete", action="store_true")
    args = parser.parse_args()
    if not os.getenv("SLURM_JOB_ID"):
        raise RuntimeError("Run on an allocated compute node.")
    root = Path("outputs/rebuttal")
    paths = set()
    for pattern in (
        "runs/*/*/seed*/protocol.json",
        "trials/*/*/*/seed*/protocol.json",
        "manual_validation/*/seed*/protocol.json",
    ):
        paths.update(p.parent.resolve() for p in root.glob(pattern))
    rows = []
    for path in sorted(paths):
        protocol = json.loads((path / "protocol.json").read_text())
        history = [json.loads(line) for line in (path / "history.jsonl").read_text().splitlines()]
        best = json.loads((path / "best.json").read_text())
        epochs = sorted({row["epoch"] for row in history})
        complete_budget = epochs == list(range(1, protocol["epochs"] + 1))
        completed_output = any((path / name).exists() for name in ("result.json", "validation_result.json"))
        best_consistent = abs(best["validation_bce"] - min(row["validation_bce"] for row in history)) < 1e-6
        checkpoint_bytes = (path / "best.pt").stat().st_size
        assert protocol["seed"] in (42, 137, 2026)
        row = {
            "path": str(path.relative_to(Path.cwd())),
            "dataset": protocol["dataset"],
            "variant": protocol["variant"],
            "seed": protocol["seed"],
            "epochs_expected": protocol["epochs"],
            "epochs_seen": epochs,
            "history_rows": len(history),
            "replayed_epoch_rows": len(history) - len(epochs),
            "best_epoch": best["epoch"],
            "best_validation_bce": best["validation_bce"],
            "checkpoint_bytes": checkpoint_bytes,
            "complete": complete_budget and completed_output and best_consistent and checkpoint_bytes > 0,
        }
        rows.append(row)
    report = {
        "expected_distinct_neural_fits": 99,
        "scope": "57 selected core fits + 36 extra validation candidates + 6 human follow-up fits; symlinks deduplicated.",
        "fits_found": len(rows),
        "fits_complete": sum(row["complete"] for row in rows),
        "fits": rows,
    }
    (root / "summary" / "training_inventory.json").write_text(json.dumps(report, indent=2) + "\n")
    print({key: value for key, value in report.items() if key != "fits"})
    if args.require_complete:
        assert report["fits_found"] == report["fits_complete"] == 99, report


if __name__ == "__main__":
    main()
