
"""Audit already completed gene-holdout runs without waiting for other methods."""
import datetime
import json
import os
import sys
from pathlib import Path


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np

from scripts.summarize_rebuttal_heldout import audit, digest, load
from src.rebuttal.heldout import ROOT
from src.rebuttal.runner import atomic_json


def main():
    if not os.getenv("SLURM_JOB_ID"):
        raise RuntimeError("Allocated compute node required.")
    partition=load(ROOT/"partition.json")
    cache={}
    fovs={}
    for split in ("train","val","test"):
        folder=ROOT/"data"/split if split!="test" else Path("outputs/rebuttal/cache/Lung_test")
        metadata=load(folder/"metadata.json")
        labels=np.load(folder/"labels.npy",mmap_mode="r")
        counts=np.load(folder/"counts.npy",mmap_mode="r")
        cache[split]=(labels,counts,metadata)
        fovs[split]=set(map(str,metadata["fovs"]))
        if split!="test":
            complete=load(folder/"complete.json")
            for name,expected in complete["sha256"].items():
                assert digest(folder/name)==expected,(split,name)
            assert not counts[:,partition["heldout_ids"]].any()
            assert not labels[:,partition["heldout_ids"]].any()
            genes=np.load(folder/"genes.npy",mmap_mode="r")
            seen_mask=np.zeros(960,dtype=bool)
            seen_mask[partition["seen_ids"]]=True
            for low in range(0,len(genes),1000000):
                assert seen_mask[genes[low:low+1000000]].all()
            original=Path("outputs/rebuttal/cache")/f"Lung_{split}"
            original_metadata=load(original/"metadata.json")
            rows=np.asarray(metadata["original_cell_indices"])
            assert [original_metadata["cell_ids"][i] for i in rows]==metadata["cell_ids"]
            seen=np.asarray(partition["seen_ids"])
            for name,actual in (("counts",counts),("labels",labels)):
                expected=np.load(original/(name+".npy"),mmap_mode="r")
                for low in range(0,len(rows),1024):
                    rr=rows[low:low+1024]
                    np.testing.assert_array_equal(actual[low:low+len(rr),seen],expected[rr[:,None],seen[None,:]])
            print(f"Input audit passed: {split}",flush=True)
    assert not(fovs["train"]&fovs["val"] or fovs["train"]&fovs["test"] or fovs["val"]&fovs["test"])
    checks=[]
    pending=[]
    for variant in ("gpsnet","shuffle","pointfish","global_prior"):
        folders=[ROOT/"runs"/variant] if variant=="global_prior" else [ROOT/"runs"/variant/f"seed{s}" for s in (42,137,2026)]
        for folder in folders:
            if not (folder/"result.json").exists():
                pending.append(str(folder))
                continue
            checks.append(audit(folder,partition,cache))
            print(f"Completed-run audit passed: {folder}",flush=True)
    summary={
        "created_at_utc":datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "complete":not pending,"all_completed_artifacts_passed":True,
        "neural_fits":sum(c["variant"]!="global_prior" for c in checks),
        "audited_artifacts":len(checks),"partition":partition,"checks":checks,
        "pending":pending,
        "scope":"Audit of completed artifacts only; no aggregate full-study conclusion while PointFISH remains pending.",
    }
    (ROOT/"summary").mkdir(parents=True,exist_ok=True)
    atomic_json(ROOT/"summary/completed_artifact_audit.json",summary)
    lines=["# Completed Lung gene-holdout artifact audit","",
           f"Audited {summary['neural_fits']} completed neural fits and {len(checks)-summary['neural_fits']} deterministic prior.",
           f"Pending artifacts: {len(pending)}.","",
           "The audit checks full training/validation cache hashes, held-out RNA/label exclusion, seen-reference preservation, disjoint FOVs, saved predictions, exact thresholds, checkpoint selection, source hashes and frozen initialized identity rows.",
           "This is an interim artifact audit, not the completed nine-fit comparison. No full-study macro-F1 ranking or cross-method conclusion is inferred here.","",
           "| Method | Seed | Passed |","| --- | --- | --- |"]
    for row in checks:
        lines.append(f"| {row['variant']} | {row['seed']} | Yes |")
    Path("docs/kdd27_heldout_gene_completed_audit.md").write_text("\n".join(lines)+"\n")
    print(json.dumps({k:v for k,v in summary.items() if k not in ("partition","checks")}),flush=True)
if __name__=="__main__":
    main()
