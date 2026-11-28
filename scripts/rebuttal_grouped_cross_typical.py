"""Check whole-model decoder latency on real cells near each test median size."""

import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch

from scripts.rebuttal_complexity import Regions
from src.rebuttal.data import RebuttalDataset
from src.rebuttal.runner import atomic_json, build_model, seed_all, to_device


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', default='outputs/rebuttal/grouped_cross_attention/typical_cells')
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required.")
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    root = Path(args.output)
    root.mkdir(parents=True, exist_ok=True)
    protocol = dict(job=os.getenv('SLURM_JOB_ID'), node=os.uname().nodename,
        gpu=torch.cuda.get_device_name(), warmups=10, repetitions=30,
        encoder='sparse KNN', precision='BF16',
        selection='Test cells closest to the test median RNA count, with input size as the only selection criterion',
        timing='Synchronized CUDA events, full model with GPU-resident inputs; grouping included, CPU KNN excluded',
        source_sha256={name: hashlib.sha256(Path(name).read_bytes()).hexdigest() for name in (
            'src/models/gpsnet.py', 'src/models/knn_attention.py', 'src/models/gene_cross_attention.py',
            'src/rebuttal/data.py', 'scripts/rebuttal_grouped_cross_typical.py')})
    atomic_json(root / 'protocol.json', protocol)
    results = []
    for dataset, batch_size in (('NIH3T3', 1), ('U2OS', 1), ('Lung', 1), ('Lung', 16)):
        seed_all(42)
        data = RebuttalDataset(dataset, 'test', 'gpsnet')
        lengths = data.counts.sum(axis=1, dtype=np.int64)
        indices = np.argsort(np.abs(lengths - np.median(lengths)), kind='stable')[:batch_size]
        cpu = data.collate_fn([data[int(i)] for i in indices])
        batch = to_device(cpu)
        model, _ = build_model(dataset, 'gpsnet', 42)
        checkpoint = Path(f'outputs/rebuttal/runs/{dataset}/gpsnet/seed42/best.pt')
        model.load_state_dict(torch.load(checkpoint, map_location='cpu', weights_only=True))
        model.cuda().eval()
        for backend in ('dense', 'auto'):
            model.cross_attention_backend = backend

            @torch.inference_mode()
            def forward():
                with torch.autocast('cuda', dtype=torch.bfloat16):
                    return model(batch['coords'], batch['genes'], batch['mask'], batch['knn'])

            for _ in range(10):
                forward()
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            regions = Regions(model)
            timings = []
            for _ in range(30):
                start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                start.record()
                forward()
                end.record()
                torch.cuda.synchronize()
                timings.append(dict(full_ms=start.elapsed_time(end), **regions.times()))
            regions.close()
            row = dict(dataset=dataset, batch_size=batch_size, cross_backend=backend,
                resolved_cross_backend='grouped' if model._use_grouped_cross_attention(batch['coords']) else 'dense',
                cell_ids=[data.meta['cell_ids'][int(i)] for i in indices],
                lengths=[int(lengths[i]) for i in indices], gene_vocabulary=data.vocab,
                medians={key:float(np.median([r[key] for r in timings])) for key in timings[0]},
                inference_peak_gb=torch.cuda.max_memory_allocated()/1e9, raw=timings)
            results.append(row)
            atomic_json(root / 'measurements.json', results)
            print(json.dumps({k:v for k,v in row.items() if k!='raw'}), flush=True)
        model = batch = None
        gc.collect()
        torch.cuda.empty_cache()
    atomic_json(root / 'complete.json', dict(complete=True, cases=len(results)))


if __name__ == '__main__':
    main()
