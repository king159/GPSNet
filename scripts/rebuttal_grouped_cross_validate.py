"""Check the grouped decoder against saved dense-decoder test predictions."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch

from src.rebuttal.data import RebuttalDataset, VOCAB
from src.rebuttal.metrics import score
from src.rebuttal.runner import atomic_json, build_model, predict, save_predictions, seed_all


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', choices=VOCAB, required=True)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--cross-backend', choices=('auto', 'grouped', 'dense'), default='auto')
    parser.add_argument('--output-root', default='outputs/rebuttal/grouped_cross_attention/validation_final')
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required.")
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    seed_all(args.seed)
    source = Path(f'outputs/rebuttal/runs/{args.dataset}/gpsnet/seed{args.seed}')
    reference_path = Path(f'outputs/rebuttal/sparse_knn/validation/{args.dataset}/seed{args.seed}/sparse_test_predictions.npz')
    root = Path(args.output_root) / args.dataset / f'seed{args.seed}'
    root.mkdir(parents=True, exist_ok=True)
    thresholds = np.asarray(json.loads((source / 'thresholds.json').read_text())['thresholds'])
    model, cfg = build_model(args.dataset, 'gpsnet', args.seed)
    model.load_state_dict(torch.load(source / 'best.pt', map_location='cpu', weights_only=True))
    model.knn_backend = 'sparse'
    model.cross_attention_backend = args.cross_backend
    model.cuda().eval()
    protocol = dict(dataset=args.dataset, seed=args.seed, checkpoint=str(source / 'best.pt'),
        checkpoint_sha256=hashlib.sha256((source / 'best.pt').read_bytes()).hexdigest(),
        reference_predictions=str(reference_path),
        reference_sha256=hashlib.sha256(reference_path.read_bytes()).hexdigest(),
        gpu=torch.cuda.get_device_name(), node=os.uname().nodename, job=os.getenv('SLURM_JOB_ID'),
        batch_size=16 if args.dataset == 'Lung' else 1, precision='BF16 autocast',
        thresholds=thresholds.tolist(), thresholds_refitted=False, retraining=False,
        cross_attention_backend=args.cross_backend, grouped_min_pairs=model.grouped_cross_attention_min_pairs,
        change='Size-dispatched gene-specific cross-attention and int32 KNN preparation; same checkpoint and test pairs',
        source_sha256={name: hashlib.sha256(Path(name).read_bytes()).hexdigest() for name in (
            'src/models/gpsnet.py', 'src/models/knn_attention.py', 'src/models/gene_cross_attention.py',
            'src/rebuttal/data.py', 'src/rebuttal/runner.py', 'scripts/rebuttal_grouped_cross_validate.py')})
    atomic_json(root / 'protocol.json', protocol)
    start = time.time()
    predictions = predict(model, RebuttalDataset(args.dataset, 'test', 'gpsnet'), 'gpsnet', protocol['batch_size'])
    reference = np.load(reference_path)
    for name in ('y', 'cell_index', 'gene_index'):
        assert np.array_equal(predictions[name], reference[name]), name
    difference = np.abs(predictions['probability'] - reference['probability'])
    result = dict(complete=True, dataset=args.dataset, seed=args.seed,
        reference=score(reference['y'], reference['probability'], thresholds),
        optimized=score(predictions['y'], predictions['probability'], thresholds),
        probability_difference=dict(max=float(difference.max()), mean=float(difference.mean()),
                                    p99=float(np.quantile(difference, .99))),
        binary_disagreement=float(np.mean((predictions['probability'] >= thresholds) != (reference['probability'] >= thresholds))),
        elapsed_seconds=time.time()-start, evaluated_pairs=len(predictions['y']))
    save_predictions(root / 'optimized_test_predictions.npz', predictions)
    atomic_json(root / 'complete.json', result)
    print(json.dumps(result), flush=True)


if __name__ == '__main__':
    main()
