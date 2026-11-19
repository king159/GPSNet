"""Re-evaluate existing checkpoints with sparse KNN and probe gene-ID reliance.

The ID-permutation experiment permutes both learned identity tables using one
global vocabulary bijection. Routing and output order stay in the true gene
space. This is equivalent to renaming input genes and inverse-renaming outputs,
preserving every per-gene RNA cloud. It differs from shuffling IDs across RNA
positions (the existing spatial control) and from permuting only gene queries.
"""

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch

from src.rebuttal.data import VOCAB, RebuttalDataset
from src.rebuttal.metrics import score
from src.rebuttal.runner import atomic_json, build_model, predict, save_predictions, seed_all


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', choices=VOCAB, required=True)
    parser.add_argument('--seed', type=int, required=True)
    parser.add_argument('--permutation-seeds', type=int, nargs='+', default=[1201, 1202, 1203])
    args = parser.parse_args()
    if not os.getenv('SLURM_JOB_ID') or not torch.cuda.is_available():
        raise RuntimeError('Run on an allocated compute GPU')
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = True
    seed_all(args.seed)
    source = Path(f'outputs/rebuttal/runs/{args.dataset}/gpsnet/seed{args.seed}')
    output = Path(f'outputs/rebuttal/sparse_knn/validation/{args.dataset}/seed{args.seed}')
    output.mkdir(parents=True, exist_ok=True)
    model, config = build_model(args.dataset, 'gpsnet', args.seed)
    model.cross_attention_backend = 'dense'  # Preserve this encoder-only comparison.
    model.load_state_dict(torch.load(source / 'best.pt', map_location='cpu', weights_only=True))
    model.cuda().eval()
    thresholds = np.asarray(json.loads((source / 'thresholds.json').read_text())['thresholds'])
    original = np.load(source / 'test_predictions.npz')
    protocol = {
        'dataset': args.dataset, 'model_seed': args.seed,
        'source_checkpoint': str(source / 'best.pt'),
        'source_checkpoint_sha256': hashlib.sha256((source / 'best.pt').read_bytes()).hexdigest(),
        'source_selection': json.loads((source / 'best.json').read_text()),
        'thresholds': thresholds.tolist(), 'thresholds_refitted': False,
        'sparse_validation': 'same trained weights and test inputs; only encoder KNN implementation changes',
        'id_permutation': 'same global bijection applied to RNA embedding and query tables; geometry, per-gene clouds, routing and aligned targets unchanged',
        'id_permutation_backend': 'dense reference, to isolate identity perturbation from kernel changes',
        'permutation_seeds': args.permutation_seeds, 'retraining': False,
        'claim_scope': 'post-training sensitivity to learned gene identities; not biological intervention labels',
        'node': os.uname().nodename, 'job': os.environ['SLURM_JOB_ID'],
        'gpu': torch.cuda.get_device_name(), 'torch': torch.__version__,
        'source_sha256': {name: hashlib.sha256(Path(name).read_bytes()).hexdigest() for name in
                          ['src/models/gpsnet.py', 'src/models/knn_attention.py', __file__]},
    }
    atomic_json(output / 'protocol.json', protocol)
    data = RebuttalDataset(args.dataset, 'test', 'gpsnet')
    batch_size = 16 if args.dataset == 'Lung' else 1
    started = time.time()
    model.knn_backend = 'sparse'
    pred = predict(model, data, 'gpsnet', batch_size)
    for name in ('y', 'cell_index', 'gene_index'):
        if not np.array_equal(pred[name], original[name]):
            raise RuntimeError('Evaluation pairs differ: ' + name)
    difference = np.abs(pred['probability'] - original['probability'])
    result = {
        'dataset': args.dataset, 'seed': args.seed,
        'original': score(original['y'], original['probability'], thresholds),
        'sparse': score(pred['y'], pred['probability'], thresholds),
        'probability_absolute_difference': {
            'max': float(difference.max()), 'mean': float(difference.mean()),
            'p99': float(np.quantile(difference, .99)),
        },
        'binary_prediction_disagreement': float(np.mean(
            (pred['probability'] >= thresholds) != (original['probability'] >= thresholds))),
        'sparse_seconds': time.time() - started,
    }
    save_predictions(output / 'sparse_test_predictions.npz', pred)
    atomic_json(output / 'sparse_result.json', result)
    print(json.dumps(result), flush=True)
    del pred, difference
    original.close()

    model.knn_backend = 'dense'
    embeddings = model.rna_gene_encoder.weight.detach().clone()
    queries = model.gene_queries.weight.detach().clone()
    draws = []
    for seed in args.permutation_seeds:
        permutation = torch.randperm(VOCAB[args.dataset], generator=torch.Generator().manual_seed(seed)).cuda()
        # Padding row remains unchanged. The permutation never uses labels.
        with torch.no_grad():
            model.rna_gene_encoder.weight[:VOCAB[args.dataset]].copy_(embeddings[permutation])
            model.gene_queries.weight.copy_(queries[permutation])
        started = time.time()
        pred = predict(model, data, 'gpsnet', batch_size)
        save_predictions(output / f'id_permutation_{seed}.npz', pred)
        row = {
            'permutation_seed': seed,
            'permutation': permutation.cpu().tolist(),
            'test': score(pred['y'], pred['probability'], thresholds),
            'test_bce': pred['bce'], 'seconds': time.time() - started,
        }
        draws.append(row)
        atomic_json(output / 'id_permutations.json', draws)
        print(json.dumps({k: v for k, v in row.items() if k != 'permutation'}), flush=True)
    atomic_json(output / 'complete.json', dict(complete=True, **result, id_permutations=draws))


if __name__ == '__main__':
    main()
