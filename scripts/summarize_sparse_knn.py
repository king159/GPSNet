"""Summarize the completed sparse-kernel and identity-control experiments."""

import csv
import hashlib
import json
import os
import shutil
from pathlib import Path

import numpy as np


ROOT = Path('outputs/rebuttal/sparse_knn')
GENES = (130, 960, 3721)
LENGTHS = (256, 1024, 4096, 8192, 16384, 32768)
MODES = ('sparse', 'dense', 'full')
DATASETS = ('NIH3T3', 'U2OS', 'Lung')
SEEDS = (42, 137, 2026)


def main():
    if not os.getenv('SLURM_JOB_ID'):
        raise RuntimeError('Run analysis on a compute node')
    summary = ROOT / 'summary'
    summary.mkdir(parents=True, exist_ok=True)
    measurements = []
    protocols = []
    for genes in GENES:
        folder = ROOT / 'complexity_with_transfer' / f'G{genes}'
        complete = json.loads((folder / 'complete.json').read_text())
        assert complete == dict(complete=True, cases=18, oom=0)
        rows = json.loads((folder / 'measurements.json').read_text())
        assert {(r['L'], r['mode']) for r in rows} == {(l, m) for l in LENGTHS for m in MODES}
        protocol = json.loads((folder / 'protocol.json').read_text())
        for filename, recorded_hash in protocol['source_sha256'].items():
            assert hashlib.sha256(Path(filename).read_bytes()).hexdigest() == recorded_hash, filename
        protocols.append(protocol)
        for row in rows:
            assert row['status'] == 'complete'
            measurements.append({
                'genes': genes, 'length': row['L'], 'mode': row['mode'],
                'forward_ms': row['inference']['full_model_ms']['median'],
                'encoder_ms': row['inference']['encoder_ms']['median'],
                'decoder_ms': row['inference']['decoder_ms']['median'],
                'training_ms': row['training']['median_ms'],
                'inference_peak_gb': row['inference']['peak_allocated_bytes'] / 1e9,
                'training_peak_gb': row['training']['peak_allocated_bytes'] / 1e9,
                'cached_input_ms': float(np.median(row['cached_input_wall_ms'])),
                'fresh_knn_input_ms': float(np.median(row['end_to_end_wall_ms'])),
                'knn_cpu_ms': row['knn_cpu_ms'],
            })
    with (summary / 'complexity.csv').open('w') as f:
        writer = csv.DictWriter(f, fieldnames=list(measurements[0]))
        writer.writeheader()
        writer.writerows(measurements)

    evaluations = {}
    for dataset in DATASETS:
        rows = [json.loads((ROOT / 'validation' / dataset / f'seed{s}' / 'complete.json').read_text())
                for s in SEEDS]
        assert all(r['complete'] and len(r['id_permutations']) == 3 for r in rows)
        original = [100 * r['original']['macro_f1'] for r in rows]
        sparse = [100 * r['sparse']['macro_f1'] for r in rows]
        permuted = [float(np.mean([100 * d['test']['macro_f1'] for d in r['id_permutations']])) for r in rows]
        stats = lambda v: dict(mean=float(np.mean(v)), sd=float(np.std(v, ddof=1)), by_seed=v)
        evaluations[dataset] = {
            'original_macro_f1_percent': stats(original),
            'sparse_macro_f1_percent': stats(sparse),
            'gene_id_permutation_macro_f1_percent': stats(permuted),
            'maximum_absolute_f1_change_pp': float(np.max(np.abs(np.asarray(sparse) - original))),
            'maximum_probability_difference': max(r['probability_absolute_difference']['max'] for r in rows),
            'maximum_binary_prediction_disagreement': max(r['binary_prediction_disagreement'] for r in rows),
            'pairs_per_seed': rows[0]['original']['n_pairs'],
        }
    results = {
        'complete': True, 'complexity_conditions': len(measurements),
        'sparse_checkpoint_evaluations': 9, 'gene_identity_permutation_evaluations': 27,
        'retraining': False, 'measurements': measurements, 'evaluations': evaluations,
        'protocols': protocols,
        'numerical_tests': {
            'passed': True, 'count': 6,
            'command': '.venv-rebuttal/bin/python -m unittest tests.test_knn_attention -v',
            'coverage': ['CPU float64 forward/backward', 'CUDA FP32/FP16/BF16 forward/backward',
                         'K=256 and head dimension 64', 'empty neighborhoods and padding',
                         'full-attention padding versus dense reference',
                         'strict checkpoint loading and checkpointed whole-model gradients'],
        },
    }
    (summary / 'results.json').write_text(json.dumps(results, indent=2) + '\n')
    snapshot = ROOT / 'source_snapshot'
    for name in ('src/models/gpsnet.py', 'src/models/knn_attention.py', 'tests/test_knn_attention.py',
                 'scripts/rebuttal_complexity.py', 'scripts/rebuttal_sparse_validate.py'):
        target = snapshot / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(name, target)

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(3, 3, figsize=(13, 10), constrained_layout=True)
    styles = {'sparse': ('#0072B2', 'Sparse KNN'), 'dense': ('#999999', 'Dense-mask KNN'),
              'full': ('#D55E00', 'Full attention (SDPA)')}
    for col, genes in enumerate(GENES):
        for row, (key, ylabel) in enumerate([
                ('forward_ms', 'Full-model forward (ms)'),
                ('training_ms', 'Training step (ms)'),
                ('inference_peak_gb', 'Inference peak (GB)')]):
            ax = axes[row, col]
            for mode, (color, label) in styles.items():
                values = sorted([r for r in measurements if r['genes'] == genes and r['mode'] == mode],
                                key=lambda r: r['length'])
                ax.plot([r['length'] for r in values], [r[key] for r in values],
                        marker='o', color=color, label=label, linewidth=1.8, markersize=4)
            ax.set_xscale('log', base=2)
            ax.set_yscale('log')
            ax.set_xticks(LENGTHS, ['256', '1k', '4k', '8k', '16k', '32k'])
            ax.grid(alpha=.25)
            ax.set_xlabel('RNAs per cell (L)')
            if col == 0:
                ax.set_ylabel(ylabel)
            if row == 0:
                ax.set_title(f'G = {genes}')
    axes[0, 0].legend(fontsize=8)
    fig.savefig(summary / 'scaling.pdf')
    fig.savefig(summary / 'scaling.png', dpi=180)
    plt.close(fig)

    lines = [
        '# Sparse KNN implementation and follow-up results', '',
        'All 54 final conditions, nine checkpoint re-evaluations and 27 fixed-model gene-ID permutations completed. '
        'The earlier dense-mask results and model checkpoints are preserved. No model was retrained for this follow-up.', '',
        '## Implementation and numerical agreement', '',
        '- Encoder attention directly gathers the supplied K neighbors in fused Triton kernels; it never constructs an L×L encoder mask. '
        'The same neighbor graph, weights, padding convention, decoder and outputs are retained.',
        '- Attention arithmetic scales with L×K×head dimension at fixed head count. Backward uses a shared CSR incoming-edge graph '
        'and FP32 reductions; graph buffers scale with L×K. Decoder costs and KNN construction remain separate.',
        '- Six numerical tests passed, covering outputs and gradients in FP32/FP16/BF16, CPU FP64, empty/padded rows, '
        'K=256, checkpoint compatibility and whole-model checkpointed backward.',
        '- The original dense-mask backend remains selectable with knn_backend=dense. Default KNN uses sparse. '
        'Full attention omits redundant all-valid masks so optimized SDPA/FlashAttention is eligible.',
        '- Only the existing .venv-rebuttal environment was used; no dependencies were installed. '
        'Triton 3.6.0 and PyTorch 2.10.0+cu128 ran on A100-SXM4-80GB GPUs.', '',
        '| Dataset | Original F1 (%) | Sparse F1 (%) | Maximum per-seed change (pp) |',
        '| --- | --- | --- | --- |',
    ]
    for dataset, r in evaluations.items():
        old, new = r['original_macro_f1_percent'], r['sparse_macro_f1_percent']
        cells = [f"{v['mean']:.4f} ± {v['sd']:.4f}" for v in (old, new)]
        best = int(new['mean'] > old['mean'])
        cells[best] = '**' + cells[best] + '**'
        lines.append(f"| {dataset} | {cells[0]} | {cells[1]} | {r['maximum_absolute_f1_change_pp']:.4f} |")
    lines += [
        '', 'These are the same nine validation-selected checkpoints with their original thresholds. '
        'Small BF16 rounding differences are measured explicitly; this is not a retraining or an accuracy-improvement claim.', '',
        '## Complete-model scaling', '',
        'Batch 1; width 768; 12 heads; six encoder and six decoder layers; four output classes; BF16; K=256. '
        'G={130,960,3721}, L={256,1024,4096,8192,16384,32768}; three backends, 54 conditions. '
        'Ten inference warmups precede 15 repetitions. Training includes forward, BCE, backward and AdamW, '
        'with activation checkpointing, two warmups and five repetitions. Compilation is outside timed regions.', '',
        'Representative G=960 measurements; bold identifies the lower time within each pair.', '',
        '| L | Sparse / full forward (ms) | Full ÷ sparse | Sparse / full with cached-input transfer (ms) | Sparse / full with online CPU KNN (ms) |',
        '| --- | --- | --- | --- | --- |',
    ]
    paired = lambda a, b: (f'**{a:.2f}** / {b:.2f}' if a <= b else f'{a:.2f} / **{b:.2f}**')
    for length in LENGTHS:
        lookup = {r['mode']: r for r in measurements if r['genes'] == 960 and r['length'] == length}
        sparse, full = lookup['sparse'], lookup['full']
        lines.append(f"| {length} | {paired(sparse['forward_ms'],full['forward_ms'])} | "
                     f"{full['forward_ms']/sparse['forward_ms']:.2f}× | "
                     f"{paired(sparse['cached_input_ms'],full['cached_input_ms'])} | "
                     f"{paired(sparse['fresh_knn_input_ms'],full['fresh_knn_input_ms'])} |")
    lines += [
        '', 'Sparse KNN improves long-sequence forward latency; short sequences need not improve. '
        'On-the-fly single-threaded CPU KNN construction remains costly and reverses the speed advantage in the measured end-to-end path. '
        'Cached-input timing includes CPU-to-GPU transfer but excludes disk I/O. All timings exclude disk I/O. '
        'No universal speedup or memory advantage over optimized full attention is claimed.', '',
        '![Scaling](../outputs/rebuttal/sparse_knn/summary/scaling.png)', '',
        '## Separate gene-ID permutation control', '',
        'A fixed, label-independent vocabulary permutation is applied to both RNA-gene embeddings and gene queries. '
        'The RNA coordinates, each true gene’s cloud, decoder routing, aligned targets and trained weights otherwise remain fixed. '
        'Equivalently, input genes are renamed and output indices are inverse-renamed. '
        'This differs from coordinate shuffling, which redistributes gene IDs among molecule positions and is retrained.', '',
        'These probes use the original dense backend and frozen original validation thresholds, isolating identity reliance '
        'from kernel changes. Three fixed permutations (1201/1202/1203) are evaluated for each of three model seeds. '
        'The table averages permutations within model seed, then reports mean ± sample SD across model seeds.', '',
        '| Dataset | GPSNet F1 (%) | Gene-ID permutation F1 (%) |', '| --- | --- | --- |',
    ]
    for dataset, r in evaluations.items():
        a, b = r['original_macro_f1_percent'], r['gene_id_permutation_macro_f1_percent']
        lines.append(f"| {dataset} | **{a['mean']:.2f} ± {a['sd']:.2f}** | {b['mean']:.2f} ± {b['sd']:.2f} |")
    lines += [
        '', 'The drop indicates dependence on learned gene identities; it does not establish identity invariance. '
        'Together with the existing nonspatial and retrained spatial-shuffle controls, the results support contributions '
        'from both gene identity and spatial arrangement. Permutation is a fixed-model sensitivity probe, '
        'not biological validation and not a new independently trained baseline.', '',
        '## Artifacts', '',
        '- Final timing records: outputs/rebuttal/sparse_knn/complexity_with_transfer/G*/',
        '- Raw re-evaluations and 27 permutation predictions: outputs/rebuttal/sparse_knn/validation/',
        '- Aggregate JSON/CSV and figures: outputs/rebuttal/sparse_knn/summary/',
        '- Exact model/kernel/measurement source snapshot: outputs/rebuttal/sparse_knn/source_snapshot/',
        '- Slurm arrays: 21487 (initial scaling), 21488 (checkpoint/identity probes), 21501 (final scaling with transfer).',
    ]
    Path('docs/kdd27_sparse_knn_results.md').write_text('\n'.join(lines))
    print(json.dumps({'conditions': len(measurements), 'checkpoint_evaluations': 9,
                      'identity_permutations': 27, 'evaluations': evaluations}, indent=2))


if __name__ == '__main__':
    main()
