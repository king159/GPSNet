"""Verify and summarize the final grouped cross-attention follow-up."""

import csv
import hashlib
import json
from pathlib import Path
import shutil


def main():
    root = Path('outputs/rebuttal/grouped_cross_attention')
    largest = root / 'final_largest_cell'
    typical = root / 'final_typical_cells'
    assert json.loads((largest / 'complete.json').read_text())['complete']
    assert json.loads((typical / 'complete.json').read_text())['complete']
    protocol = json.loads((largest / 'protocol.json').read_text())
    protocols = [protocol, json.loads((typical / 'protocol.json').read_text())]
    rows = {}
    for r in json.loads((largest / 'measurements.json').read_text()):
        assert r['status'] == 'complete'
        rows[r['case']] = dict(
            encoder=r['mode'], decoder=r['resolved_cross_backend'],
            forward_ms=r['inference']['full_model_ms']['median'],
            encoder_ms=r['inference']['encoder_ms']['median'],
            decoder_ms=r['inference']['decoder_ms']['median'],
            inference_peak_gb=r['inference']['peak_allocated_bytes']/1e9,
            training_step_ms=r['training']['step_ms']['median'],
            training_peak_gb=r['training']['peak_allocated_bytes']/1e9,
            cached_input_ms=r['cached_input_ms']['median'],
            online_knn_ms=r['online_knn_ms']['median'])
    comparisons = {}
    for name, before, after in (
        ('grouped_decoder_with_sparse_encoder', 'sparse_dense', 'sparse_auto'),
        ('sparse_encoder_with_grouped_decoder', 'full_auto', 'sparse_auto'),
        ('both_changes_vs_original_full', 'full_dense', 'sparse_auto')):
        old, new = rows[before], rows[after]
        comparisons[name] = {key + '_speedup': old[key]/new[key]
                            for key in ('forward_ms', 'training_step_ms', 'cached_input_ms')}
        comparisons[name]['inference_memory_reduction_percent'] = 100*(1-new['inference_peak_gb']/old['inference_peak_gb'])
    validation = {}
    for dataset in ('NIH3T3', 'U2OS', 'Lung'):
        path = root / 'validation_final' / dataset / 'seed42'
        r = json.loads((path / 'complete.json').read_text())
        assert r['complete']
        p = json.loads((path / 'protocol.json').read_text())
        assert not p['thresholds_refitted'] and not p['retraining']
        assert hashlib.sha256(Path(p['checkpoint']).read_bytes()).hexdigest() == p['checkpoint_sha256']
        protocols.append(p)
        validation[dataset] = dict(seed=42, pairs=r['evaluated_pairs'],
            previous_f1_percent=100*r['reference']['macro_f1'],
            optimized_f1_percent=100*r['optimized']['macro_f1'],
            f1_change_pp=100*(r['optimized']['macro_f1']-r['reference']['macro_f1']),
            probability_difference=r['probability_difference'], binary_disagreement=r['binary_disagreement'])
    snapshots = {}
    for p in protocols:
        for name, digest in p['source_sha256'].items():
            assert hashlib.sha256(Path(name).read_bytes()).hexdigest() == digest, name
            snapshots[name] = digest
    for name in ('tests/test_gene_cross_attention.py', 'tests/test_knn_attention.py', __file__):
        path = Path(name)
        if path.is_absolute():
            path = path.relative_to(Path.cwd())
        snapshots[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
    for name in snapshots:
        target = root / 'source_snapshot' / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(name, target)
    assert 'Ran 14 tests' in (root / 'tests_final.log').read_text()
    result = dict(complete=True, cell=protocol['cell'], gpu=protocol['gpu'], benchmark_job=protocol['job'],
        tests_passed=14, checkpoint_evaluations=3, training_fits=0, rows=rows, comparisons=comparisons,
        typical_cells=json.loads((typical / 'measurements.json').read_text()),
        validation=validation, source_sha256=snapshots,
        limitations='One seed per dataset for numerical regression; no new predictive comparison. Timings use warmed kernels and cached graphs; online CPU KNN remains costly. No model-wide O(L) complexity claim.')
    (root / 'summary.json').write_text(json.dumps(result, indent=2))
    with (root / 'largest_cell.csv').open('w') as handle:
        writer = csv.DictWriter(handle, fieldnames=['case', *next(iter(rows.values())).keys()])
        writer.writeheader()
        for case, row in rows.items():
            writer.writerow(dict(case=case, **row))
    print(json.dumps({k: result[k] for k in ('complete', 'benchmark_job', 'comparisons', 'validation')}, indent=2))


if __name__ == '__main__':
    main()
