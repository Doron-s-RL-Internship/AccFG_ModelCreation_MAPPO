import subprocess
import sys
from pathlib import Path

import pandas as pd

MODULE_DIR = Path(__file__).resolve().parents[1] / 'molecule-fg-data'
if str(MODULE_DIR) not in sys.path:
    sys.path.insert(0, str(MODULE_DIR))

import build_probe_set as probe  # noqa: E402

MODELS = ['Small', 'Large']


def write_inputs(out: Path):
    """3 clusters: cluster 0 has 60 molecules over 6 patterns, cluster 1 30 over 3, cluster 2 10 over 1.
    Every fifth molecule is on the test side of one split or the other."""
    rows, pattern = [], 0
    cid = 1000
    for cluster, (n_patterns, per_pattern) in enumerate([(6, 10), (3, 10), (1, 10)]):
        for _ in range(n_patterns):
            for k in range(per_pattern):
                rows.append({'cid': str(cid), 'smiles': f'C{cid}', 'status': 'clustered',
                             'pattern_index': pattern, 'primary_cluster': cluster,
                             'split_pattern': 'test' if k == 0 else 'train',
                             'split_cluster': 'test' if k == 1 else 'train'})
                cid += 1
            pattern += 1
    rows.append({'cid': '9999', 'smiles': '[Na+].[Cl-]', 'status': 'rejected_salt_or_mixture'})
    lineage = pd.DataFrame(rows)
    lineage['split'] = lineage['split_pattern']
    lineage.to_csv(out / 'molecule_lineage.csv', index=False)

    err = []
    for r in lineage[lineage['status'] == 'clustered'].itertuples():
        for m in MODELS:
            in_domain = (m == 'Small') == (r.primary_cluster == 0)
            err.append({'cid': r.cid, 'pattern_index': r.pattern_index, 'model_name': m,
                        'domain_flag': 'in' if in_domain else 'out',
                        'sampled_error': 0.1 if in_domain else 0.9})
    pd.DataFrame(err).to_csv(out / 'molecule_model_error_table.csv', index=False)
    pd.DataFrame({'model_name': MODELS, 'compute_cost': [0.2, 0.9]}).to_csv(out / 'model_specs.csv', index=False)
    return lineage


def run(out: Path, *extra):
    cmd = [sys.executable, str(MODULE_DIR / 'build_probe_set.py'),
           '--lineage', str(out / 'molecule_lineage.csv'),
           '--error-table', str(out / 'molecule_model_error_table.csv'),
           '--model-specs', str(out / 'model_specs.csv'),
           '--probe-out', str(out / 'probe_set.csv'),
           '--fingerprint-out', str(out / 'model_probe_fingerprint.csv'),
           '--summary-out', str(out / 'probe_set_summary.csv'), '--chunksize', '7', *extra]
    subprocess.run(cmd, check=True)
    return (pd.read_csv(out / 'probe_set.csv', dtype={'cid': str}),
            pd.read_csv(out / 'model_probe_fingerprint.csv'),
            pd.read_csv(out / 'probe_set_summary.csv'))


def test_allocate_is_proportional_and_capped():
    counts = pd.Series({0: 60, 1: 30, 2: 10})
    caps = pd.Series({0: 6, 1: 3, 2: 1})
    alloc = probe.allocate(counts, 6, caps)
    assert alloc.sum() == 6
    assert (alloc >= 1).all()            # size >= clusters: every cluster gets one
    assert (alloc <= caps).all()
    assert alloc[0] >= alloc[1] >= alloc[2]
    assert probe.allocate(counts, 50, caps).sum() == caps.sum()   # capped by distinct patterns
    assert probe.allocate(counts, 2, caps).tolist() == [1, 1, 0]  # fewer probes than clusters


def test_probes_are_train_only_distinct_patterns_and_fingerprint_is_errors(tmp_path):
    lineage = write_inputs(tmp_path)
    probes, fp, summary = run(tmp_path, '--size', '6', '--seed', '3')

    assert len(probes) == 6
    assert probes['pattern_index'].is_unique
    assert set(probes['primary_cluster']) == {0, 1, 2}
    merged = probes.merge(lineage, on='cid')
    assert (merged['split_pattern'] == 'train').all() and (merged['split_cluster'] == 'train').all()

    assert fp['model_name'].tolist() == MODELS
    assert list(fp.columns[1:-2]) == probes['probe_id'].tolist()
    assert list(fp.columns[-2:]) == ['mean_error', 'compute_cost']
    assert fp['compute_cost'].tolist() == [0.2, 0.9]
    # mean over train-side molecules only: Small is right (0.1) on cluster 0's 48 of 80
    assert abs(fp.set_index('model_name').at['Small', 'mean_error'] - (48 * 0.1 + 32 * 0.9) / 80) < 1e-9
    small = fp.set_index('model_name').loc['Small', probes['probe_id']]
    expected = [0.1 if c == 0 else 0.9 for c in probes['primary_cluster']]
    assert small.tolist() == expected
    assert summary.set_index('model_name').loc['Small', 'probes_in_domain'] == (probes['primary_cluster'] == 0).sum()


def test_same_seed_same_probes(tmp_path):
    write_inputs(tmp_path)
    a, _, _ = run(tmp_path, '--size', '5', '--seed', '1')
    b, _, _ = run(tmp_path, '--size', '5', '--seed', '1')
    pd.testing.assert_frame_equal(a, b)
