import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

MODULE_DIR = Path(__file__).resolve().parents[1] / 'molecule-fg-data'
if str(MODULE_DIR) not in sys.path:
    sys.path.insert(0, str(MODULE_DIR))

import build_probe_set as probe  # noqa: E402

MODELS = ['Small', 'Large']
# FGs per pattern: pattern i of cluster 0 has hydroxy, odd patterns also ether; cluster 1 has amine;
# cluster 2 has amine and ether
FGS = {0: 'hydroxy', 1: 'hydroxy;ether', 2: 'hydroxy', 3: 'hydroxy;ether', 4: 'hydroxy', 5: 'hydroxy;ether',
       6: 'amine', 7: 'amine', 8: 'amine', 9: 'amine;ether'}


def write_inputs(out: Path):
    """3 clusters: cluster 0 has 60 molecules over 6 patterns, cluster 1 30 over 3, cluster 2 10 over 1.
    In every pattern, molecule 0 is test in the pattern split and molecule 1 in the cluster split, so
    8 of each 10 are train-side in both. Small is right (0.1) on cluster 0 only, Large on 1 and 2."""
    rows, pattern = [], 0
    cid = 1000
    for cluster, (n_patterns, per_pattern) in enumerate([(6, 10), (3, 10), (1, 10)]):
        for _ in range(n_patterns):
            for k in range(per_pattern):
                rows.append({'cid': str(cid), 'smiles': f'C{cid}', 'status': 'clustered',
                             'pattern_index': pattern, 'fgs': FGS[pattern], 'primary_cluster': cluster,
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
           '--types-out', str(out / 'fingerprint_types.csv'),
           '--summary-out', str(out / 'probe_set_summary.csv'), '--chunksize', '7', *extra]
    subprocess.run(cmd, check=True)
    return (pd.read_csv(out / 'probe_set.csv', dtype={'cid': str}),
            pd.read_csv(out / 'model_probe_fingerprint.csv'),
            pd.read_csv(out / 'fingerprint_types.csv'),
            pd.read_csv(out / 'probe_set_summary.csv'))


def train_only(probes, lineage):
    merged = probes.merge(lineage[['cid', 'split_pattern', 'split_cluster']], on='cid')
    return (merged['split_pattern'] == 'train').all() and (merged['split_cluster'] == 'train').all()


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


def test_by_cluster_one_value_per_cluster(tmp_path):
    lineage = write_inputs(tmp_path)
    probes, fp, types, summary = run(tmp_path, '--per-type', '3', '--seed', '3')

    # 3 probes per cluster; cluster 2 has one pattern, so its 3 probes share it
    assert probes.groupby('primary_cluster').size().tolist() == [3, 3, 3]
    assert probes[probes['primary_cluster'] < 2]['pattern_index'].is_unique
    assert train_only(probes, lineage)

    assert list(fp.columns) == ['model_name', 'cluster_0', 'cluster_1', 'cluster_2', 'mean_error', 'compute_cost']
    assert types['probes'].tolist() == [3, 3, 3]
    assert types['train_molecules'].tolist() == [48, 24, 8]
    f = fp.set_index('model_name')
    assert f.loc['Small', ['cluster_0', 'cluster_1', 'cluster_2']].tolist() == pytest.approx([0.1, 0.9, 0.9])
    assert f.loc['Large', ['cluster_0', 'cluster_1', 'cluster_2']].tolist() == pytest.approx([0.9, 0.1, 0.1])
    assert f['compute_cost'].tolist() == [0.2, 0.9]
    # mean over train-side molecules only: Small is right on cluster 0's 48 of 80
    assert abs(f.at['Small', 'mean_error'] - (48 * 0.1 + 32 * 0.9) / 80) < 1e-9
    s = summary.set_index('model_name')
    assert s.at['Small', 'types_where_best'] == 1 and s.at['Large', 'types_where_best'] == 2


def test_average_over_all_is_exact(tmp_path):
    write_inputs(tmp_path)
    _, fp, _, _ = run(tmp_path, '--average-over', 'all')
    f = fp.set_index('model_name')
    assert f.loc['Small', ['cluster_0', 'cluster_1', 'cluster_2']].tolist() == pytest.approx([0.1, 0.9, 0.9])


def test_by_fg_mean_over_probes_with_the_group(tmp_path):
    write_inputs(tmp_path)
    probes, fp, types, _ = run(tmp_path, '--by', 'fg', '--per-type', '1', '--min-fg-probes', '4', '--seed', '1')

    # every group has >= 4 train molecules, so the top-up gives each at least 4 probes
    have = {fg: probes['fgs'].str.split(';').apply(lambda f, g=fg: g in f).sum() for fg in ('hydroxy', 'ether', 'amine')}
    assert all(n >= 4 for n in have.values())
    assert set(types['type']) == {'hydroxy', 'ether', 'amine'}
    assert types.set_index('type')['probes'].to_dict() == have
    f = fp.set_index('model_name')
    for fg in ('hydroxy', 'ether', 'amine'):
        sel = probes[probes['fgs'].str.split(';').apply(lambda f, g=fg: g in f)]
        expected = sum(0.1 if c == 0 else 0.9 for c in sel['primary_cluster']) / len(sel)
        assert abs(f.at['Small', f'fg_{fg}'] - expected) < 1e-9


def test_by_molecule_keeps_one_value_per_probe(tmp_path):
    lineage = write_inputs(tmp_path)
    probes, fp, _, _ = run(tmp_path, '--by', 'molecule', '--size', '6', '--seed', '3')
    assert len(probes) == 6 and probes['pattern_index'].is_unique
    assert train_only(probes, lineage)
    assert list(fp.columns[1:-2]) == probes['probe_id'].tolist()
    small = fp.set_index('model_name').loc['Small', probes['probe_id']]
    assert small.tolist() == [0.1 if c == 0 else 0.9 for c in probes['primary_cluster']]


def test_same_seed_same_probes(tmp_path):
    write_inputs(tmp_path)
    a = run(tmp_path, '--seed', '1')[0]
    b = run(tmp_path, '--seed', '1')[0]
    pd.testing.assert_frame_equal(a, b)
