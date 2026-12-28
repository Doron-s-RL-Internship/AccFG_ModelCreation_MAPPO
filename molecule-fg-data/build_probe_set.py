"""After stage 6: a fixed probe set of molecules and every model's fingerprint on it.

A model's fingerprint is its error on each probe molecule, in a fixed probe order. It is what
benchmarking a new model on a small reference set would give, and it describes the model in
molecule space: which kinds of molecules it is good at, not only how good it is on average.
The routing agent can use it as the model's description (instead of avg_error_in, parameters or
coverage), so a model it never trained with can still be routed by molecule.

Probe molecules
  - only clustered molecules on the train side of BOTH held-out splits (split_pattern and
    split_cluster) by default, so no probe is ever a test molecule (--from-split)
  - spread over the primary clusters in proportion to their molecules (largest remainder);
    when --size is at least the number of clusters every cluster gets at least one
  - inside a cluster, distinct FG patterns drawn by molecule count (no two probes share a
    pattern, since molecules of one pattern have almost the same errors), then one molecule
    of each drawn pattern
  - the same inputs and --seed always give the same probe set

Fingerprint
  - the model's sampled_error on each probe from molecule_model_error_table.csv, for every model
    in the table, so it works for models added later (rerun after stage 6)
  - --noise adds Gaussian measurement noise (in error units) to each value; 0 by default
  - only errors: no domain flags, clusters or coverage, which a real benchmark wouldn't give
  - after the probe columns, two values the probes don't carry (or carry only roughly):
      mean_error    the model's mean error over every train-side molecule (what a full
                    benchmark gives; the mean of the probes alone is a noisy estimate of it)
      compute_cost  per molecule, from model_specs.csv (also the model's processing time per
                    molecule in the simulator); the error table has no cost at all

Inputs (csv_outputs/):
  molecule_lineage.csv (or .parquet)      cid, status, pattern_index, primary_cluster, splits
  molecule_model_error_table.csv          cid, model_name, sampled_error   (streamed)
  model_specs.csv                         model_name, compute_cost

Outputs (csv_outputs/):
  probe_set.csv                    probe_id, cid, pattern_index, primary_cluster, smiles
  model_probe_fingerprint.csv      model_name, one column per probe_id (p000, p001, ...),
                                   then mean_error and compute_cost
  probe_set_summary.csv            per model: mean error on the probes vs on every train
                                   molecule, and how many probes are in its domain (a check
                                   that the probes show where each model is good)

    python3 molecule-fg-data/build_probe_set.py
    python3 molecule-fg-data/build_probe_set.py --size 200 --seed 1
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
OUTPUT_DIR = ROOT / 'molecule-fg-data' / 'csv_outputs'

SPLIT_CHOICES = ('both', 'pattern', 'cluster', 'none')


def read_lineage(path: Path) -> pd.DataFrame:
    cols = ['cid', 'smiles', 'status', 'pattern_index', 'primary_cluster',
            'split', 'split_pattern', 'split_cluster']
    if path.suffix == '.parquet':
        df = pd.read_parquet(path)
        df = df[[c for c in cols if c in df.columns]]
    else:
        df = pd.read_csv(path, usecols=lambda c: c in cols, dtype={'cid': str})
    df['cid'] = df['cid'].astype(str)
    return df


def candidates(lineage: pd.DataFrame, from_split: str) -> pd.DataFrame:
    """Clustered molecules allowed as probes."""
    df = lineage[lineage['status'] == 'clustered'].copy()
    if from_split != 'none':
        wanted = {'both': ['split_pattern', 'split_cluster'],
                  'pattern': ['split_pattern'], 'cluster': ['split_cluster']}[from_split]
        # an older lineage table has only `split` (the one chosen with --split-by)
        present = [c for c in wanted if c in df.columns] or (['split'] if 'split' in df.columns else [])
        if not present:
            raise SystemExit('the lineage table has no split column; rerun molecule_lineage.py, '
                             'or pass --from-split none')
        missing = sorted(set(wanted) - set(present))
        if missing:
            print(f'warning: lineage table has no {", ".join(missing)}; using {", ".join(present)} only',
                  file=sys.stderr)
        for c in present:
            df = df[df[c] == 'train']
    df = df.dropna(subset=['pattern_index', 'primary_cluster'])
    df['pattern_index'] = df['pattern_index'].astype(int)
    df['primary_cluster'] = df['primary_cluster'].astype(int)
    return df


def allocate(counts: pd.Series, size: int, caps: pd.Series) -> pd.Series:
    """Probes per cluster: proportional to molecule counts (largest remainder), at least one each
    when size allows, never more than the cluster's distinct patterns (caps)."""
    size = min(size, int(caps.sum()))
    alloc = pd.Series(1 if size >= len(counts) else 0, index=counts.index, dtype=int)
    remaining = size - int(alloc.sum())
    while remaining > 0:
        room = caps - alloc
        open_ = room[room > 0].index
        # share the remaining probes over the clusters with room; floors never overshoot
        target = counts[open_] / counts[open_].sum() * remaining
        add = np.minimum(np.floor(target).astype(int), room[open_])
        left = remaining - int(add.sum())
        if left > 0:  # largest remainders first, among clusters that still have room
            frac = (target - np.floor(target))[room[open_] > add]
            for c in frac.sort_values(ascending=False, kind='stable').index[:left]:
                add[c] += 1
        alloc[add.index] += add
        remaining = size - int(alloc.sum())
    return alloc


def choose_probes(cand: pd.DataFrame, size: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    per_pattern = (cand.groupby(['primary_cluster', 'pattern_index']).size()
                   .rename('n').reset_index())
    counts = cand.groupby('primary_cluster').size()
    caps = per_pattern.groupby('primary_cluster').size().reindex(counts.index)
    alloc = allocate(counts, size, caps)

    rows = []
    for cluster, k in alloc.items():
        if k <= 0:
            continue
        pats = per_pattern[per_pattern['primary_cluster'] == cluster].sort_values('pattern_index')
        p = pats['n'].to_numpy(dtype=float)
        chosen = rng.choice(pats['pattern_index'].to_numpy(), size=int(k), replace=False, p=p / p.sum())
        for pattern in sorted(chosen):
            mols = cand[cand['pattern_index'] == pattern].sort_values('cid')
            pick = mols.iloc[int(rng.integers(len(mols)))]
            rows.append({'cid': pick['cid'], 'pattern_index': int(pattern),
                         'primary_cluster': int(cluster), 'smiles': pick.get('smiles', '')})
    probes = pd.DataFrame(rows, columns=['cid', 'pattern_index', 'primary_cluster', 'smiles'])
    probes = probes.sort_values(['primary_cluster', 'pattern_index'], kind='stable').reset_index(drop=True)
    width = max(3, len(str(max(len(probes) - 1, 0))))
    probes.insert(0, 'probe_id', [f'p{i:0{width}d}' for i in range(len(probes))])
    return probes


def stream_errors(path: Path, probe_cids: set[str], train_cids: set[str] | None, chunksize: int):
    """Probe rows of the error table, and each model's (sum, count) of errors on train molecules
    and its in-domain probe count."""
    probe_rows, totals = [], {}
    usecols = ['cid', 'model_name', 'domain_flag', 'sampled_error']
    for chunk in pd.read_csv(path, usecols=usecols, dtype={'cid': str}, chunksize=chunksize):
        hit = chunk[chunk['cid'].isin(probe_cids)]
        if not hit.empty:
            probe_rows.append(hit)
        base = chunk if train_cids is None else chunk[chunk['cid'].isin(train_cids)]
        g = base.groupby('model_name', sort=False)['sampled_error'].agg(['sum', 'count'])
        for m, r in g.iterrows():
            s = totals.setdefault(m, [0.0, 0])
            s[0] += float(r['sum'])
            s[1] += int(r['count'])
    probe = pd.concat(probe_rows, ignore_index=True) if probe_rows else pd.DataFrame(columns=usecols)
    return probe, totals


def model_costs(path: Path, models: list[str]) -> list[float]:
    """compute_cost of every model, in `models` order."""
    if not path.exists():
        raise SystemExit(f'{path} not found (pass --model-specs)')
    specs = pd.read_csv(path)
    if 'compute_cost' not in specs.columns:
        raise SystemExit(f'{path} has no compute_cost column')
    cost = dict(zip(specs['model_name'].astype(str).str.strip(), pd.to_numeric(specs['compute_cost'], errors='coerce')))
    missing = [m for m in models if pd.isna(cost.get(m))]
    if missing:
        raise SystemExit(f'no compute_cost in {path} for {missing}')
    return [float(cost[m]) for m in models]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--lineage', default=None,
                   help='molecule_lineage.csv or .parquet (default: csv_outputs/molecule_lineage.parquet if it '
                        'exists, else .csv)')
    p.add_argument('--error-table', default=str(OUTPUT_DIR / 'molecule_model_error_table.csv'))
    p.add_argument('--model-specs', default=str(OUTPUT_DIR / 'model_specs.csv'),
                   help='model file with compute_cost per model (default: csv_outputs/model_specs.csv)')
    p.add_argument('--size', type=int, default=100, help='number of probe molecules (default 100)')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--from-split', choices=SPLIT_CHOICES, default='both',
                   help='draw probes only from the train side of both splits (default), one split, or any '
                        'clustered molecule (none)')
    p.add_argument('--noise', type=float, default=0.0,
                   help='std of Gaussian measurement noise added to each fingerprint value (default 0)')
    p.add_argument('--min-in-domain', type=int, default=3,
                   help='warn when a model has fewer in-domain probes than this (default 3)')
    p.add_argument('--chunksize', type=int, default=500_000)
    p.add_argument('--probe-out', default=str(OUTPUT_DIR / 'probe_set.csv'))
    p.add_argument('--fingerprint-out', default=str(OUTPUT_DIR / 'model_probe_fingerprint.csv'))
    p.add_argument('--summary-out', default=str(OUTPUT_DIR / 'probe_set_summary.csv'))
    args = p.parse_args()

    if args.lineage:
        lineage_path = Path(args.lineage)
    else:
        lineage_path = OUTPUT_DIR / 'molecule_lineage.parquet'
        if not lineage_path.exists():
            lineage_path = OUTPUT_DIR / 'molecule_lineage.csv'
    lineage = read_lineage(lineage_path)
    cand = candidates(lineage, args.from_split)
    if cand.empty:
        raise SystemExit(f'no candidate probe molecules in {lineage_path} (--from-split {args.from_split})')
    probes = choose_probes(cand, args.size, args.seed)
    n_clusters = cand['primary_cluster'].nunique()
    covered = probes['primary_cluster'].nunique()
    print(f'{len(probes)} probes from {len(cand):,} candidate molecules; {covered} of {n_clusters} clusters '
          f'have a probe')
    if len(probes) < args.size:
        print(f'warning: asked for {args.size} probes, only {len(probes)} distinct patterns available',
              file=sys.stderr)

    train_cids = set(cand['cid']) if args.from_split != 'none' else None
    probe_rows, totals = stream_errors(Path(args.error_table), set(probes['cid']), train_cids, args.chunksize)
    if probe_rows.empty:
        raise SystemExit(f'none of the probe molecules are in {args.error_table}; is it from the same run?')
    models = list(dict.fromkeys(probe_rows['model_name']))
    wide = (probe_rows.pivot_table(index='model_name', columns='cid', values='sampled_error', aggfunc='first')
            .reindex(index=models, columns=probes['cid']))
    missing = wide.isna()
    if missing.any().any():
        bad = [(m, c) for m in models for c in probes['cid'] if missing.at[m, c]][:5]
        raise SystemExit(f'{int(missing.values.sum())} (model, probe) errors missing from {args.error_table}, '
                         f'e.g. {bad}')
    values = wide.to_numpy(dtype=float)
    if args.noise > 0:
        values = values + np.random.default_rng([args.seed, 1]).normal(0.0, args.noise, values.shape)
    fingerprint = pd.DataFrame(values, columns=probes['probe_id'].tolist())
    fingerprint.insert(0, 'model_name', models)
    mean_error = [totals[m][0] / totals[m][1] if totals.get(m, [0, 0])[1] else np.nan for m in models]
    fingerprint['mean_error'] = mean_error
    fingerprint['compute_cost'] = model_costs(Path(args.model_specs), models)

    in_domain = (probe_rows[probe_rows['domain_flag'] == 'in'].groupby('model_name').size()
                 .reindex(models, fill_value=0))
    summary = pd.DataFrame({
        'model_name': models,
        'probe_mean_error': values.mean(axis=1),
        'train_mean_error': mean_error,
        'probes_in_domain': in_domain.to_numpy(),
        'probes': len(probes),
    })
    for path in (args.probe_out, args.fingerprint_out, args.summary_out):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
    probes.to_csv(args.probe_out, index=False)
    fingerprint.to_csv(args.fingerprint_out, index=False)
    summary.to_csv(args.summary_out, index=False)

    print(f'{"model":<24} {"probe mean":>10} {"train mean":>10} {"in-domain probes":>17}')
    for r in summary.itertuples(index=False):
        print(f'{r.model_name:<24} {r.probe_mean_error:>10.3f} {r.train_mean_error:>10.3f} {r.probes_in_domain:>17}')
    few = summary[summary['probes_in_domain'] < args.min_in_domain]
    for r in few.itertuples(index=False):
        print(f'warning: {r.model_name} has only {r.probes_in_domain} in-domain probes; its fingerprint shows little '
              f'of where it is good (raise --size)', file=sys.stderr)
    print(f'wrote {args.probe_out}, {args.fingerprint_out}, {args.summary_out}')


if __name__ == '__main__':
    main()
