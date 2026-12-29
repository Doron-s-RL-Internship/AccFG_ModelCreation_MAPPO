"""After stage 6: a fixed probe set of molecules and every model's fingerprint on it.

A model's fingerprint says how accurate it is on each TYPE of molecule: one value per FG cluster
(--by cluster, the default) or per functional group (--by fg), each the model's mean error on the
probe molecules of that type. It is what benchmarking a new model on a small reference set, and
averaging its errors per molecule type, would give. It describes the model in molecule space (which
kinds of molecules it is good at, not only how good it is on average), so the routing agent can
route a model it never trained with by molecule: for a job, it looks up the fingerprint values of
the job's molecule types.

Types (--by)
  cluster   one value per primary FG cluster (stage 3): column cluster_<id>. The errors are
            generated mostly per cluster (domain by cluster, cluster effect 0.6 in stage 6), so
            this is closest to the ground truth.
  fg        one value per AccFG functional group: column fg_<name>, the mean error over the probes
            that have the group (a probe counts in every group it has). Groups with fewer than
            --min-fg-probes probes are left out. Matches the agent's FG features directly.
  molecule  one value per probe molecule: column p000, p001, ... (no averaging; the first version)

Probe molecules
  - only clustered molecules on the train side of BOTH held-out splits (split_pattern and
    split_cluster) by default, so no probe is ever a test molecule (--from-split)
  - cluster and fg: --per-type probes (default 5) from every primary cluster, so every cluster's
    value is averaged over the same number; distinct FG patterns first (drawn by molecule count),
    then more molecules of those patterns if the cluster has fewer patterns. fg then adds probes
    for every group with at least --min-fg-probes train molecules but fewer probes, until it has
    --min-fg-probes
  - molecule: --size probes (default 100) spread over the clusters by molecule share, one per pattern
  - the same inputs and --seed always give the same probe set

Values
  - --average-over probes (default): the mean of the model's sampled_error over the type's probes,
    what a benchmark gives. --noise adds Gaussian measurement noise (error units) to each probe's
    error first.
  - --average-over all: the mean over EVERY train-side molecule of the type (the exact value; a
    reference for how much the probe estimate loses)
  - errors only, no domain flags or coverage, which a real benchmark wouldn't give. Lower is better
    (accuracy = low error), as everywhere in the pipeline
  - after the type columns, two values for the whole model:
      mean_error    mean error over every train-side molecule
      compute_cost  per molecule, from model_specs.csv (also the model's processing time per
                    molecule in the simulator); the error table has no cost at all

Inputs (csv_outputs/):
  molecule_lineage.csv (or .parquet)      cid, status, pattern_index, fgs, primary_cluster, splits
  molecule_model_error_table.csv          cid, model_name, domain_flag, sampled_error   (streamed)
  model_specs.csv                         model_name, compute_cost

Outputs (csv_outputs/):
  probe_set.csv                    probe_id, cid, pattern_index, primary_cluster, fgs, smiles
  model_probe_fingerprint.csv      model_name, one column per type, then mean_error, compute_cost
  fingerprint_types.csv            column, kind, type, probes, train_molecules: what each column is
  probe_set_summary.csv            per model: mean error on the probes vs on every train molecule,
                                   in-domain probes, and the number of types where it has the
                                   lowest value of all models

    python3 molecule-fg-data/build_probe_set.py                          # per cluster, 5 probes each
    python3 molecule-fg-data/build_probe_set.py --by fg --min-fg-probes 5
    python3 molecule-fg-data/build_probe_set.py --average-over all       # exact per-cluster means
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
OUTPUT_DIR = ROOT / 'molecule-fg-data' / 'csv_outputs'

SPLIT_CHOICES = ('both', 'pattern', 'cluster', 'none')


# ---------------------------------------------------------------------------------------------
# Candidates
# ---------------------------------------------------------------------------------------------

def read_lineage(path: Path) -> pd.DataFrame:
    cols = ['cid', 'smiles', 'status', 'pattern_index', 'fgs', 'primary_cluster',
            'split', 'split_pattern', 'split_cluster']
    if path.suffix == '.parquet':
        df = pd.read_parquet(path)
        df = df[[c for c in cols if c in df.columns]]
    else:
        df = pd.read_csv(path, usecols=lambda c: c in cols, dtype={'cid': str, 'fgs': str})
    df['cid'] = df['cid'].astype(str)
    if 'fgs' in df.columns:
        df['fgs'] = df['fgs'].fillna('').astype(str)
    return df


def candidates(lineage: pd.DataFrame, from_split: str) -> pd.DataFrame:
    """Clustered molecules allowed as probes (and whose errors make up mean_error)."""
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
    return df.sort_values('cid', kind='stable').reset_index(drop=True)


def fg_long(df: pd.DataFrame) -> pd.DataFrame:
    """(cid, fg) for every FG of every molecule in df."""
    if 'fgs' not in df.columns:
        raise SystemExit('--by fg needs the fgs column of molecule_lineage (rerun molecule_lineage.py)')
    s = df.set_index('cid')['fgs'].str.split(';').explode()
    s = s[s.notna() & (s != '')]
    return pd.DataFrame({'cid': s.index.astype(str), 'fg': s.to_numpy()})


# ---------------------------------------------------------------------------------------------
# Probe selection
# ---------------------------------------------------------------------------------------------

def allocate(counts: pd.Series, size: int, caps: pd.Series) -> pd.Series:
    """Probes per cluster for --by molecule: proportional to molecule counts (largest remainder),
    at least one each when size allows, never more than the cluster's distinct patterns (caps)."""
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


def pick_in_cluster(mols: pd.DataFrame, k: int, rng: np.random.Generator, repeat_patterns: bool) -> list[str]:
    """k cids from one cluster: distinct patterns drawn by molecule count, one molecule each; with
    repeat_patterns, more molecules of those patterns when the cluster has fewer than k patterns."""
    n_by_pattern = mols.groupby('pattern_index').size().sort_index()
    k_patterns = min(k, len(n_by_pattern))
    p = n_by_pattern.to_numpy(dtype=float)
    patterns = rng.choice(n_by_pattern.index.to_numpy(), size=k_patterns, replace=False, p=p / p.sum())
    chosen = []
    for pattern in sorted(patterns):
        cids = mols.loc[mols['pattern_index'] == pattern, 'cid'].to_numpy()
        chosen.append(str(cids[int(rng.integers(len(cids)))]))
    if repeat_patterns and len(chosen) < k:
        rest = mols.loc[~mols['cid'].isin(chosen) & mols['pattern_index'].isin(patterns), 'cid'].to_numpy()
        extra = min(k - len(chosen), len(rest))
        chosen += [str(c) for c in rng.choice(rest, size=extra, replace=False)] if extra else []
    return chosen


def choose_probes(cand: pd.DataFrame, by: str, size: int, per_type: int, min_fg_probes: int,
                  seed: int) -> list[str]:
    rng = np.random.default_rng(seed)
    groups = {c: g for c, g in cand.groupby('primary_cluster', sort=True)}
    if by == 'molecule':
        counts = cand.groupby('primary_cluster').size()
        caps = cand.groupby('primary_cluster')['pattern_index'].nunique().reindex(counts.index)
        quota = {c: int(k) for c, k in allocate(counts, size, caps).items()}
        repeat = False
    else:
        quota = {c: per_type for c in groups}
        repeat = True
    chosen = []
    for c, g in groups.items():
        if quota.get(c, 0) > 0:
            chosen += pick_in_cluster(g, quota[c], rng, repeat)
    if by == 'fg':
        long = fg_long(cand)
        have = long[long['cid'].isin(set(chosen))].groupby('fg').size()
        avail = long.groupby('fg').size()
        for fg in avail[avail >= min_fg_probes].sort_values(kind='stable').index:  # rarest first
            need = min_fg_probes - int(have.get(fg, 0))
            if need <= 0:
                continue
            taken = set(chosen)
            pool = sorted(c for c in long.loc[long['fg'] == fg, 'cid'] if c not in taken)
            extra = [str(c) for c in rng.choice(pool, size=min(need, len(pool)), replace=False)] if pool else []
            chosen += extra
            # the added molecules count for every group they have
            add = long[long['cid'].isin(set(extra))].groupby('fg').size()
            have = have.add(add, fill_value=0)
    return chosen


def probe_table(cand: pd.DataFrame, chosen: list[str]) -> pd.DataFrame:
    cols = ['cid', 'pattern_index', 'primary_cluster'] + [c for c in ('fgs', 'smiles') if c in cand.columns]
    probes = cand[cand['cid'].isin(set(chosen))][cols]
    probes = probes.sort_values(['primary_cluster', 'pattern_index', 'cid'], kind='stable').reset_index(drop=True)
    width = max(3, len(str(max(len(probes) - 1, 0))))
    probes.insert(0, 'probe_id', [f'p{i:0{width}d}' for i in range(len(probes))])
    return probes


# ---------------------------------------------------------------------------------------------
# Types
# ---------------------------------------------------------------------------------------------

def fg_column(name: str) -> str:
    return 'fg_' + re.sub(r'[^0-9A-Za-z]+', '_', name).strip('_')


def type_membership(by: str, cand: pd.DataFrame, probes: pd.DataFrame, min_fg_probes: int):
    """(types, members). types: column, kind, type, probes, train_molecules, one row per fingerprint
    value. members: (cid, column) for every candidate molecule and every type it belongs to."""
    if by == 'molecule':
        members = probes[['cid', 'probe_id']].rename(columns={'probe_id': 'column'})
        types = pd.DataFrame({'column': probes['probe_id'], 'kind': 'molecule', 'type': probes['cid'],
                              'probes': 1, 'train_molecules': 1})
        return types, members
    if by == 'cluster':
        members = pd.DataFrame({'cid': cand['cid'], 'column': 'cluster_' + cand['primary_cluster'].astype(str)})
        type_of = dict(zip(members['column'], cand['primary_cluster']))
    else:
        long = fg_long(cand)
        long['column'] = long['fg'].map(fg_column)
        type_of = dict(zip(long['column'], long['fg']))
        members = long[['cid', 'column']]
    n_train = members.groupby('column').size()
    n_probe = members[members['cid'].isin(set(probes['cid']))].groupby('column').size()
    keep = n_probe[n_probe >= (min_fg_probes if by == 'fg' else 1)].index
    if by == 'cluster':
        order = sorted(keep, key=lambda c: int(type_of[c]))
    else:
        order = sorted(keep, key=lambda c: (-int(n_train[c]), c))  # most common group first
    types = pd.DataFrame({'column': order, 'kind': by, 'type': [type_of[c] for c in order],
                          'probes': [int(n_probe[c]) for c in order],
                          'train_molecules': [int(n_train[c]) for c in order]})
    return types, members[members['column'].isin(set(order))]


# ---------------------------------------------------------------------------------------------
# Errors
# ---------------------------------------------------------------------------------------------

def stream_errors(path: Path, probe_cids: set[str], train_cids: set[str] | None,
                  members: pd.DataFrame | None, chunksize: int):
    """Probe rows of the error table; each model's (sum, count) over train molecules; and, with
    members (cid, column), each model's mean error per type over every train molecule."""
    probe_rows, totals, by_type = [], {}, []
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
        if members is not None:
            joined = base[['cid', 'model_name', 'sampled_error']].merge(members, on='cid')
            by_type.append(joined.groupby(['model_name', 'column'])['sampled_error'].agg(['sum', 'count']))
    probe = pd.concat(probe_rows, ignore_index=True) if probe_rows else pd.DataFrame(columns=usecols)
    exact = None
    if members is not None and by_type:
        agg = pd.concat(by_type).groupby(level=[0, 1]).sum()
        exact = (agg['sum'] / agg['count']).unstack('column')
    return probe, totals, exact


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
    p.add_argument('--by', choices=('cluster', 'fg', 'molecule'), default='cluster',
                   help='one fingerprint value per FG cluster (default), per functional group, or per probe molecule')
    p.add_argument('--per-type', type=int, default=5,
                   help='cluster and fg: probes drawn from every primary cluster (default 5)')
    p.add_argument('--min-fg-probes', type=int, default=5,
                   help='fg: probes a functional group needs to get a value (default 5)')
    p.add_argument('--size', type=int, default=100, help='molecule: number of probe molecules (default 100)')
    p.add_argument('--average-over', choices=('probes', 'all'), default='probes',
                   help="the type's probes (default, what a benchmark gives) or every train-side molecule of the "
                        'type (exact)')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--from-split', choices=SPLIT_CHOICES, default='both',
                   help='draw probes only from the train side of both splits (default), one split, or any '
                        'clustered molecule (none)')
    p.add_argument('--noise', type=float, default=0.0,
                   help="std of Gaussian measurement noise added to each probe's error before averaging (default 0)")
    p.add_argument('--min-in-domain', type=int, default=3,
                   help='warn when a model has fewer in-domain probes than this (default 3)')
    p.add_argument('--chunksize', type=int, default=500_000)
    p.add_argument('--probe-out', default=str(OUTPUT_DIR / 'probe_set.csv'))
    p.add_argument('--fingerprint-out', default=str(OUTPUT_DIR / 'model_probe_fingerprint.csv'))
    p.add_argument('--types-out', default=str(OUTPUT_DIR / 'fingerprint_types.csv'))
    p.add_argument('--summary-out', default=str(OUTPUT_DIR / 'probe_set_summary.csv'))
    args = p.parse_args()
    if args.average_over == 'all' and args.noise > 0:
        raise SystemExit('--noise is measurement noise on the probes; it has no meaning with --average-over all')
    if args.average_over == 'all' and args.by == 'molecule':
        raise SystemExit('--average-over all needs --by cluster or fg')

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
    chosen = choose_probes(cand, args.by, args.size, args.per_type, args.min_fg_probes, args.seed)
    probes = probe_table(cand, chosen)
    types, members = type_membership(args.by, cand, probes, args.min_fg_probes)
    print(f'{len(probes)} probes from {len(cand):,} candidate molecules; {probes["primary_cluster"].nunique()} of '
          f'{cand["primary_cluster"].nunique()} clusters have a probe; {len(types)} fingerprint values per model '
          f'(--by {args.by}, averaged over {args.average_over})')
    if args.by == 'fg':
        print(f'{len(types)} of {fg_long(cand)["fg"].nunique()} functional groups have at least '
              f'{args.min_fg_probes} probes')

    train_cids = set(cand['cid']) if args.from_split != 'none' else None
    probe_rows, totals, exact = stream_errors(
        Path(args.error_table), set(probes['cid']), train_cids,
        members if args.average_over == 'all' else None, args.chunksize)
    if probe_rows.empty:
        raise SystemExit(f'none of the probe molecules are in {args.error_table}; is it from the same run?')
    models = list(dict.fromkeys(probe_rows['model_name']))
    per_probe = (probe_rows.pivot_table(index='model_name', columns='cid', values='sampled_error', aggfunc='first')
                 .reindex(index=models, columns=probes['cid']))
    if per_probe.isna().any().any():
        bad = [(m, c) for m in models for c in probes['cid'] if pd.isna(per_probe.at[m, c])][:5]
        raise SystemExit(f'{int(per_probe.isna().values.sum())} (model, probe) errors missing from {args.error_table}, '
                         f'e.g. {bad}')
    if args.noise > 0:
        per_probe = per_probe + np.random.default_rng([args.seed, 1]).normal(0.0, args.noise, per_probe.shape)

    if args.average_over == 'all':
        values = exact.reindex(index=models, columns=types['column'])
    else:
        # mean over each type's probes: (models x probes) @ (probes x types) 0/1, / probes per type
        m = members[members['cid'].isin(set(probes['cid']))]
        onehot = (pd.crosstab(m['cid'], m['column']).reindex(index=probes['cid'], columns=types['column'])
                  .fillna(0).to_numpy(dtype=float))
        values = pd.DataFrame(per_probe.to_numpy() @ onehot / onehot.sum(axis=0),
                              index=models, columns=types['column'])
    fingerprint = values.reset_index(drop=True)
    fingerprint.insert(0, 'model_name', models)
    mean_error = [totals[mm][0] / totals[mm][1] if totals.get(mm, [0, 0])[1] else np.nan for mm in models]
    fingerprint['mean_error'] = mean_error
    fingerprint['compute_cost'] = model_costs(Path(args.model_specs), models)

    in_domain = (probe_rows[probe_rows['domain_flag'] == 'in'].groupby('model_name').size()
                 .reindex(models, fill_value=0))
    best = values.to_numpy().argmin(axis=0)
    summary = pd.DataFrame({
        'model_name': models,
        'probe_mean_error': per_probe.to_numpy().mean(axis=1),
        'train_mean_error': mean_error,
        'probes_in_domain': in_domain.to_numpy(),
        'probes': len(probes),
        'types_where_best': [int((best == i).sum()) for i in range(len(models))],
        'types': len(types),
    })
    for path in (args.probe_out, args.fingerprint_out, args.types_out, args.summary_out):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
    probes.to_csv(args.probe_out, index=False)
    fingerprint.to_csv(args.fingerprint_out, index=False)
    types.to_csv(args.types_out, index=False)
    summary.to_csv(args.summary_out, index=False)

    print(f'{"model":<24} {"probe mean":>10} {"train mean":>10} {"in-domain probes":>17} {"types best":>11}')
    for r in summary.itertuples(index=False):
        print(f'{r.model_name:<24} {r.probe_mean_error:>10.3f} {r.train_mean_error:>10.3f} '
              f'{r.probes_in_domain:>17} {r.types_where_best:>11}')
    for r in summary[summary['probes_in_domain'] < args.min_in_domain].itertuples(index=False):
        print(f'warning: {r.model_name} has only {r.probes_in_domain} in-domain probes; its fingerprint shows little '
              f'of where it is good (raise --per-type)', file=sys.stderr)
    print(f'wrote {args.probe_out}, {args.fingerprint_out}, {args.types_out}, {args.summary_out}')


if __name__ == '__main__':
    main()
