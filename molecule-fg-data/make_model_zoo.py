"""Write model_specs_zoo.csv: a pool of 41 models for testing models added after training.

The zoo is every model type in model_specs_generic_sources.csv (41, each with a sourced parameter
count): the 10 real models of model_specs_generic.csv plus 31 more. It is the model file for a
separate pipeline run (stages 5-7), so every zoo model gets clusters, an error per molecule and a
probe fingerprint.

Per model:
  compute_cost   from the parameters, on the fixed scale of MODELS.md (Lookup stays 0.10):
                   compute_cost = 0.15 + 0.085 * (log10(parameters) - 2)
                 compute_cost_total uses all parameters, compute_cost_active (= compute_cost) the
                 ones used per input (they differ only for mixture-of-experts models)
  avg_error_in,  the real 10 keep theirs; the other 31 are drawn at random (--seed), so accuracy
  target_coverage  doesn't follow cost (see MODELS.md, "Deliberately not in reverse order of cost")
  zoo_role       train, interp or extrap (the held-out models never trained with):
                   extrap  3 models costlier than every training model (Galactica 120B, GPT-3 175B,
                           Llama 3.1 405B) and 5 drawn at random that are more accurate than every
                           training model (avg_error_in 0.15-0.25, training 0.35-0.80)
                   interp  the 4 real models outside the base 6 (Random Forest QSAR, DimeNet++,
                           GROVER-large, LlaSMol-Mistral-7B) and 4 drawn at random, inside the
                           training ranges
                   train   the other 25, the base 6 included
  min_exclusive  --held-out-exclusive (0.03) for the 16 held-out models, 0 for the training ones:
                 every new model has molecules only it covers, so it is needed somewhere and a test
                 of whether the agent finds it means something; training models overlap freely.
                 16 x 3% = 48% private.

    python3 molecule-fg-data/make_model_zoo.py                  # writes molecule-fg-data/model_specs_zoo.csv
    python3 molecule-fg-data/make_model_zoo.py --seed 1 --out /tmp/zoo.csv
"""
from __future__ import annotations

import argparse
import csv
import math
import random
from pathlib import Path

HERE = Path(__file__).resolve().parent

# sources-file name -> zoo name (the real 10 keep their model_specs_generic.csv names)
NAMES = {
    'Lookup': 'Lookup',
    'Ridge / MLR on RDKit 2D descriptors': 'Ridge QSAR',
    'Random forest QSAR, 100 trees, max depth 6': 'Random Forest QSAR',
    'Chemprop D-MPNN (default hyperparameters)': 'Chemprop D-MPNN',
    'DimeNet++': 'DimeNet++',
    'ChemBERTa-2 77M-MLM': 'ChemBERTa-2',
    'GROVER-large': 'GROVER-large',
    'MolT5-large': 'MolT5-large',
    'LlaSMol-Mistral-7B': 'LlaSMol-Mistral-7B',
    'Llama 3.1 70B': 'Llama-3.1-70B',
    'Random forest QSAR, 500 trees, ECFP4': 'Random Forest QSAR 500',
    'GROVER-base': 'GROVER-base',
    'MolT5-base': 'MolT5-base',
    'MolT5-small': 'MolT5-small',
    'Mistral 7B (base)': 'Mistral-7B',
    'SchNet': 'SchNet',
    'PaiNN': 'PaiNN',
    'MACE-MP-0 small': 'MACE-MP-0-small',
    'MACE-MP-0 medium': 'MACE-MP-0-medium',
    'MACE-MP-0 large': 'MACE-MP-0-large',
    'AttentiveFP': 'AttentiveFP',
    'Graphormer-base': 'Graphormer-base',
    'Uni-Mol (molecule)': 'Uni-Mol',
    'MoLFormer-XL': 'MoLFormer-XL',
    'ChemGPT-1.2B (largest)': 'ChemGPT-1.2B',
    'Galactica 125M': 'Galactica-125M',
    'Galactica 1.3B': 'Galactica-1.3B',
    'Galactica 6.7B': 'Galactica-6.7B',
    'Galactica 30B': 'Galactica-30B',
    'Galactica 120B': 'Galactica-120B',
    'ChemLLM-7B': 'ChemLLM-7B',
    'ChemDFM-13B': 'ChemDFM-13B',
    'Llama 3.1 8B': 'Llama-3.1-8B',
    'Llama 3.1 405B': 'Llama-3.1-405B',
    'Mixtral 8x7B': 'Mixtral-8x7B',
    'DeepSeek-V3': 'DeepSeek-V3',
    'GPT-3 175B': 'GPT-3-175B',
    'XGBoost / LightGBM, 1000 trees, depth 6': 'XGBoost QSAR',
    'PLS on 2048-bit fingerprint': 'PLS QSAR',
    'SVR (RBF kernel) on fingerprints': 'SVR QSAR',
    'Fingerprint MLP 2048-1000-1': 'Fingerprint MLP',
}
REAL_NEW = ['Random Forest QSAR', 'DimeNet++', 'GROVER-large', 'LlaSMol-Mistral-7B']
COST_EXTRAP = ['Galactica-120B', 'GPT-3-175B', 'Llama-3.1-405B']

TRAIN_ERROR = (0.35, 0.80)      # avg_error_in range of the real non-Lookup training models (Chemprop .. Ridge)
EXTRAP_ERROR = (0.15, 0.25)     # more accurate than every training model
COVERAGE = (0.10, 0.60)

COLUMNS = ['model_name', 'target_coverage', 'avg_error_in', 'avg_error_out', 'compute_cost',
           'compute_cost_total', 'compute_cost_active', 'time_penalty', 'n_params', 'n_params_active',
           'base6', 'min_exclusive', 'zoo_role', 'source_model']


def cost(params: float) -> float:
    if params <= 0:
        return 0.10
    return 0.15 + 0.085 * (math.log10(params) - 2)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--generic', default=str(HERE / 'model_specs_generic.csv'))
    p.add_argument('--sources', default=str(HERE / 'model_specs_generic_sources.csv'))
    p.add_argument('--out', default=str(HERE / 'model_specs_zoo.csv'))
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--held-out-exclusive', type=float, default=0.03,
                   help="each held-out model's private share of the molecules (default 0.03)")
    args = p.parse_args()
    rng = random.Random(args.seed)

    with open(args.generic, newline='') as fh:
        real = {r['model_name']: r for r in csv.DictReader(fh)}
    with open(args.sources, newline='') as fh:
        sources = list(csv.DictReader(fh))
    unknown = [r['model'] for r in sources if r['model'] not in NAMES]
    if unknown:
        raise SystemExit(f'no zoo name for {unknown}; add them to NAMES')
    missing = sorted(set(real) - {NAMES[r['model']] for r in sources})
    if missing:
        raise SystemExit(f'{missing} from {args.generic} are not in {args.sources}')

    # roles: the drawn ones come from the 31 non-real models, cost extrapolation excluded
    others = [NAMES[r['model']] for r in sources if NAMES[r['model']] not in real]
    pool = [m for m in others if m not in COST_EXTRAP]
    accuracy_extrap = sorted(rng.sample(pool, 5))
    pool = [m for m in pool if m not in accuracy_extrap]
    interp_drawn = sorted(rng.sample(pool, 4))
    role = {m: 'train' for m in [NAMES[r['model']] for r in sources]}
    role.update({m: 'extrap' for m in COST_EXTRAP + accuracy_extrap})
    role.update({m: 'interp' for m in REAL_NEW + interp_drawn})

    rows = []
    for r in sources:
        name = NAMES[r['model']]
        total = float(r['params_total'])
        active = float(r['params_active']) if r['params_active'].strip() else total
        row = {'model_name': name, 'source_model': r['model'], 'zoo_role': role[name],
               'n_params': int(total), 'n_params_active': int(active),
               'compute_cost_total': round(cost(total), 2), 'compute_cost_active': round(cost(active), 2)}
        if name in real:
            spec = real[name]
            row.update({'target_coverage': spec['target_coverage'], 'avg_error_in': spec['avg_error_in'],
                        'avg_error_out': spec['avg_error_out'], 'base6': spec['base6']})
            # the real 10 keep their published costs (the same formula, rounded)
            row['compute_cost_total'] = float(spec['compute_cost_total'])
            row['compute_cost_active'] = float(spec['compute_cost_active'])
        else:
            lo, hi = EXTRAP_ERROR if name in accuracy_extrap else TRAIN_ERROR
            row.update({'target_coverage': round(rng.uniform(*COVERAGE), 2),
                        'avg_error_in': round(rng.uniform(lo, hi), 2), 'avg_error_out': '', 'base6': 0})
        row['compute_cost'] = row['time_penalty'] = row['compute_cost_active']
        row['min_exclusive'] = args.held_out_exclusive if role[name] != 'train' else 0
        rows.append(row)

    # checks: the extrapolation models really are outside the training ranges
    train = [r for r in rows if r['zoo_role'] == 'train']
    train_cost = max(float(r['compute_cost']) for r in train)
    train_err = min(float(r['avg_error_in']) for r in train if r['avg_error_in'] not in ('', 'none'))
    for r in rows:
        if r['model_name'] in COST_EXTRAP and float(r['compute_cost']) <= train_cost:
            raise SystemExit(f"{r['model_name']} costs {r['compute_cost']}, not above training max {train_cost}")
        if r['model_name'] in accuracy_extrap and float(r['avg_error_in']) >= train_err:
            raise SystemExit(f"{r['model_name']} error {r['avg_error_in']} not below training min {train_err}")
    private = sum(float(r['min_exclusive']) for r in rows)
    if private > 1:
        raise SystemExit(f'private shares sum to {private:.0%}')
    for r in rows:
        if float(r['target_coverage']) < float(r['min_exclusive']):
            raise SystemExit(f"{r['model_name']}: target_coverage below its min_exclusive")

    with open(args.out, 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=COLUMNS)
        w.writeheader()
        w.writerows(rows)
    counts = {k: sum(r['zoo_role'] == k for r in rows) for k in ('train', 'interp', 'extrap')}
    print(f"{len(rows)} models: {counts['train']} train, {counts['interp']} interp, {counts['extrap']} extrap; "
          f'private shares {private:.0%}; training cost max {train_cost}, training error min {train_err}')
    print(f'accuracy extrapolation: {", ".join(accuracy_extrap)}; drawn interpolation: {", ".join(interp_drawn)}')
    print(f'wrote {args.out}')


if __name__ == '__main__':
    main()
