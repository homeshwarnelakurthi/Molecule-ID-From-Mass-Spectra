"""Compare a holdout-eval variant with the pf2 baseline run (light pandas, local).

python -I scripts/recall_diag/compare_runs.py kaggle_pkg/out_recall_a [kaggle_pkg/out_holdout_eval_pf2]
Reports recall_in_pool per class/source, first-stage and stage-2 weighted MRR, the paired per-molecule delta with a
class-stratified (class-weighted) bootstrap CI, runtime and candidates per molecule.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

SHARES = {1: 0.28, 2: 0.20, 3: 0.52}
new = Path(sys.argv[1])
base = Path(sys.argv[2] if len(sys.argv) > 2 else 'kaggle_pkg/out_holdout_eval_pf2')
pd.set_option('display.width', 220)


def weighted(d, col='rr'):
    pc = d.groupby('sim_class')[col].mean()
    return float(sum(pc.get(c, 0) * w for c, w in SHARES.items()))


def paired(a, b, nboot=5000, seed=0):
    d = a[['molecule_id', 'sim_class', 'source', 'rr']].merge(b[['molecule_id', 'rr']], on='molecule_id', suffixes=('', '_b'))
    d['d'] = d.rr - d.rr_b
    rng = np.random.default_rng(seed)
    bs = np.zeros(nboot)
    for c, w in SHARES.items():
        x = d.loc[d.sim_class == c, 'd'].to_numpy()
        bs += w * x[rng.integers(0, len(x), (nboot, len(x)))].mean(1)
    lo, hi = np.percentile(bs, [2.5, 97.5])
    per = d.groupby(['sim_class', 'source']).d.agg(['mean', lambda s: (s > 1e-12).sum(), lambda s: (s < -1e-12).sum()])
    per.columns = ['delta', 'n_up', 'n_down']
    return weighted(d, 'd'), lo, hi, float((bs > 0).mean()), per.round(4), d.groupby('sim_class').d.mean().round(4).to_dict()


def pool_stats(folder):
    s = json.loads((folder / 'holdout_summary.json').read_text())
    F = pd.read_parquet(folder / 'feats_holdout_pc_fp_oof.parquet', columns=['molecule_id', 'ik14', 'in_pubchem'])
    n = F.groupby('molecule_id').size()
    return s, n, F


sb, nb, Fb = pool_stats(base)
sn, nn, Fn = pool_stats(new)
print('params new:', {k: sn['params'][k] for k in ['MAX_PUBCHEM', 'PPM', 'PREFILTER', 'MAX_WINDOW']})
print('params base:', {k: sb['params'][k] for k in ['MAX_PUBCHEM', 'PPM', 'PREFILTER', 'MAX_WINDOW']})
rb = pd.DataFrame(sb['per_class_source']).set_index(['sim_class', 'source'])
rn = pd.DataFrame(sn['per_class_source']).set_index(['sim_class', 'source'])
t = rb[['n', 'recall_in_pool', 'mrr']].join(rn[['recall_in_pool', 'mrr']], lsuffix='_base', rsuffix='_new')
print('\nrecall_in_pool / first-stage MRR by class/source\n', t.to_string())
print('recall by class base', sb['recall_in_pool_by_class'], 'new', sn['recall_in_pool_by_class'])
print(f"\ncandidates/molecule: base median {nb.median():.0f} mean {nb.mean():.0f} p90 {nb.quantile(.9):.0f} max {nb.max()} total {nb.sum()}"
      f" | new median {nn.median():.0f} mean {nn.mean():.0f} p90 {nn.quantile(.9):.0f} max {nn.max()} total {nn.sum()}")
print(f"runtime_min base {sb['runtime_min']} new {sn['runtime_min']}")
keys = sorted(set(sb['stage_seconds']) | set(sn['stage_seconds']))
print('stage seconds (base -> new):', {k: (sb['stage_seconds'].get(k), sn['stage_seconds'].get(k)) for k in keys})
for label, f in [('first stage', 'per_molecule.csv'), ('stage2 frag', 'per_molecule_stage2_frag.csv'),
                 ('stage2 frag_analog', 'per_molecule_stage2_frag_analog.csv')]:
    a, b = pd.read_csv(new / f), pd.read_csv(base / f)
    w, lo, hi, p, per, pc = paired(a, b)
    print(f'\n== {label}: weighted MRR base {weighted(b):.4f} -> new {weighted(a):.4f}; paired delta {w:+.4f} '
          f'95% CI [{lo:+.4f}, {hi:+.4f}] P(delta>0)={p:.3f}; per-class delta {pc}')
    print('   per-class MRR base', b.groupby('sim_class').rr.mean().round(4).to_dict(), 'new', a.groupby('sim_class').rr.mean().round(4).to_dict())
    print(per.to_string())
