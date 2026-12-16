"""PC (full-PubChem pool extension) vs eval-ours v2: paired per-molecule comparison + fp-prefilter recall vs K.

python -I scripts/analysis/pc_compare.py <out dir prefix, e.g. kaggle_pkg/out_casmi26-engine2-eval-ours-pc100-s>
Reads <prefix>{0,1,2}/eval/per_molecule_ours.csv and pc_stats.json; baseline kaggle_pkg/out_casmi26-engine2-eval-ours.
"""
import glob
import json
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
pre = sys.argv[1]
B = os.environ.get('PC_BASE')   # opt-in: pair against another run prefix instead of the pre-PC eval
base = (pd.concat([pd.read_csv(p) for p in sorted(glob.glob(B + '*/**/per_molecule_ours.csv', recursive=True))]) if B else
        pd.read_csv(os.path.join(ROOT, 'kaggle_pkg', 'out_casmi26-engine2-eval-ours', 'eval', 'per_molecule_ours.csv')))
new = pd.concat([pd.read_csv(p) for p in sorted(glob.glob(pre + '*/**/per_molecule_ours.csv', recursive=True))])
stats = {}
for p in sorted(glob.glob(pre + '*/**/pc_stats.json', recursive=True)):
    stats.update(json.load(open(p)))
sol = pd.read_csv(os.path.join(ROOT, 'data', 'holdout', 'solution_meta.csv')).set_index('molecule_id')
rng = np.random.default_rng(0)

print(f'molecules: new {new[new.list == "blend"].molecule_id.nunique()}, stats {len(stats)}')
for lst in ('blend', 'pv', 'ours'):
    m = base[base.list == lst].merge(new[new.list == lst], on=['molecule_id', 'sim_class'], suffixes=('_b', '_n'))
    m['rr_b'] = m.rr_b.fillna(0); m['rr_n'] = m.rr_n.fillna(0); m['d'] = m.rr_n - m.rr_b
    out = {}
    for c in (1, 2):
        d = m[m.sim_class == c].d.values
        bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(2000)]
        out[c] = (d.mean(), *np.percentile(bs, [2.5, 97.5]), (d > 0).sum(), (d < 0).sum(),
                  m[m.sim_class == c].rr_b.mean(), m[m.sim_class == c].rr_n.mean())
    d1 = m[m.sim_class == 1].d.values; d2 = m[m.sim_class == 2].d.values
    w = [0.28 * d1[rng.integers(0, len(d1), len(d1))].mean() + 0.20 * d2[rng.integers(0, len(d2), len(d2))].mean() for _ in range(2000)]
    print(f'[{lst}] n {len(m)}')
    for c in (1, 2):
        mu, lo, hi, up, dn, b, n = out[c]
        print(f'  class {c}: MRR {b:.4f} -> {n:.4f}  delta {mu:+.4f} [{lo:+.4f}, {hi:+.4f}]  up/down {up}/{dn}')
    print(f'  weighted 0.28/0.20: {0.28 * out[1][0] + 0.20 * out[2][0]:+.4f} [{np.percentile(w, 2.5):+.4f}, {np.percentile(w, 97.5):+.4f}]')
    if lst == 'blend':
        for c in (1, 2):
            s = m[m.sim_class == c]
            print(f'  class {c} in list (rank<=40): {s["rank_b"].notna().mean():.3f} -> {s["rank_n"].notna().mean():.3f}')

if stats:   # recall of the fp prefilter among PubChem window candidates (answer must not be in the base pool)
    rows = []
    for mid, s in stats.items():
        if mid not in sol.index: continue
        ik = sol.loc[mid, 'ik14'] if 'ik14' in sol.columns else sol.loc[mid, 'inchikey14']
        top = s['top']; r = top.index(ik) + 1 if ik in top else np.nan
        rows.append((mid, int(sol.loc[mid, 'sim_class']), s['n'], r))
    R = pd.DataFrame(rows, columns=['mid', 'cls', 'n', 'r'])
    for c in (1, 2):
        x = R[R.cls == c]
        print(f'class {c}: {len(x)} mols, median window {int(x.n.median())}, answer among PubChem additions-ranked (top 2000): '
              f'{x.r.notna().mean():.3f}; recall@K ' + ' '.join(f'{k}:{(x.r <= k).mean():.3f}' for k in (10, 25, 50, 100, 200, 500, 1000, 2000)))
