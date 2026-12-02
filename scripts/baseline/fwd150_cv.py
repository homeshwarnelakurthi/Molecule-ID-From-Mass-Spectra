"""Local 5-fold stage-2 CV on the honest holdout: shipped variant frag_analog_fwd_pop with forward-model features from
the top-60 run vs the top-150 run (2-seed pf2 first stage). Same metric / paired bootstrap as pop_cv.py.

  python -I scripts/baseline/fwd150_cv.py [--seeds 3]
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'scripts/baseline'))
import stage2  # noqa: E402

stage2.ensure_smiles = lambda T, tag: T
O = ROOT / 'kaggle_pkg/out_holdout_eval_pf2'
RUNS = {'fwd60': (ROOT / 'kaggle_pkg/out_fwd_holdout', 'top60'), 'fwd150': (ROOT / 'kaggle_pkg/out_fwd_holdout_150', 'top150')}
POP = ROOT / 'kaggle_pkg/out_pop_build/pubchem_pop_keys.parquet'
W = {1: .28, 2: .2, 3: .52}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seeds', type=int, default=3)
    a = ap.parse_args()
    F = pd.read_parquet(O / 'feats_holdout_pc_fp_oof.parquet')
    sol = pd.read_csv(ROOT / 'data/holdout/solution_meta.csv').set_index('molecule_id')
    cls = sol.sim_class
    P = pd.read_parquet(POP)
    cols = stage2.VARIANTS['frag_analog_fwd_pop']

    def rr(Fv):
        d = Fv.sort_values(['molecule_id', 'final_score'], ascending=[True, False]).drop_duplicates(['molecule_id', 'ik14'])
        d['r'] = d.groupby('molecule_id').cumcount() + 1
        h = d[d.ik14.values == sol.ik14.reindex(d.molecule_id).values].groupby('molecule_id').r.min()
        r = h.reindex(sol.index)
        return pd.Series(np.where(r <= 25, 1 / r, 0), index=sol.index)

    res = {}
    for name, (d, tk) in RUNS.items():
        t = time.time()
        T = stage2.build_table(F, None, 300, True, 4, 'holdout', str(O / 'stage2_feats_top300.parquet'),
                               want_frag=True, want_analog=True,
                               fwd=[str(d / f'fwd_holdout_{tk}.parquet'), str(d / f'fwd_gl_holdout_{tk}.parquet')], pop=P)
        T = stage2._labels(T)
        s2 = np.zeros(len(T))
        for seed in range(a.seeds):
            stage2.PARAMS['seed'] = seed
            for f in sorted(T.fold.dropna().unique()):
                m = stage2.fit_model(T[T.fold != f], cols)
                te = (T.fold == f).to_numpy()
                p = m.predict(T.loc[te, cols])
                s2[te] += pd.Series(p).groupby(T.molecule_id[te].to_numpy()).rank().to_numpy()
        stage2.PARAMS['seed'] = 0
        res[name] = rr(stage2.final_order(F, T, s2))
        pc = res[name].groupby(cls).mean()
        print(f'{name}: weighted {sum(pc[c] * w for c, w in W.items()):.4f} class {pc.round(4).to_dict()} '
              f'cov {T.fwd_cos_max.notna().mean():.3f} ({time.time() - t:.0f}s)', flush=True)
    rng = np.random.default_rng(0)
    d = res['fwd150'] - res['fwd60']
    grp = {c: d[cls == c].values for c in W}
    bs = [sum(W[c] * rng.choice(grp[c], len(grp[c])).mean() for c in W) for _ in range(2000)]
    lo, hi = np.percentile(bs, [2.5, 97.5])
    print(f'fwd150 - fwd60: weighted {sum(W[c] * grp[c].mean() for c in W):+.4f} [{lo:+.4f},{hi:+.4f}] '
          f'class {({c: round(grp[c].mean(), 4) for c in W})} changed {int((d != 0).sum())}')


if __name__ == '__main__':
    main()
