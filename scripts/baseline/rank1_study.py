"""Rank-1 policy study on the honest holdout (OOF): how much does stage 2 gain/lose by moving rank 1?

Policies combine the first-stage rank b (LambdaRank model_score) and the stage-2 rank n (shipped variant
frag_analog_fwd_pop, fwd top-60, 3 LightGBM seeds, 5-fold OOF):
  s2       : stage-2 order (= v12 database order)
  first    : first-stage order
  rrf(wt, wm[, guard]) : rank 1 = argmax 1/(3+b) + wt/(3+n); ranks 2.. by 1/(3+b) + wm/(3+n);
                         guard g: if the first-stage leader has lib_max >= g it keeps rank 1
Subsets: all / np_ex (250 timsTOF natural products) / e180 (Enveda-180 timsTOF) / public libraries.

  python -I scripts/baseline/rank1_study.py
"""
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
FWD = ROOT / 'kaggle_pkg/out_fwd_holdout'
POP = ROOT / 'kaggle_pkg/out_pop_build/pubchem_pop_keys.parquet'
CACHE = ROOT / 'data/holdout_lenient/gate2/s2_oof_scores.parquet'
W = {1: .28, 2: .2, 3: .52}


def s2_oof(F):
    if CACHE.exists():
        return pd.read_parquet(CACHE)
    t = time.time()
    T = stage2.build_table(F, None, 300, True, 4, 'holdout', str(O / 'stage2_feats_top300.parquet'), want_frag=True,
                           want_analog=True, fwd=[str(FWD / 'fwd_holdout_top60.parquet'), str(FWD / 'fwd_gl_holdout_top60.parquet')],
                           pop=pd.read_parquet(POP))
    T = stage2._labels(T)
    cols = stage2.VARIANTS['frag_analog_fwd_pop']
    s2 = np.zeros(len(T))
    for seed in range(3):
        stage2.PARAMS['seed'] = seed
        for f in sorted(T.fold.dropna().unique()):
            m = stage2.fit_model(T[T.fold != f], cols)
            te = (T.fold == f).to_numpy()
            s2[te] += pd.Series(m.predict(T.loc[te, cols])).groupby(T.molecule_id[te].to_numpy()).rank().to_numpy()
    G = stage2.final_order(F, T, s2)
    out = G[['molecule_id', 'ik14', 'model_score', 'final_score', 'lib_max']].copy()
    out.to_parquet(CACHE)
    print(f'stage-2 OOF built in {time.time() - t:.0f}s', flush=True)
    return out


def ranks(G):
    G = G.sort_values(['molecule_id', 'model_score'], ascending=[True, False], kind='stable').drop_duplicates(['molecule_id', 'ik14'])
    G['b'] = G.groupby('molecule_id').cumcount() + 1
    G['n'] = G.groupby('molecule_id').final_score.rank(ascending=False, method='first')
    lead = G[G.b == 1].set_index('molecule_id')
    G['lead_lib'] = G.molecule_id.map(lead.lib_max)
    return G[G.b <= 300]


def policy_rr(G, sol, wt=None, wm=None, guard=None, mode='rrf'):
    if mode == 's2':
        key = -G.n
        G = G.assign(_k=key.values)
        first = None
    elif mode == 'first':
        G = G.assign(_k=-G.b.values)
        first = None
    else:
        G = G.assign(_k=1 / (3 + G.b) + wm / (3 + G.n), _t=1 / (3 + G.b) + wt / (3 + G.n))
        top = G.sort_values(['molecule_id', '_t'], ascending=[True, False], kind='stable').drop_duplicates('molecule_id')
        if guard is not None:
            keep = top.lead_lib >= guard
            lead = G[G.b == 1].set_index('molecule_id').ik14
            top.loc[keep.values, 'ik14'] = lead.reindex(top.molecule_id[keep.values]).values
        first = top.set_index('molecule_id').ik14
    G = G.sort_values(['molecule_id', '_k'], ascending=[True, False], kind='stable')
    if first is not None:
        is1 = G.ik14.values == first.reindex(G.molecule_id).values
        G = pd.concat([G[is1], G[~is1]]).sort_values('molecule_id', kind='stable')
    G['r'] = G.groupby('molecule_id').cumcount() + 1
    hit = G[G.ik14.values == sol.ik14.reindex(G.molecule_id).values].groupby('molecule_id').r.min().reindex(sol.index)
    return pd.Series(np.where(hit <= 25, 1 / hit, 0), index=sol.index)


def wmrr(rr, sol, mask=None):
    m = sol if mask is None else sol[mask]
    pc = rr.reindex(m.index).groupby(m.sim_class).mean()
    return sum(pc.get(c, 0) * w for c, w in W.items())


def main():
    F = pd.read_parquet(O / 'feats_holdout_pc_fp_oof.parquet')
    sol = pd.read_csv(O / 'per_molecule.csv').set_index('molecule_id')
    G = ranks(s2_oof(F))
    del F
    pols = {'s2 (v12)': dict(mode='s2'), 'first': dict(mode='first')}
    for wt in (0.0, 0.25, 0.5, 1.0, 2.0):
        for wm in (0.75, 2.0, 4.0):
            pols[f'rrf wt={wt} wm={wm}'] = dict(wt=wt, wm=wm)
    for g in (0.8, 0.9):
        pols[f'rrf wt=1.0 wm=4.0 guard={g}'] = dict(wt=1.0, wm=4.0, guard=g)
        pols[f'rrf wt=0.25 wm=4.0 guard={g}'] = dict(wt=0.25, wm=4.0, guard=g)
    base = None
    rng = np.random.default_rng(0)
    rows = []
    for name, kw in pols.items():
        rr = policy_rr(G, sol, **kw)
        if base is None:
            base = rr
        d = rr - base
        grp = {c: d[sol.sim_class == c].values for c in W}
        bs = [sum(W[c] * rng.choice(grp[c], len(grp[c])).mean() for c in W) for _ in range(500)]
        lo, hi = np.percentile(bs, [2.5, 97.5])
        rows.append((name, wmrr(rr, sol), wmrr(rr, sol, sol.source == 'np_ex'), wmrr(rr, sol, sol.source == 'e180'),
                     wmrr(rr, sol, sol.source == 'public'), sum(W[c] * grp[c].mean() for c in W), lo, hi))
    R = pd.DataFrame(rows, columns=['policy', 'all', 'np_ex', 'e180', 'public', 'd_vs_s2', 'lo', 'hi']).set_index('policy')
    pd.set_option('display.width', 200)
    print(R.round(4).to_string())


if __name__ == '__main__':
    main()
