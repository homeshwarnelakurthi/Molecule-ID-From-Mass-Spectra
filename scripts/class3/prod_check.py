"""Smoke test of the PRODUCTION code (scripts/baseline/gen_tier3.py) against the class3_next study (next_policy.py).

1. gen_tier3.fit on the study's holdout tables -> OOF AUC / firing shares (study: AUC 0.829 / 0.797, shares 10/31/76 % at t = 0.5123)
2. exact merged-list simulation (gate_sim2 machinery) of the adaptive policy with the production detector probabilities
3. end-to-end gen_tier3.insert on production-format inputs (F, score, Gen, evidence) -> real top-25 lists -> rr per molecule;
   checks: DB top-2 never moved, class-1/2 deltas, class-3 gain per variant vs the simulation and vs SAFE (gen_tier2)
python -I scripts/class3/prod_check.py [--out data/holdout_lenient/gate2]
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'scripts/class3'))
sys.path.insert(0, str(ROOT / 'scripts/baseline'))
import gate_sim2 as g  # noqa: E402
import gen_tier3 as g3  # noqa: E402
import gen_tier2 as g2  # noqa: E402
import lightgbm as lgb  # noqa: E402

SH, VARS = g.SH, g.VARS
SAFE = dict(kind='rule', a=0.8, z=-99, smax=1, khi=3, klo=2, g=3)


def rr_of(lst, u):
    ans = set(u.aik) | {u.ik[j] for j in range(len(u.ik)) if u.ans[j]}
    for r, ik in enumerate(lst, 1):
        if ik in ans:
            return 1.0 / r
    return 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=str(ROOT / 'data/holdout_lenient/gate2'))
    a = ap.parse_args()
    t0 = time.time()
    sol, B, A, F, C, pm, H = g.load(a.out)
    cls = sol.sim_class
    S2 = ROOT / 'kaggle_pkg/out_holdout_eval_pf2/stage2_feats_top300.parquet'
    fwd = [str(ROOT / 'kaggle_pkg/out_fwd_holdout/fwd_holdout_top60.parquet'), str(ROOT / 'kaggle_pkg/out_fwd_holdout/fwd_gl_holdout_top60.parquet')]
    pop = str(ROOT / 'kaggle_pkg/out_pop_build/pubchem_pop_keys.parquet')
    Fq = F[g3.NEED_F]
    EV = g3._load_ev(S2, fwd, pop, Fq)
    hh = H[H['mod'].fillna('') != '']
    MOL = sol[['mass', 'n_spectra']].copy()
    MOL['m_hitmax'] = H.groupby('molecule_id').mcos.max().reindex(MOL.index).fillna(0)
    MOL['m_nmod'] = hh[hh.mcos >= 0.7].groupby('molecule_id').size().reindex(MOL.index).fillna(0)
    RANK = B[['molecule_id', 'ik14', 'r']].drop_duplicates(['molecule_id', 'ik14'])
    det = Path(a.out) / 'class3_detector_prodcheck.txt'
    side, p_oof, Xtr = g3.fit(Fq, A, EV, RANK, MOL, sol, det)
    print(f'[1] fit done ({time.time() - t0:.0f}s); study: AUC 0.829 / 0.797, shares c1/c2/c3 0.10/0.31/0.76 at t=0.5123')

    # ---- [2] exact simulation with production probabilities (fold models, all variants)
    pu, bl, aik, mf, pool = g.build_units(sol, B, A, F, C, pm, H)
    units = g.make_units(sol, bl, aik, mf, pu)
    keys = list(units)
    fr = g.Frame(keys, sol)
    ctx = g3.context(Fq)
    feats = {}
    for v in ['all'] + VARS:
        mids = cls.index[(cls == 3) if v != 'all' else (cls != 3)]
        feats[v] = g3.build_features(Fq, A[A.variant == v], EV, RANK, MOL, mols=mids, ctx=ctx)
    yv = (cls == 3).to_numpy().astype(int)
    n = {c: int((cls == c).sum()) for c in (1, 2, 3)}
    w = np.array([SH[int(c)] / n[int(c)] for c in cls]); w = w / w.mean()
    folds = sol.fold.to_numpy()
    Xn = Xtr.to_numpy(float)
    P = {}
    for f in range(5):
        tr = folds != f
        m = lgb.LGBMClassifier(random_state=0, **g3.LGB_PARAMS).fit(Xn[tr], yv[tr], sample_weight=w[tr])
        te_m = sol.index[folds == f]
        for v, X in feats.items():
            ids = [x for x in te_m if x in X.index]
            if ids:
                for mid, pv in zip(ids, m.predict_proba(X.loc[ids].to_numpy(float))[:, 1]):
                    P[(mid, v)] = pv
    p = np.array([P[k] for k in keys])
    base = np.array([units[k].rr0 for k in keys])
    thr = side['t']
    safe = [g.apply_policy(units[k], SAFE) for k in keys]
    Rs = np.array([s[0] for s in safe])
    pol = dict(t=thr, K=side['K'], g=side['G'])
    Ra = np.array([(g.merged_rr(units[k], pol['K'], list(range(min(pol['g'], len(units[k].ik))))) if p[j] >= thr and len(units[k].ik) else safe[j])[0]
                   for j, k in enumerate(keys)])
    for nm, R in (('SAFE (gen_tier2 rule)', Rs), (f'adaptive t={thr:.4f} K=2 g=5 (production p)', Ra)):
        D = R - base
        b = g.boot(fr, D)
        print(f'[2] {nm}: d_c1 {D[fr.mask(1)].mean():+.4f} d_c2 {D[fr.mask(2)].mean():+.4f} d_c3 s/m/l',
              ' '.join(f'{D[fr.mask(3, v)].mean():+.4f}' for v in VARS))
        print('     W vs none', {v: f'{b[v][0]:+.4f} [{b[v][1]:+.4f},{b[v][2]:+.4f}]' for v in VARS})
    bd = g.boot(fr, Ra - Rs)
    print('     W adaptive vs SAFE', {v: f'{bd[v][0]:+.4f} [{bd[v][1]:+.4f},{bd[v][2]:+.4f}]' for v in VARS},
          '\n     study in-sample (t=0.5123,K=2,g=5): d1 -0.0017 d2 -0.0019 W medium +0.0228; paired vs SAFE (CV) strict +0.0047 medium +0.0111 lenient +0.0179')

    # ---- [3] end-to-end insert() on production-format inputs
    smap = dict(zip(B.ik14, B.smiles)); smap.update(dict(zip(A.ik14, A.smiles)))
    Fi = F[g3.NEED_F].reset_index(drop=True)
    r_in = Fi[['molecule_id', 'ik14']].merge(RANK, on=['molecule_id', 'ik14'], how='left')['r'].to_numpy()
    mrank = Fi.groupby('molecule_id').model_score.rank(ascending=False, method='first').to_numpy()
    score = np.where(np.isnan(r_in), -1000.0 - mrank, -np.nan_to_num(r_in))
    ev_prod = EV.rename(columns={'fwd_gl_cos_max': 'gl_cos_max'}) if 'fwd_gl_cos_max' in EV else EV
    top2 = {m: d.sort_values('r').ik14.tolist()[:2] for m, d in B.groupby('molecule_id')}
    Rprod = {}
    for v in VARS:
        Gv = pd.concat([A[(A.variant == v) & A.molecule_id.isin(cls.index[cls == 3])], A[(A.variant == 'all') & A.molecule_id.isin(cls.index[cls != 3])]],
                       ignore_index=True)
        gs = Gv.groupby('molecule_id').gen_score
        Gv['gz'] = (Gv.gen_score - gs.transform('mean')) / (gs.transform('std') + 1e-6)
        Gv.attrs['mol'] = MOL
        T = g3.insert(Fi, score, Gv, lambda d: d.ik14.map(smap), evidence=ev_prod, detector=det)
        T = T.sort_values(['molecule_id', '_s'], ascending=[True, False])
        lists = {m: d.ik14.tolist() for m, d in T.groupby('molecule_id')}
        bad_top2 = sum(lists[m][:2] != top2[m] for m in lists)
        Rprod[v] = {m: rr_of(lists[m], units[(m, v if cls[m] == 3 else 'all')]) for m in lists}
        print(f'[3] variant {v}: {len(lists)} molecules, DB top-2 moved in {bad_top2}, max list length {max(map(len, lists.values()))}, dup ik14 in a list '
              f'{sum(len(l) != len(set(l)) for l in lists.values())}')
    Dp = np.array([Rprod[k[1] if cls[k[0]] == 3 else VARS[1]][k[0]] for k in keys]) - base
    bp = g.boot(fr, Dp)
    print(f'[3] insert() end-to-end: d_c1 {Dp[fr.mask(1)].mean():+.4f} d_c2 {Dp[fr.mask(2)].mean():+.4f} d_c3 s/m/l',
          ' '.join(f'{Dp[fr.mask(3, v)].mean():+.4f}' for v in VARS))
    print('     W vs none', {v: f'{bp[v][0]:+.4f} [{bp[v][1]:+.4f},{bp[v][2]:+.4f}]' for v in VARS})
    bq = g.boot(fr, Dp - Rs + base)
    print('     W insert() vs SAFE', {v: f'{bq[v][0]:+.4f} [{bq[v][1]:+.4f},{bq[v][2]:+.4f}]' for v in VARS})
    print(f'rr identical to the simulation for {np.mean(np.isclose(Dp, Ra - base)):.3f} of units; total {time.time() - t0:.0f}s')


if __name__ == '__main__':
    main()
