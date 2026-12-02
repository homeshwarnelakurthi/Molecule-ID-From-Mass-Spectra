"""class3_next: molecule-level 'is class 3' detector -> position-adaptive insertion of MORE generated candidates.

Idea: the generated list alone has standalone MRR@25 0.080/0.147/0.235 (strict/medium/lenient) on class 3, but the v12 SAFE
gate realises only +0.012/+0.022/+0.039 of it because it must never hurt class 1/2 (generated rows go after DB top 2-3,
max 3). A calibrated per-molecule P(class 3) lets us put more generated rows higher for molecules that look like class 3.
Exact merged-list simulation (gate_sim2 machinery), 5-fold CV on `fold`, class-stratified paired bootstrap.
python -I scripts/class3/next_policy.py [--out data/holdout_lenient/gate2]
"""
import argparse, itertools, json, sys
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT / 'scripts/class3'))
import gate_sim2 as g
SH, VARS = g.SH, g.VARS
SAFE = dict(kind='rule', a=0.8, z=-99, smax=1, khi=3, klo=2, g=3)


def mol_table(sol, F, H, units, keys):
    mf = g.mol_features(F, H, sol)
    Fs = F.sort_values(['molecule_id', 'model_score'], ascending=[True, False])
    gr = Fs.groupby('molecule_id', sort=False)
    top = gr.head(5).copy(); top['k'] = top.groupby('molecule_id').cumcount()
    s = top.pivot(index='molecule_id', columns='k', values='model_score').add_prefix('s')
    ld = gr.head(1).set_index('molecule_id')
    ex = pd.DataFrame({'s0': s['s0'], 'gap13': s['s0'] - s['s2'], 'gap15': s['s0'] - s['s4'], 'lead_pc': ld.in_pubchem.astype(float),
                       'lead_tr': ld.in_train.astype(float), 'lead_co': ld.in_coconut.astype(float), 'lead_lo': ld.in_lotus.astype(float),
                       'lead_fpcos': ld.fp_cos, 'ntr5': top.groupby('molecule_id').in_train.sum().astype(float)})
    mt = mf.join(ex).join(sol[['mass', 'n_spectra']])
    rows = []
    for k in keys:
        u = units[k]; m = k[0]
        r = mt.loc[m].to_dict()
        X = u.X
        if len(X):
            ci = {c: i for i, c in enumerate(g.FEATS)}
            r.update(gen_best_libs=X[:, ci['lib_s']].max(), gen_n_hi=(X[:, ci['lib_s']] >= 0.8).sum(), gen_n_s1=((X[:, ci['lib_s']] >= 0.8) & (X[:, ci['steps']] <= 1)).sum(),
                     gen_top_fpgap=X[0, ci['m_lead_fp_gap']], gen_best_fpgap=X[:, ci['m_lead_fp_gap']].max(), gen_top_gz=X[0, ci['gz']], gen_ngen=X[0, ci['m_ngen']],
                     gen_top_libs=X[0, ci['lib_s']], gen_top_steps=X[0, ci['steps']])
        rows.append(r)
    return pd.DataFrame(rows, index=pd.MultiIndex.from_tuples(keys))


def lead_feats(sol, B):
    """Stage-2-era evidence about the DB leader / top-5 (fragment explanation, analog, ICEBERG/GLACIER cosines, popularity)."""
    S2 = pd.read_parquet(ROOT / 'kaggle_pkg/out_holdout_eval_pf2/stage2_feats_top300.parquet')
    I = pd.read_parquet(ROOT / 'kaggle_pkg/out_fwd_holdout/fwd_holdout_top60.parquet', columns=['molecule_id', 'ik14', 'fwd_cos_max', 'fwd_n_cov'])
    G = pd.read_parquet(ROOT / 'kaggle_pkg/out_fwd_holdout/fwd_gl_holdout_top60.parquet', columns=['molecule_id', 'ik14', 'fwd_gl_cos_max'])
    T = B[B.r <= 5][['molecule_id', 'ik14', 'r']]
    pop = pd.read_parquet(ROOT / 'kaggle_pkg/out_pop_build/pubchem_pop_keys.parquet', columns=['ik14', 'n_sid', 'n_pmid'])
    pop['pop'] = np.log1p(pop.n_sid) + np.log1p(pop.n_pmid)
    T = (T.merge(S2.drop_duplicates(['molecule_id', 'ik14']), on=['molecule_id', 'ik14'], how='left')
          .merge(I.drop_duplicates(['molecule_id', 'ik14']), on=['molecule_id', 'ik14'], how='left')
          .merge(G.drop_duplicates(['molecule_id', 'ik14']), on=['molecule_id', 'ik14'], how='left')
          .merge(pop[['ik14', 'pop']].drop_duplicates('ik14'), on='ik14', how='left'))
    cols = [c for c in ['frag_ei', 'frag_score', 'frag_top10', 'an_tc_w', 'an_tc_max', 'an_top_mcos', 'fwd_cos_max', 'fwd_gl_cos_max', 'pop'] if c in T]
    out = pd.DataFrame(index=sol.index)
    for r in (1, 2):
        t = T[T.r == r].set_index('molecule_id')[cols].add_prefix(f'L{r}_')
        out = out.join(t)
    out['L_best_fwd'] = I.groupby('molecule_id').fwd_cos_max.max().reindex(out.index)
    out['L_best_gl'] = G.groupby('molecule_id').fwd_gl_cos_max.max().reindex(out.index)
    out['L_lead_minus_best'] = out.get('L1_fwd_cos_max') - out.L_best_fwd
    return out


def oof_prob(M, fr, keys, seed=0):
    import lightgbm as lgb
    y = (fr.cls == 3).astype(int)
    n = {c: (fr.cls == c)[[v in ('all', 'medium') for v in fr.v]].sum() for c in (1, 2, 3)}
    w = np.array([SH[int(c)] / n[int(c)] for c in fr.cls]); w = w / w.mean()
    X = M.to_numpy(float); P = np.zeros(len(keys))
    train_ok = np.array([(c != 3) or (v == 'medium') for c, v in zip(fr.cls, fr.v)])
    for f in range(5):
        tr = (fr.fold != f) & train_ok
        mdl = lgb.LGBMClassifier(n_estimators=300, learning_rate=0.03, num_leaves=8, min_child_samples=30, subsample=0.8, subsample_freq=1,
                                 colsample_bytree=0.7, reg_lambda=5.0, random_state=seed, verbose=-1).fit(X[tr], y[tr], sample_weight=w[tr])
        te = fr.fold == f
        P[te] = mdl.predict_proba(X[te])[:, 1]
    return P


def apply_new(u, p, pol, safe_cache):
    if p >= pol['t'] and len(u.ik):
        ins = list(range(min(pol['g'], len(u.ik))))
        return g.merged_rr(u, pol['K'], ins)
    return safe_cache


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--out', default=str(ROOT / 'data/holdout_lenient/gate2')); ap.add_argument('--tol', type=float, default=-0.002); ap.add_argument('--ext', action='store_true')
    a = ap.parse_args()
    sol, B, A, F, C, pm, H = g.load(a.out)
    pu, bl, aik, mf, pool = g.build_units(sol, B, A, F, C, pm, H)
    units = g.make_units(sol, bl, aik, mf, pu); keys = list(units); fr = g.Frame(keys, sol)
    base = np.array([units[k].rr0 for k in keys])
    M = mol_table(sol, F, H, units, keys)
    if a.ext:
        LF = lead_feats(sol, B); M = M.join(LF, on=pd.MultiIndex.from_tuples(keys).get_level_values(0)) if False else M.assign(**{c: LF[c].reindex([k[0] for k in keys]).to_numpy() for c in LF})
    M = M.fillna(-1)
    p = oof_prob(M, fr, keys)
    from sklearn.metrics import roc_auc_score
    mk = np.array([v in ('all', 'medium') for v in fr.v])
    print('detector OOF AUC c3 vs rest (medium/all units)', round(roc_auc_score(fr.cls[mk] == 3, p[mk]), 3),
          ' c3 vs c2', round(roc_auc_score(fr.cls[mk & (fr.cls != 1)] == 3, p[mk & (fr.cls != 1)]), 3))
    print('median p by class', {c: round(float(np.median(p[mk & (fr.cls == c)])), 3) for c in (1, 2, 3)})
    # SAFE reference
    safe = [g.apply_policy(units[k], SAFE) for k in keys]
    Rs = np.array([s[0] for s in safe]); Ds = Rs - base
    pols = [dict(t=t, K=K, g=gg) for t, K, gg in itertools.product(np.quantile(p[mk], [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]), [0, 1, 2, 3, 5], [3, 5, 8, 12])]
    R = np.zeros((len(pols), len(keys))); NI = np.zeros_like(R)
    for j, k in enumerate(keys):
        for i, pol in enumerate(pols):
            r = apply_new(units[k], p[j], pol, safe[j])
            R[i, j], NI[i, j] = r[0], r[1]
    D = R - base
    for tol in (-0.002, -0.005, -0.01):
        chosen, Dcv = g.cv_choose(fr, D, pols, tol=tol)
        b = g.boot(fr, Dcv); bd = g.boot(fr, Dcv - Ds)
        print(f'\n== adaptive policy, CV (tol {tol}) vs SAFE: d_c1 {Dcv[fr.mask(1)].mean():+.4f} d_c2 {Dcv[fr.mask(2)].mean():+.4f}',
              ' d_c3 s/m/l', ' '.join(f'{Dcv[fr.mask(3, v)].mean():+.4f}' for v in VARS))
        print('   W vs none   ', {v: f'{b[v][0]:+.4f} [{b[v][1]:+.4f},{b[v][2]:+.4f}]' for v in VARS})
        print('   W vs SAFE   ', {v: f'{bd[v][0]:+.4f} [{bd[v][1]:+.4f},{bd[v][2]:+.4f}]' for v in VARS})
        print('   chosen folds', [{k: (round(float(v), 3) if k == 't' else v) for k, v in pols[i].items()} for i in chosen.values()])
    d1, d2, d3, w = g.gains(fr, D)
    print('\nSAFE alone:', {v: round(float(g.gains(fr, Ds[None])[3][v][0]), 4) for v in VARS})
    top = pd.DataFrame(pols); top['d1'], top['d2'] = d1, d2
    for v in VARS: top['W_' + v] = w[v]
    print('\ntop in-sample adaptive policies (medium):'); print(top.sort_values('W_medium', ascending=False).head(10).round(4).to_string())
    for tol in (-0.002, -0.005):
        ok = (top.d1 >= tol) & (top.d2 >= tol)
        print(f'in-sample best with d_c1,d_c2 >= {tol} (medium):'); print(top[ok].sort_values('W_medium', ascending=False).head(6).round(4).to_string())
    print('share of molecules with p>=t, by class, for t=0.5123/0.6502:', {c: [round(float((p[mk & (fr.cls == c)] >= t).mean()), 3) for t in (0.5123, 0.6502)] for c in (1, 2, 3)})
    M.assign(p=p).to_parquet(Path(a.out) / ('next_mol_p_ext.parquet' if a.ext else 'next_mol_p.parquet'))


if __name__ == '__main__':
    main()
