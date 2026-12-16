"""Class-3 detector v2 (shift-free features) + position-adaptive insertion study.

v13a's detector (class3_next.md, Result A) lost 0.010 on the LB because several inputs mean something else on test
(test_duplicates.md): best analog cosine ~1.0, raw ranker-score scales (fold rankers on holdout vs the full ranker on
test), and DB-membership flags of the leader. v2 keeps only inputs whose meaning does not depend on those artefacts:

- ranker scores only as scale-free ratios of within-molecule gaps (invariant to any affine change of the score),
- forward-model (ICEBERG / GLACIER) and fragment evidence only as leader-vs-runner-up / leader-vs-best differences,
- generated-list statistics relative to the DB leader,
- no analog cosine, no COCONUT / LOTUS / PubChem / train membership flags, no popularity level.

Input: the 48-column molecule table that scripts/baseline/gen_tier3.build_features writes (same column names as
data/holdout_lenient/gate2/class3_feats_holdout.parquet and the v14 test dump). transform() maps it to FEATURES.
The feature list is defined once (FEATURES); M1 / M2 / M4 agreement columns are added by appending to EXTRA.

  python -I scripts/class3/detector_v2.py audit      # holdout vs v14 test shift table (raw and v2 features)
  python -I scripts/class3/detector_v2.py cv         # OOF detector + policy simulation vs SAFE (as class3_next.md)
  python -I scripts/class3/detector_v2.py fit --out DIR   # final model on all holdout units -> DIR/class3_detector_v2.txt + .json
"""
import argparse, itertools, json, sys
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'scripts/class3'))
GATE = ROOT / 'data/holdout_lenient/gate2'
HOLDOUT_TABLE = GATE / 'next_mol_p_ext.parquet'            # per unit (molecule, variant), raw 48 columns
TEST_TABLE = ROOT / 'kaggle_pkg/out_v14/class3_feats.parquet'  # visible test (enveda-180 copies): audit only
EPS = 1e-6

# ---------------------------------------------------------------- feature definition (single place)
DROPPED = {   # raw column -> reason (documented in research/class3_detector_v2.md)
    's0': 'raw ranker score level (fold vs full ranker scale)', 'gap13': 'raw score gap (scale)', 'gap15': 'raw score gap (scale)',
    'm_margin': 'raw score gap (scale)', 'm_lead_fp': 'fp log-likelihood level (scales with peaks/spectra)',
    'm_hitmax': 'analog cosine (exact duplicates on test)', 'm_nmod': 'analog-hit count (duplicates)',
    'L1_an_tc_w': 'analog', 'L1_an_tc_max': 'analog', 'L1_an_top_mcos': 'analog', 'L2_an_tc_w': 'analog',
    'L2_an_tc_max': 'analog', 'L2_an_top_mcos': 'analog',
    'lead_pc': 'DB membership', 'lead_tr': 'DB membership', 'lead_co': 'DB membership', 'lead_lo': 'DB membership',
    'ntr5': 'DB membership', 'L1_pop': 'popularity level (drug-like vs NP)', 'L2_pop': 'popularity level',
    'gen_best_libs': 'library similarity level of generated seeds (duplicates)', 'gen_top_libs': 'same',
    'gen_n_hi': 'count of lib_s >= 0.8 (duplicates)', 'gen_n_s1': 'same',
}
KEEP_RAW = ['m_libmax', 'mass', 'n_spectra', 'gen_top_gz', 'gen_top_steps', 'lead_fpcos']
DROPPED.update({
    'gen_ngen': 'generated-list size follows the number of library-analog seeds (duplicate-driven)',
    'gen_top_fpgap': 'raw fp log-likelihood gap (scale); used as a ratio to the leader log-likelihood',
    'gen_best_fpgap': 'same, used as a ratio',
})
# audit (2026-12-05): d_gen_libs (generated seed similarity vs leader) and d12_pop were the top shifted v2 inputs
# (adversarial importance 0.36 / 0.07) and are driven by duplicates / drug-like popularity -> removed.
EXTRA = []      # M1 / M2 / M4 agreement features go here later (columns must exist in the input table)


def transform(T):
    """Raw 48-column table -> shift-free FEATURES frame (same index)."""
    T = T.copy()
    f = pd.DataFrame(index=T.index)
    for c in KEEP_RAW:
        f[c] = T[c]
    g15 = T['gap15'].abs() + EPS
    f['r_margin'] = (T['m_margin'] / g15).clip(-5, 5)          # leader margin as a share of the top-5 spread
    f['r_gap13'] = (T['gap13'] / g15).clip(-5, 5)
    for a in ('frag_ei', 'frag_score', 'frag_top10', 'fwd_cos_max', 'fwd_gl_cos_max'):
        f[f'd12_{a}'] = T[f'L1_{a}'] - T[f'L2_{a}']                # leader vs runner-up, same spectra
    f['d_lead_best_fwd'] = T['L_lead_minus_best']
    f['d_lead_best_gl'] = T['L1_fwd_gl_cos_max'] - T['L_best_gl']
    lf = T['m_lead_fp'].abs() + EPS
    f['r_gen_top_fp'] = (T['gen_top_fpgap'] / lf).clip(-2, 2)      # generated top vs DB leader, relative to the leader's fit
    f['r_gen_best_fp'] = (T['gen_best_fpgap'] / lf).clip(-2, 2)
    for c in EXTRA:
        f[c] = T[c]
    return f


def features(T):
    f = transform(T)
    return f, list(f.columns)


LGB = dict(n_estimators=300, learning_rate=0.03, num_leaves=8, min_child_samples=30, subsample=0.8, subsample_freq=1,
           colsample_bytree=0.7, reg_lambda=5.0, verbose=-1)


def _lgb(seed=0):
    import lightgbm as lgb
    return lgb.LGBMClassifier(random_state=seed, **LGB)


# ---------------------------------------------------------------- audit
def adv_auc(H, T, cols, seed=0):
    """Holdout-vs-test adversarial classifier: 5-fold AUC and gain importances."""
    from sklearn.model_selection import StratifiedKFold
    from sklearn.metrics import roc_auc_score
    X = pd.concat([H[cols], T[cols]]).fillna(-1).to_numpy(float)
    y = np.r_[np.zeros(len(H)), np.ones(len(T))]
    P = np.zeros(len(y)); imp = np.zeros(len(cols))
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=seed).split(X, y):
        m = _lgb(seed).fit(X[tr], y[tr]); P[te] = m.predict_proba(X[te])[:, 1]
        imp += m.booster_.feature_importance('gain')
    return roc_auc_score(y, P), pd.Series(imp / imp.sum(), cols).sort_values(ascending=False)


def audit():
    from scipy.stats import ks_2samp
    Hu = pd.read_parquet(HOLDOUT_TABLE)
    H = Hu[[k[1] in ('all', 'medium') for k in Hu.index]].copy()   # one row per molecule
    H.index = [k[0] for k in H.index]
    T = pd.read_parquet(TEST_TABLE)
    raw = [c for c in T.columns if c != 'p']
    rows = []
    for c in raw:
        a, b = H[c].dropna(), T[c].dropna()
        ks = ks_2samp(a, b).statistic if len(a) and len(b) else np.nan
        rows.append(dict(feature=c, set='raw', ks=ks, h_mean=a.mean(), t_mean=b.mean(), h_med=a.median(), t_med=b.median(),
                         kept='drop: ' + DROPPED[c] if c in DROPPED else ('keep' if c in KEEP_RAW else 'used in v2 derived')))
    fh, cols = features(H); ft, _ = features(T)
    for c in cols:
        a, b = fh[c].dropna(), ft[c].dropna()
        rows.append(dict(feature=c, set='v2', ks=ks_2samp(a, b).statistic, h_mean=a.mean(), t_mean=b.mean(),
                         h_med=a.median(), t_med=b.median(), kept='v2'))
    A = pd.DataFrame(rows)
    auc_raw, imp_raw = adv_auc(H, T, raw)
    auc_v2, imp_v2 = adv_auc(fh, ft, cols)
    print(A.round(3).to_string(index=False))
    print(f'\nadversarial AUC holdout vs visible test: raw 48 = {auc_raw:.3f}, v2 = {auc_v2:.3f}')
    print('top raw importances:', imp_raw.head(8).round(3).to_dict())
    print('top v2 importances:', imp_v2.head(8).round(3).to_dict())
    # v2 without the leader-library level (the duplicate-driven feature that is still real chemistry on hidden test)
    c2 = [c for c in cols if c not in ('m_libmax',)]
    auc_v2b, imp_v2b = adv_auc(fh, ft, c2)
    print(f'adversarial AUC v2 without m_libmax = {auc_v2b:.3f}; top', imp_v2b.head(6).round(3).to_dict())
    A.to_csv(GATE / 'detector_v2_audit.csv', index=False)
    return A


# ---------------------------------------------------------------- CV + policy simulation
def cv(seeds=(0,)):
    import gate_sim2 as g
    from sklearn.metrics import roc_auc_score
    sol, B, A_, F, C, pm, H = g.load(GATE)
    pu, bl, aik, mf, pool = g.build_units(sol, B, A_, F, C, pm, H)
    units = g.make_units(sol, bl, aik, mf, pu); keys = list(units); fr = g.Frame(keys, sol)
    base = np.array([units[k].rr0 for k in keys])
    Hu = pd.read_parquet(HOLDOUT_TABLE).reindex(pd.MultiIndex.from_tuples(keys))
    assert Hu['mass'].notna().all(), 'holdout table does not cover all units'
    Xv2, cols = features(Hu)
    raw_ext = [c for c in Hu.columns if c != 'p']
    y = (fr.cls == 3).astype(int)
    n = {c: (fr.cls == c)[[v in ('all', 'medium') for v in fr.v]].sum() for c in (1, 2, 3)}
    w = np.array([g.SH[int(c)] / n[int(c)] for c in fr.cls]); w = w / w.mean()
    train_ok = np.array([(c != 3) or (v == 'medium') for c, v in zip(fr.cls, fr.v)])
    mk = np.array([v in ('all', 'medium') for v in fr.v])

    def oof(X, seed):
        X = X.fillna(-1).to_numpy(float); P = np.zeros(len(keys))
        for f in range(5):
            tr = (fr.fold != f) & train_ok
            P[fr.fold == f] = _lgb(seed).fit(X[tr], y[tr], sample_weight=w[tr]).predict_proba(X[fr.fold == f])[:, 1]
        return P

    safe = [g.apply_policy(units[k], g_safe()) for k in keys]
    Rs = np.array([s[0] for s in safe]); Ds = Rs - base
    res = {}
    for name, X in (('ext (Result A, raw 48)', Hu[raw_ext]), ('v2 shift-free', Xv2)):
        p = np.mean([oof(X, s) for s in seeds], axis=0)
        auc = roc_auc_score(fr.cls[mk] == 3, p[mk]); auc2 = roc_auc_score(fr.cls[mk & (fr.cls != 1)] == 3, p[mk & (fr.cls != 1)])
        print(f'\n##### {name}: OOF AUC c3-vs-rest {auc:.3f}  c3-vs-c2 {auc2:.3f}  median p by class',
              {c: round(float(np.median(p[mk & (fr.cls == c)])), 3) for c in (1, 2, 3)})
        # (a) probability threshold at holdout quantiles (as class3_next); (b) rank threshold: within-fold percentile of p
        prk = np.zeros_like(p)
        for f in range(5):
            s = fr.fold == f; ref = p[s & mk]
            prk[s] = np.searchsorted(np.sort(ref), p[s], side='right') / max(1, len(ref))
        for tname, pp, grid in (('prob t', p, np.quantile(p[mk], [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9])),
                                ('rank t (fraction fired = 1 - t)', prk, np.array([0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]))):
            pols = [dict(t=t, K=K, g=gg) for t, K, gg in itertools.product(grid, [0, 1, 2, 3, 5], [3, 5, 8, 12])]
            R = np.zeros((len(pols), len(keys)))
            for j, k in enumerate(keys):
                u = units[k]
                for i, pol in enumerate(pols):
                    if pp[j] >= pol['t'] and len(u.ik):
                        R[i, j] = g.merged_rr(u, pol['K'], list(range(min(pol['g'], len(u.ik)))))[0]
                    else:
                        R[i, j] = safe[j][0]
            D = R - base
            for tol in (-0.002, -0.005):
                chosen, Dcv = g.cv_choose(fr, D, pols, tol=tol)
                b = g.boot(fr, Dcv - Ds)
                d1, d2 = Dcv[fr.mask(1)].mean(), Dcv[fr.mask(2)].mean()
                d3 = {v: Dcv[fr.mask(3, v)].mean() for v in g.VARS}
                print(f'  [{tname}] tol {tol}: d_c1 {d1:+.4f} d_c2 {d2:+.4f} d_c3 s/m/l '
                      + ' '.join(f'{d3[v]:+.4f}' for v in g.VARS)
                      + ' | gain vs SAFE ' + ' '.join(f'{v[:3]} {b[v][0]:+.4f} [{b[v][1]:+.4f},{b[v][2]:+.4f}]' for v in g.VARS))
                print('      chosen per fold:', [{kk: (round(float(vv), 3) if kk == 't' else vv) for kk, vv in pols[i].items()}
                                                for i in chosen.values()])
                res[(name, tname, tol)] = dict(d1=d1, d2=d2, **{f'd3_{v}': d3[v] for v in g.VARS},
                                               **{f'vsSAFE_{v}': b[v] for v in g.VARS})
    sa = g.boot(fr, Ds)
    print('\nSAFE vs none:', {v: tuple(round(float(x), 4) for x in sa[v]) for v in g.VARS})
    return res


def g_safe():
    return dict(kind='rule', a=0.8, z=-99, smax=1, khi=3, klo=2, g=3)


# ---------------------------------------------------------------- final fit / apply
def fit(out, seed=0, fire_frac=None):
    """Fit on all holdout units (class 3: medium rows; class 1/2: unfiltered) and save model + sidecar."""
    import gate_sim2 as g
    sol = pd.read_csv(ROOT / 'data/holdout/solution_meta.csv').set_index('molecule_id')
    Hu = pd.read_parquet(HOLDOUT_TABLE)
    Hu = Hu[[k[1] in ('all', 'medium') for k in Hu.index]]
    cls = sol.sim_class.reindex([k[0] for k in Hu.index]).to_numpy()
    X, cols = features(Hu)
    n = {c: (cls == c).sum() for c in (1, 2, 3)}
    w = np.array([g.SH[int(c)] / n[int(c)] for c in cls]); w = w / w.mean()
    m = _lgb(seed).fit(X.fillna(-1).to_numpy(float), (cls == 3).astype(int), sample_weight=w)
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    m.booster_.save_model(str(out / 'class3_detector_v2.txt'))
    p = m.predict_proba(X.fillna(-1).to_numpy(float))[:, 1]
    json.dump(dict(features=cols, lgb=LGB, seed=seed, fire_frac=fire_frac, n_train=int(len(cls)),
                   policy='rank threshold: fire for the top fire_frac of test molecules by p; insert g generated rows after DB rank K'),
              open(out / 'class3_detector_v2.json', 'w'), indent=1)
    print('saved', out / 'class3_detector_v2.txt', 'features', len(cols), 'in-sample median p by class',
          {c: round(float(np.median(p[cls == c])), 3) for c in (1, 2, 3)})


def apply(T, model_path):
    """T: raw 48-column molecule table (gen_tier3.build_features). Returns p (index = molecules)."""
    import lightgbm as lgb
    side = json.load(open(str(model_path).replace('.txt', '.json')))
    X, cols = features(T)
    assert cols == side['features'], 'feature list differs from the fitted model'
    return pd.Series(lgb.Booster(model_file=str(model_path)).predict(X.fillna(-1).to_numpy(float)), index=T.index)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('cmd', choices=['audit', 'cv', 'fit'])
    ap.add_argument('--out', default=str(GATE)); ap.add_argument('--seeds', type=int, default=1)
    ap.add_argument('--fire-frac', type=float, default=None)
    a = ap.parse_args()
    if a.cmd == 'audit':
        audit()
    elif a.cmd == 'cv':
        cv(seeds=tuple(range(a.seeds)))
    else:
        fit(a.out, fire_frac=a.fire_frac)
