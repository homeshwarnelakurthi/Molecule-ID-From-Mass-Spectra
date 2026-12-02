"""Open "is this derivative a reported structure" prior for the virtual NP tier (replaces ishankarnick/casmi26-vtlp).

Data (all from our own tier build, scripts/vt/build_vt.py, i.e. the pool = train + COCONUT + LOTUS, Ozer's v2 pool):
  POSITIVES  vt_pos_*: one-step derivatives of pool structures that ARE themselves pool structures (stereo-free canonical
             SMILES match). Leave-one-out by construction: the row's own pool membership is the label, never a feature;
             only the transforms that reach it and how many other pool parents reach it are features.
  NEGATIVES  a uniform random sample of the tier rows (one-step derivatives that are not pool structures).
Features: cheap stereo-free descriptors computed at build time (vt_desc.npy, names vt_desc_names.json, exact mass left out
so the prior does not encode the mass distribution), the 45 transform bits (vt_tfmask), ln(1+n_parents), number of
transforms, O/C, N/C, heteroatom fraction.
Model: LightGBM binary, 80/20 random holdout for early stopping and the reported AUC (also mass-decile-matched AUC),
then refit on everything at the best iteration.
Output: vt_lp_own.npy, one float16 per tier row (same order as vt_mass.npy) = log-odds the row is a reported structure.
  --scale pop  (default) log-odds at the tier's own prevalence (positives / tier rows): the sampling offset is removed.
  --scale bal  log-odds of the balanced-sample model, shifted by --shift.
plus vt_prior_metrics.json and the model text (vt_prior_lgb.txt).
"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np

NT = 45


def feats(desc, tf, npar, names):
    D = np.asarray(desc, np.float32)
    keep = [i for i, n in enumerate(names) if n != 'mass']
    ix = {n: i for i, n in enumerate(names)}
    tf = np.asarray(tf, np.uint64)
    bits = ((tf[:, None] >> np.arange(NT, dtype=np.uint64)[None, :]) & np.uint64(1)).astype(np.float32)
    C = np.maximum(D[:, ix['nC']], 1.0); H = np.maximum(D[:, ix['heavy']], 1.0)
    extra = np.stack([np.log1p(np.asarray(npar, np.float32)), bits.sum(1), D[:, ix['nO']] / C, D[:, ix['nN']] / C,
                      (H - D[:, ix['nC']]) / H], 1)
    return np.concatenate([D[:, keep], bits, extra], 1)


def feat_names(names, tf_names):
    return [f'd_{n}' for n in names if n != 'mass'] + [f'tf_{n}' for n in tf_names] + ['ln1p_npar', 'n_tf', 'O_C', 'N_C', 'hetero_frac']


def auc(y, p):
    from sklearn.metrics import roc_auc_score
    return float(roc_auc_score(y, p))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--vt', required=True); ap.add_argument('--out', required=True)
    ap.add_argument('--neg_ratio', type=float, default=3.0); ap.add_argument('--max_neg', type=int, default=4_000_000)
    ap.add_argument('--scale', default='pop'); ap.add_argument('--shift', type=float, default=0.0)
    ap.add_argument('--rounds', type=int, default=1500); ap.add_argument('--threads', type=int, default=0)
    a = ap.parse_args()
    import lightgbm as lgb
    t0 = time.time(); L = lambda f: os.path.join(a.vt, f)
    names = json.load(open(L('vt_desc_names.json'))); tfn = json.load(open(L('vt_tf_names.json'))); assert len(tfn) == NT
    Pd, Pt, Pn, Pm = (np.load(L(f'vt_pos_{k}.npy')) for k in ('desc', 'tfmask', 'npar', 'mass'))
    Td, Tt, Tn, Tm = (np.load(L(f'vt_{k}.npy'), mmap_mode='r') for k in ('desc', 'tfmask', 'npar', 'mass'))
    nP, nT = len(Pm), len(Tm)
    nN = int(min(a.max_neg, a.neg_ratio * nP, nT))
    rng = np.random.default_rng(0)
    neg = np.sort(rng.choice(nT, nN, replace=False))
    X = np.concatenate([feats(Pd, Pt, Pn, names), feats(Td[neg], Tt[neg], Tn[neg], names)])
    y = np.r_[np.ones(nP), np.zeros(nN)].astype(np.float32)
    mass = np.r_[Pm, np.asarray(Tm[neg])]
    print(f'positives {nP}, tier rows {nT}, negatives sampled {nN}, features {X.shape[1]} ({time.time()-t0:.0f}s)', flush=True)
    va = rng.random(len(y)) < 0.2
    fn = feat_names(names, tfn)
    prm = dict(objective='binary', learning_rate=0.05, num_leaves=63, min_data_in_leaf=200, feature_fraction=0.8,
               bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0, verbose=-1, num_threads=a.threads or os.cpu_count() or 4, seed=0)
    dtr = lgb.Dataset(X[~va], y[~va], feature_name=fn, free_raw_data=False); dva = lgb.Dataset(X[va], y[va], reference=dtr)
    m = lgb.train(prm, dtr, a.rounds, valid_sets=[dva], callbacks=[lgb.early_stopping(50), lgb.log_evaluation(100)])
    pv = m.predict(X[va], raw_score=True)
    A = auc(y[va], pv)
    # mass-matched: AUC inside mass deciles (a window ranks rows of one mass, so this is the relevant number)
    q = np.quantile(mass[va], np.linspace(0, 1, 11)); b = np.clip(np.searchsorted(q, mass[va], 'right') - 1, 0, 9)
    Ab = [auc(y[va][b == k], pv[b == k]) for k in range(10) if 0 < y[va][b == k].sum() < (b == k).sum()]
    # transform-only baseline (what the vt_runner TF_LOGODDS table encodes) for reference
    base = [i for i, f in enumerate(fn) if f.startswith('tf_') or f in ('ln1p_npar', 'n_tf')]
    mb = lgb.train({**prm, 'num_leaves': 31}, lgb.Dataset(X[~va][:, base], y[~va]), 300)
    Abase = auc(y[va], mb.predict(X[va][:, base], raw_score=True))
    imp = sorted(zip(fn, m.feature_importance('gain')), key=lambda t: -t[1])[:15]
    print(f'holdout AUC {A:.4f} | mass-decile AUC mean {np.mean(Ab):.4f} (min {np.min(Ab):.4f}) | transforms+npar only {Abase:.4f} | '
          f'best iter {m.best_iteration} ({time.time()-t0:.0f}s)', flush=True)
    print('top gain', [(f, round(float(g))) for f, g in imp], flush=True)
    bi = max(int(m.best_iteration or a.rounds), 50)
    mf = lgb.train(prm, lgb.Dataset(X, y, feature_name=fn), bi)
    mf.save_model(os.path.join(a.out, 'vt_prior_lgb.txt'))
    off = float(np.log(nN / nT)) if a.scale == 'pop' else float(a.shift)
    out = np.empty(nT, np.float16); CH = 2_000_000
    for s in range(0, nT, CH):
        e = min(nT, s + CH)
        out[s:e] = (mf.predict(feats(Td[s:e], Tt[s:e], Tn[s:e], names), raw_score=True) + off).astype(np.float16)
        if (s // CH) % 5 == 0:
            print(f'  predicted {e}/{nT} ({time.time()-t0:.0f}s)', flush=True)
    np.save(os.path.join(a.out, 'vt_lp_own.npy'), out)
    o32 = out.astype(np.float32)
    st = dict(n_pos=nP, n_tier=nT, n_neg=nN, holdout_auc=A, mass_decile_auc_mean=float(np.mean(Ab)), mass_decile_auc_min=float(np.min(Ab)),
              transforms_npar_only_auc=Abase, best_iter=bi, scale=a.scale, offset=off,
              lp_mean=float(o32.mean()), lp_sd=float(o32.std()), lp_pct=[float(x) for x in np.percentile(o32[::97], [1, 5, 25, 50, 75, 95, 99])],
              top_gain=[(f, float(g)) for f, g in imp], secs=time.time() - t0)
    json.dump(st, open(os.path.join(a.out, 'vt_prior_metrics.json'), 'w'), indent=1)
    print('prior done', {k: v for k, v in st.items() if k != 'top_gain'}, flush=True)


if __name__ == '__main__':
    main()
