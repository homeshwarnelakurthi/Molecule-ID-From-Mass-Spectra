"""Exact merged-list simulation of the class-3 generated-candidate gate (5-fold CV thresholds).

For every holdout molecule the real final top-25 is built: DB list (v7 stage-2 ranking, oof_stage2_frag_analog.csv) with
generated ik14s inserted after the first K entries, deduplicated by ik14 (a generated structure that equals a DB entry just
moves that entry up), then the rank of the true answer is read off. "Answer" is decided with the official metric
(match flags from gate2_match.py; DB answer entries are identified through the official per-molecule rr of the v7 run).

Class 3 is evaluated under the strict / medium / lenient generation variants; class 1/2 generation is unfiltered
(one 'all' variant in gen_all.parquet, so it is used once, not three times).
Thresholds are chosen by 5-fold CV on solution_meta.fold: objective = medium weighted gain, constraint class1 and class2
deltas >= -0.002 on the training folds, otherwise the policy 'none'.

Prep (once):  python -I scripts/class3/gate2_prep.py data/holdout_lenient/gate2 ; python -I scripts/class3/gate2_match.py data/holdout_lenient/gate2 12
Run:          python -I scripts/class3/gate_sim2.py [--out data/holdout_lenient/gate2]
"""
import argparse
import itertools
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
SH = {1: 0.28, 2: 0.20, 3: 0.52}
VARS = ['strict', 'medium', 'lenient']
TOPN = 12
FEATS = ['lib_s', 'lib1', 'n_lib', 'n_db', 'n_seed', 'db_s', 'steps', 'fp_ll', 'gz', 'fz', 'gr', 'gap', 'in_base', 'in_db',
         'm_libmax', 'm_margin', 'm_ncand', 'm_hitmax', 'm_nmod', 'm_ngen', 'm_lead_fp_gap']


# ------------------------------------------------------------------ data
def load(out):
    out = Path(out)
    sol = pd.read_csv(ROOT / 'data/holdout/solution_meta.csv').set_index('molecule_id')
    B = pd.read_parquet(out / 'base_v7.parquet')
    A = pd.read_parquet(out / 'gen_agg.parquet')
    F = pd.read_parquet(out / 'feats_slim.parquet')
    C = pickle.load(open(out / 'match_cache.pkl', 'rb'))
    pm = pd.read_csv(ROOT / 'kaggle_pkg/out_holdout_eval_pf2/per_molecule_stage2_frag_analog.csv').set_index('molecule_id').rr
    H = pd.read_parquet(ROOT / 'kaggle_pkg_analog/out_v2/analog_hits_all.parquet', columns=['molecule_id', 'mcos', 'mod'])
    return sol, B, A, F, C, pm, H


def mol_features(F, H, sol):
    """Molecule-level gate features (first-stage ranking and analog hits)."""
    g = F.groupby('molecule_id', sort=False)
    lead = g.head(1).set_index('molecule_id')
    second = g.nth(1).set_index('molecule_id')
    m = pd.DataFrame({'m_libmax': lead.lib_max, 'm_ncand': g.size().astype(float),
                      'm_margin': (lead.model_score - second.model_score.reindex(lead.index)).fillna(9.0),
                      'm_lead_fp': lead.fp_ll})
    m['m_hitmax'] = H.groupby('molecule_id').mcos.max().reindex(m.index).fillna(0)
    hh = H[H['mod'].fillna('') != '']
    m['m_nmod'] = hh[hh.mcos >= 0.7].groupby('molecule_id').size().reindex(m.index).fillna(0)
    return m.reindex(sol.index)


def build_units(sol, B, A, F, C, pm, H):
    mf = mol_features(F, H, sol)
    cls = sol.sim_class
    # generated candidates: normalised scores, pool
    A = A.copy()
    A['in_db'] = pd.MultiIndex.from_frame(A[['molecule_id', 'ik14']]).isin(pd.MultiIndex.from_frame(F[['molecule_id', 'ik14']])).astype(float)
    grp = A.groupby(['molecule_id', 'variant'], sort=False)
    A['gz'] = (A.gen_score - grp.gen_score.transform('mean')) / (grp.gen_score.transform('std') + 1e-6)
    A['fz'] = (A.fp_ll - grp.fp_ll.transform('mean')) / (grp.fp_ll.transform('std') + 1e-6)
    A['m_ngen'] = grp.gen_score.transform('size').astype(float)
    A = A.sort_values(['molecule_id', 'variant', 'gen_score'], ascending=[True, True, False])
    A['gr'] = A.groupby(['molecule_id', 'variant'], sort=False).cumcount() + 1
    nxt = A.groupby(['molecule_id', 'variant'], sort=False).gen_score.shift(-1)
    A['gap'] = (A.gen_score - nxt).fillna(0)
    pool = pd.concat([A[A.gr <= TOPN], A[(A.in_db == 0)].groupby(['molecule_id', 'variant'], sort=False).head(TOPN)])
    pool = pool.drop_duplicates(['molecule_id', 'variant', 'ik14']).sort_values(['molecule_id', 'variant', 'gen_score'], ascending=[True, True, False])
    ca, ch, cc = C['ans'], C['hac'], C['canon']

    def is_ans(m, s, ik_eq):
        return bool(ik_eq or (ch.get(s) in ca[m][1] and cc.get(s) in ca[m][0]))
    pool['is_ans'] = [is_ans(m, s, a) for m, s, a in zip(pool.molecule_id, pool.smiles, pool.answer)]
    # base lists
    bl = {m: d.sort_values('r').ik14.tolist() for m, d in B.groupby('molecule_id')}
    aik = {}
    for m in sol.index:
        s = set()
        if cls[m] != 3:
            s.add(sol.at[m, 'ik14'])
        if pm.get(m, 0) > 0:
            s.add(bl[m][int(round(1 / pm[m])) - 1])
        aik[m] = s
    # confidence at the gate (first-stage leader, as in gen_tier.insert)
    pool = pool.join(mf[['m_libmax', 'm_margin', 'm_ncand', 'm_hitmax', 'm_nmod']], on='molecule_id')
    pool['m_lead_fp_gap'] = pool.fp_ll - pool.molecule_id.map(mf.m_lead_fp)
    pool['in_base'] = [float(ik in set(bl[m][:25])) for m, ik in zip(pool.molecule_id, pool.ik14)]
    units = {}
    for (m, v), d in pool.groupby(['molecule_id', 'variant'], sort=False):
        units[(m, v)] = d
    return units, bl, aik, mf, pool


class Unit:
    __slots__ = ('m', 'cls', 'base', 'aik', 'conf', 'ik', 'ans', 'X', 'cols', 'rr0')


def make_units(sol, bl, aik, mf, pool_units):
    out = {}
    cls = sol.sim_class
    colidx = {c: i for i, c in enumerate(FEATS)}
    for m in sol.index:
        vs = VARS if cls[m] == 3 else ['all']
        for v in vs:
            u = Unit()
            u.m, u.cls, u.base, u.aik = m, int(cls[m]), bl[m], aik[m]
            u.conf = bool((mf.at[m, 'm_libmax'] >= 0.7) or (mf.at[m, 'm_margin'] >= 0.5))
            d = pool_units.get((m, v))
            if d is None:
                u.ik, u.ans, u.X = [], np.zeros(0, bool), np.zeros((0, len(FEATS)))
            else:
                u.ik, u.ans, u.X = d.ik14.tolist(), d.is_ans.to_numpy(bool), d[FEATS].to_numpy(float)
            u.rr0 = merged_rr(u, 0, [])[0]
            out[(m, v)] = u
    return out


def merged_rr(u, K, ins):
    """Merged top-25 list: base[:K] + inserted (dedup by ik14) + rest of base. Returns (rr, n_inserted, n_ins_answer)."""
    head = u.base[:K]
    seen = set(head)
    chosen = []
    for j in ins:
        ik = u.ik[j]
        if ik not in seen:
            chosen.append(j)
            seen.add(ik)
    # rest: base entries not already placed
    placed = set(head) | {u.ik[j] for j in chosen}
    lst = list(head) + [u.ik[j] for j in chosen] + [ik for ik in u.base[K:] if ik not in placed]
    lst = lst[:25]
    ansik = set(u.aik) | {u.ik[j] for j in range(len(u.ik)) if u.ans[j]}
    rr = 0.0
    for r, ik in enumerate(lst, 1):
        if ik in ansik:
            rr = 1.0 / r
            break
    nh = sum(1 for j in chosen if u.ans[j])
    return rr, len(chosen), nh


# ------------------------------------------------------------------ policies
def rule_select(u, p):
    a, zmin, smax, g = p['a'], p['z'], p['smax'], p['g']
    X = u.X
    if not len(X):
        return []
    ok = (X[:, 0] >= a) & (X[:, 8] >= zmin) & (X[:, 6] <= smax)
    return list(np.flatnonzero(ok)[:g])        # pool is sorted by gen_score


def apply_policy(u, p, probs=None):
    if p['kind'] == 'none' or not len(u.ik):
        return u.rr0, 0, 0
    if p['kind'] == 'rule':
        ins = rule_select(u, p)
    else:                                       # verifier probability
        pr = probs[id(u)]
        o = np.argsort(-pr)
        ins = [j for j in o if pr[j] >= p['tau']][:p['g']]
    if not ins:
        return u.rr0, 0, 0
    K = p['khi'] if u.conf else p['klo']
    return merged_rr(u, K, ins)


def rule_grid():
    out = [dict(kind='none')]
    for a, z, s, kh, kl, g in itertools.product([0, 0.7, 0.8, 0.9], [-9, 1, 2, 3], [2, 1], [3, 5, 25], [1, 2, 3], [1, 2, 3]):
        out.append(dict(kind='rule', a=a, z=z, smax=s, khi=kh, klo=kl, g=g))
    return out


def always_policy():
    return dict(kind='rule', a=-1, z=-99, smax=9, khi=3, klo=2, g=3)


def verifier_grid():
    out = [dict(kind='none')]
    for tau, kh, kl, g in itertools.product([0.02, 0.04, 0.06, 0.08, 0.1, 0.15, 0.2, 0.3, 0.5], [3, 5, 25], [1, 2, 3], [1, 2, 3]):
        out.append(dict(kind='ver', tau=tau, khi=kh, klo=kl, g=g))
    return out


# ------------------------------------------------------------------ evaluation
def eval_policies(units, pols, probs=None):
    """rr matrix per policy: dict key -> (n_pol,) arrays; plus insertion counts."""
    keys = list(units)
    R = np.zeros((len(pols), len(keys)))
    NI = np.zeros_like(R)
    NH = np.zeros_like(R)
    for j, k in enumerate(keys):
        u = units[k]
        for i, p in enumerate(pols):
            R[i, j], NI[i, j], NH[i, j] = apply_policy(u, p, probs)
    return keys, R, NI, NH


class Frame:
    """Index helpers over unit keys."""
    def __init__(self, keys, sol):
        self.keys = keys
        self.m = np.array([k[0] for k in keys])
        self.v = np.array([k[1] for k in keys])
        self.cls = sol.sim_class.reindex(self.m).to_numpy()
        self.fold = sol.fold.reindex(self.m).to_numpy()

    def mask(self, cls, var=None, folds=None):
        k = self.cls == cls
        if cls == 3 and var is not None:
            k &= self.v == var
        if folds is not None:
            k &= np.isin(self.fold, folds)
        return k


def gains(fr, D, folds=None):
    """D: (n_pol, n_units) delta rr -> per-class mean deltas and weighted gain per variant."""
    d1 = D[:, fr.mask(1, folds=folds)].mean(1)
    d2 = D[:, fr.mask(2, folds=folds)].mean(1)
    d3 = {v: D[:, fr.mask(3, v, folds)].mean(1) for v in VARS}
    return d1, d2, d3, {v: SH[1] * d1 + SH[2] * d2 + SH[3] * d3[v] for v in VARS}


def cv_choose(fr, D, pols, tol=-0.002, obj='medium'):
    """5-fold CV: choose per held-out fold the policy maximising `obj` gain on the training folds s.t. d1,d2 >= tol."""
    chosen = {}
    Dcv = np.zeros(D.shape[1])
    for f in range(5):
        tr = [x for x in range(5) if x != f]
        d1, d2, d3, w = gains(fr, D, tr)
        ok = (d1 >= tol) & (d2 >= tol)
        s = np.where(ok, w[obj], -9)
        i = int(np.argmax(s))
        chosen[f] = i
        te = fr.fold == f
        Dcv[te] = D[i, te]
    return chosen, Dcv


def boot(fr, d, n=2000, seed=0):
    """Class-stratified paired bootstrap of the weighted gain for each variant. d: (n_units,) delta."""
    rng = np.random.default_rng(seed)
    out = {}
    g = {c: d[fr.mask(c)] for c in (1, 2)}
    for v in VARS:
        g3 = d[fr.mask(3, v)]
        bs = np.empty(n)
        for b in range(n):
            bs[b] = sum(SH[c] * rng.choice(g[c], len(g[c])).mean() for c in (1, 2)) + SH[3] * rng.choice(g3, len(g3)).mean()
        pt = sum(SH[c] * g[c].mean() for c in (1, 2)) + SH[3] * g3.mean()
        out[v] = (pt, *np.percentile(bs, [2.5, 97.5]))
    return out


def row(fr, name, d, ni, nh, extra=None):
    b = boot(fr, d)
    r = dict(policy=name, d_c1=d[fr.mask(1)].mean(), d_c2=d[fr.mask(2)].mean())
    for v in VARS:
        r[f'd_c3_{v}'] = d[fr.mask(3, v)].mean()
        r[f'W_{v}'] = b[v][0]
        r[f'CI_{v}'] = f'[{b[v][1]:+.4f},{b[v][2]:+.4f}]'
    for c in (1, 2, 3):
        k = fr.mask(c, 'medium')
        r[f'share_ins_c{c}'] = (ni[k] > 0).mean()
    k3 = fr.mask(3, 'medium')
    r['share_ins_all'] = np.mean([(ni[fr.mask(c, 'medium')] > 0).mean() for c in (1, 2, 3)])
    # precision of inserted candidates (all classes pooled, medium for class 3)
    km = fr.mask(1) | fr.mask(2) | fr.mask(3, 'medium')
    r['prec_ins'] = nh[km].sum() / max(ni[km].sum(), 1)
    r['ins_per_mol'] = ni[km].sum() / km.sum()
    if extra:
        r.update(extra)
    return r


# ------------------------------------------------------------------ verifier
def fit_lgb(Xtr, ytr, w=None, seed=0):
    import lightgbm as lgb
    return lgb.LGBMClassifier(n_estimators=250, learning_rate=0.04, num_leaves=8, min_child_samples=40, subsample=0.8,
                              subsample_freq=1, colsample_bytree=0.8, reg_lambda=5.0, random_state=seed, verbose=-1).fit(Xtr, ytr, sample_weight=w)


def stack(units, keys, train_filter):
    Xs, ys, ws = [], [], []
    for k in keys:
        u = units[k]
        if not train_filter(k, u) or not len(u.ik):
            continue
        Xs.append(u.X)
        ys.append(u.ans.astype(int))
        ws.append(np.full(len(u.ik), 1.0))
    return np.vstack(Xs), np.concatenate(ys), np.concatenate(ws)


def verifier_probs(units, fr, keys, inner=True):
    """Out-of-fold probabilities. Returns {fold_outer: {id(unit): p}} where for the outer held-out fold the model is trained
    on the other folds (class 3 rows: medium variant only; class 1/2: the unfiltered rows), and for the training folds
    (used to choose tau) probabilities come from inner 4-fold models, so thresholds are never tuned on fitted data."""
    sol_fold = {k: int(fr.fold[i]) for i, k in enumerate(keys)}
    P = {}                                      # outer f -> dict
    for f in range(5):
        tr = [x for x in range(5) if x != f]
        pf = {}
        # outer-test probabilities
        Xtr, ytr, w = stack(units, keys, lambda k, u: sol_fold[k] in tr and (u.cls != 3 or k[1] == 'medium'))
        mdl = fit_lgb(Xtr, ytr, w)
        for k in keys:
            if sol_fold[k] == f and len(units[k].ik):
                pf[id(units[k])] = mdl.predict_proba(units[k].X)[:, 1]
        # inner OOF for training folds
        for g in tr:
            tr2 = [x for x in tr if x != g]
            Xi, yi, wi = stack(units, keys, lambda k, u: sol_fold[k] in tr2 and (u.cls != 3 or k[1] == 'medium'))
            mi = fit_lgb(Xi, yi, wi)
            for k in keys:
                if sol_fold[k] == g and len(units[k].ik):
                    pf[id(units[k])] = mi.predict_proba(units[k].X)[:, 1]
        P[f] = pf
    return P


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=str(ROOT / 'data/holdout_lenient/gate2'))
    ap.add_argument('--no-verifier', action='store_true')
    ap.add_argument('--tol', type=float, default=-0.002, help='max tolerated class-1/2 delta (negative)')
    ap.add_argument('--tag', default='')
    a = ap.parse_args()
    sol, B, A, F, C, pm, H = load(a.out)
    pu, bl, aik, mf, pool = build_units(sol, B, A, F, C, pm, H)
    units = make_units(sol, bl, aik, mf, pu)
    keys = list(units)
    fr = Frame(keys, sol)
    base = np.array([units[k].rr0 for k in keys])
    print('base rr per class', {c: round(base[fr.mask(c, 'medium')].mean(), 4) for c in (1, 2, 3)}, flush=True)
    print('pool size per unit (median)', np.median([len(units[k].ik) for k in keys]),
          'class3 answers in pool (medium)', sum(units[k].ans.any() for k in keys if k[1] == 'medium' and units[k].cls == 3), flush=True)

    rows = []
    # reference: no generation / always insert
    none = dict(kind='none')
    al = always_policy()
    for nm, p in [('always-insert (K=3 conf else 2, g=3)', al)]:
        _, R, NI, NH = eval_policies(units, [p])
        rows.append(row(fr, nm, R[0] - base, NI[0], NH[0]))
    # rule grid
    pols = rule_grid()
    _, R, NI, NH = eval_policies(units, pols)
    D = R - base
    chosen, Dcv = cv_choose(fr, D, pols, tol=a.tol)
    ni_cv = np.zeros(len(keys)); nh_cv = np.zeros(len(keys))
    for f, i in chosen.items():
        te = fr.fold == f
        ni_cv[te], nh_cv[te] = NI[i, te], NH[i, te]
    rows.append(row(fr, 'RULE gate (5-fold CV thresholds)', Dcv, ni_cv, nh_cv, {'cv_choice': json.dumps([pols[i] for i in chosen.values()])}))
    # full-data best rule under the same constraint (deployment choice)
    d1, d2, d3, w = gains(fr, D)
    ok = (d1 >= a.tol) & (d2 >= a.tol)
    ibest = int(np.argmax(np.where(ok, w['medium'], -9)))
    print('deployment rule policy', pols[ibest], flush=True)
    rows.append(row(fr, 'rule, best on all data (in-sample, optimistic)', D[ibest], NI[ibest], NH[ibest], {'params': json.dumps(pols[ibest])}))
    # Pareto listing of in-sample rule policies
    top = pd.DataFrame(pols)
    top['d1'], top['d2'] = d1, d2
    for v in VARS:
        top['W_' + v] = w[v]
    top['share'] = [(NI[i, fr.mask(1) | fr.mask(2)] > 0).mean() for i in range(len(pols))]
    top.sort_values('W_medium', ascending=False).head(25).to_csv(Path(a.out) / f'rule_top{a.tag}.csv', index=False)
    top[(top.d1 >= a.tol) & (top.d2 >= a.tol)].sort_values('W_medium', ascending=False).head(15).to_csv(Path(a.out) / f'rule_top_safe{a.tag}.csv', index=False)
    # verifier
    if not a.no_verifier:
        P = verifier_probs(units, fr, keys)
        vp = verifier_grid()
        # evaluate each outer fold: tau chosen on training folds (inner OOF probs), applied to held-out with outer-model probs
        Dv = {}; NIv = {}; NHv = {}
        probs_by_fold = {}
        for f in range(5):
            tr = [x for x in range(5) if x != f]
            pf = P[f]
            sub = [k for k in keys if len(units[k].ik)]
            # training-fold deltas for the grid
            ukeys_tr = {k: units[k] for k in keys if fr.fold[keys.index(k)] in tr} if False else None
            probs_by_fold[f] = pf
        # compute full delta matrix per outer fold using that fold's probabilities (train folds: inner OOF; test fold: outer model)
        Dcv_v = np.zeros(len(keys)); ni_v = np.zeros(len(keys)); nh_v = np.zeros(len(keys)); chosen_v = {}
        kidx = {k: i for i, k in enumerate(keys)}
        for f in range(5):
            pf = P[f]
            Rf = np.zeros((len(vp), len(keys))); NIf = np.zeros_like(Rf); NHf = np.zeros_like(Rf)
            for j, k in enumerate(keys):
                u = units[k]
                for i, p in enumerate(vp):
                    Rf[i, j], NIf[i, j], NHf[i, j] = apply_policy(u, p, pf)
            Df = Rf - base
            tr = [x for x in range(5) if x != f]
            d1v, d2v, d3v, wv = gains(fr, Df, tr)
            okv = (d1v >= a.tol) & (d2v >= a.tol)
            i = int(np.argmax(np.where(okv, wv['medium'], -9)))
            chosen_v[f] = vp[i]
            te = fr.fold == f
            Dcv_v[te], ni_v[te], nh_v[te] = Df[i, te], NIf[i, te], NHf[i, te]
        rows.append(row(fr, 'VERIFIER gate (LightGBM, nested CV)', Dcv_v, ni_v, nh_v, {'cv_choice': json.dumps(list(chosen_v.values()))}))
        np.save(Path(a.out) / f'Dcv_verifier{a.tag}.npy', Dcv_v)
    np.save(Path(a.out) / f'Dcv_rule{a.tag}.npy', Dcv)
    R_ = pd.DataFrame(rows)
    pd.set_option('display.width', 300, 'display.max_columns', 40, 'display.max_colwidth', 400)
    R_.to_csv(Path(a.out) / f'gate_results{a.tag}.csv', index=False)
    print(R_.drop(columns=[c for c in ('cv_choice', 'params') if c in R_]).round(4).T.to_string())
    for c in ('cv_choice', 'params'):
        if c in R_:
            print(c, R_[c].tolist())


if __name__ == '__main__':
    main()
