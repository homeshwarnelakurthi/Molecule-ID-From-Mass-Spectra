"""FF1 formula-first ranking (research/ttt_model_designs.md, pre-registered 2026-12-07 ~17:56 UTC): diagnostic + 5-fold
CV over the E2FF100 dumps.

key s_c = z100(blend)_c + lambda * log p(g_c) + w * z_g(ff)_c ; p(g) = conditional-logit formula posterior.

python scripts/analysis/ff1_cv.py <ff1_prep.json> <dump_top100.json> [more dumps...] -> prints, writes ff1_cv.json next to
the prep file."""
import json
import os
import sys

import numpy as np
from scipy.optimize import minimize

CW = {1: 0.28, 2: 0.20}
LAMS = [0, .1, .2, .3, .5, .75, 1, 1.5, 2, 3, np.inf]
WS = [0, .1, .2, .3, .5, .75, 1, 1.5]
GUARDS = [('none', None), ('lock1', None)] + [('margin', t) for t in (.05, .1, .2, .3, .5)]
FEATS = ['lpv', 'lours', 'lsb', 'best', 'size', 'appm', 'sppm', 'expl', 'ffmax', 'ffmean']
FEATS_NOFF = FEATS[:-2]


def z(v):
    v = np.asarray(v, float); s = v.std()
    return (v - v.mean()) / s if s > 0 else v * 0.0


def lse(x):
    x = np.asarray(x, float); m = x.max(); return m + np.log(np.exp(x - m).sum())


def build(D, P):
    mols = []
    for mid in sorted(D):
        d, p = D[mid], P[mid]
        n = len(d['keys'])
        f = [x if x else f'?{i}' for i, x in enumerate(p['formula'][:n])]
        gs = list(dict.fromkeys(f)); gi = np.array([gs.index(x) for x in f])
        zb = z(d['blend']); zf = z(d['ff']); ff = np.asarray(d['ff'], float)
        pvv = np.maximum(np.asarray(d['pv'], float), 1e-12); ou = np.maximum(np.asarray(d['ours'], float), 1e-12)
        X = np.zeros((len(gs), len(FEATS)))
        zg = np.zeros(n)
        for g in range(len(gs)):
            m = gi == g; fe = p['fe'].get(gs[g], {})
            X[g] = [np.log(pvv[m].sum()), np.log(ou[m].sum()), lse(zb[m]), np.log1p(np.where(m)[0][0]), np.log(m.sum()),
                    abs(fe.get('ppm', np.nan)), fe.get('ppm', np.nan), fe.get('expl', np.nan), zf[m].max(), zf[m].mean()]
            if m.sum() > 1 and ff[m].std() > 0: zg[m] = (ff[m] - ff[m].mean()) / ff[m].std()
        for j in range(X.shape[1]):                       # missing evidence -> molecule mean (neutral in the softmax)
            bad = ~np.isfinite(X[:, j])
            if bad.any(): X[bad, j] = np.nanmean(X[:, j]) if (~bad).any() else 0.0
        ans = d['ans']; ak = d['keys'].index(ans) if ans in d['keys'] else -1
        af = p.get('ans_formula'); ag = gs.index(af) if af in gs else -1
        mols.append(dict(mid=mid, cls=d['sim_class'], keys=d['keys'], ans=ans, ak=ak, ag=ag, gi=gi, X=X, zb=zb, zg=zg,
                         ff=ff, pv=pvv, blend=np.asarray(d['blend'], float), gs=gs, af=af))
    return mols


def fit_clogit(mols, idx, cols, l2=1.0):
    tr = [mols[i] for i in idx if mols[i]['ag'] >= 0 and len(mols[i]['gs']) > 1]
    Xa = np.vstack([m['X'][:, cols] for m in tr]); mu = Xa.mean(0); sd = Xa.std(0) + 1e-9
    Xs = [(m['X'][:, cols] - mu) / sd for m in tr]; ys = [m['ag'] for m in tr]

    def nll(th):
        tot = l2 * (th ** 2).sum(); g = 2 * l2 * th
        for X, y in zip(Xs, ys):
            s = X @ th; s = s - s.max(); e = np.exp(s); pr = e / e.sum()
            tot -= s[y] - np.log(e.sum()); g -= X[y] - pr @ X
        return tot, g
    th = minimize(nll, np.zeros(len(cols)), jac=True, method='L-BFGS-B').x
    return th, mu, sd


def post(m, model, cols):
    th, mu, sd = model
    s = ((m['X'][:, cols] - mu) / sd) @ th; s = s - s.max()
    return s - np.log(np.exp(s).sum())               # log p(g)


def rr(keys, ans):
    k = keys[:25]; return 1.0 / (k.index(ans) + 1) if ans in k else 0.0


def rerank(m, lp, lam, w, guard):
    keys = m['keys']; n = len(keys)
    if (lam == 0 and w == 0) or n < 2: return keys[:40]
    g, t = guard
    if g == 'margin':
        pvs = np.sort(m['pv'])[::-1]
        if pvs[0] - pvs[1] >= t: return keys[:40]
    within = m['zb'] + w * m['zg']
    if np.isinf(lam):
        grank = np.empty(len(lp)); grank[np.argsort(-lp, kind='mergesort')] = np.arange(len(lp))
        s = -1e3 * grank[m['gi']] + within
    else:
        s = within + lam * lp[m['gi']]
    if g == 'lock1':
        o = [0] + [1 + i for i in np.argsort(-s[1:], kind='mergesort')]
    else:
        o = list(np.argsort(-s, kind='mergesort'))
    return [keys[i] for i in o][:40]


def diagnostic(mols, lpo):
    out = {}
    for c in (1, 2, 'all'):
        S = [m for m in mols if c == 'all' or m['cls'] == c]
        n = len(S)
        r = dict(n=n, ans_key_in_list=np.mean([m['ak'] >= 0 for m in S]), ans_formula_in_list=np.mean([m['ag'] >= 0 for m in S]),
                 n_formulas_median=float(np.median([len(m['gs']) for m in S])),
                 single_formula_lists=np.mean([len(m['gs']) == 1 for m in S]),
                 top1_formula=np.mean([m['gi'][0] == m['ag'] for m in S]))
        for k in (10, 25, 100):
            for nm, w in (('pv', lambda m: m['pv']), ('softmax_blend', lambda m: np.exp(m['zb']))):
                hit = []
                for m in S:
                    kk = min(k, len(m['keys'])); s = np.bincount(m['gi'][:kk], weights=w(m)[:kk], minlength=len(m['gs']))
                    hit.append(int(np.argmax(s)) == m['ag'])
                r[f'sum_{nm}_top{k}'] = np.mean(hit)
        r['clogit_oof_top1'] = np.mean([int(np.argmax(lpo[m['mid']])) == m['ag'] for m in S])
        r['clogit_oof_p_ans_mean'] = np.mean([np.exp(lpo[m['mid']][m['ag']]) if m['ag'] >= 0 else 0 for m in S])
        # answer formula group share of the list / of the top 25
        r['ans_group_size_median'] = float(np.median([(m['gi'] == m['ag']).sum() for m in S if m['ag'] >= 0]))
        # within the answer's formula group (answer in list): reciprocal rank inside the group
        W = [m for m in S if m['ak'] >= 0]
        def grr(m, s):
            g = m['gi'] == m['gi'][m['ak']]; ii = np.where(g)[0]
            o = ii[np.argsort(-s[ii], kind='mergesort')]; return 1.0 / (list(o).index(m['ak']) + 1)
        r['within_n'] = len(W)
        r['within_group_size_median'] = float(np.median([(m['gi'] == m['gi'][m['ak']]).sum() for m in W]))
        r['within_mrr_blend'] = np.mean([grr(m, m['zb']) for m in W])
        r['within_mrr_pv'] = np.mean([grr(m, np.log(m['pv'])) for m in W])
        r['within_mrr_ff'] = np.mean([grr(m, m['ff']) for m in W])
        for w in (0.5, 1.0, 2.0):
            r[f'within_mrr_blend+{w}ff'] = np.mean([grr(m, m['zb'] + w * m['zg']) for m in W])
        # oracle-formula ceilings (MRR@25 over all molecules of the class; answers outside the list score 0)
        base = np.mean([rr(m['keys'], m['ans']) for m in S])
        def oracle(m, w):
            if m['ag'] < 0: return 0.0
            ii = np.where(m['gi'] == m['ag'])[0]
            o = ii[np.argsort(-(m['zb'][ii] + w * m['zg'][ii]), kind='mergesort')]
            return rr([m['keys'][i] for i in o], m['ans'])
        r['mrr25_blend'] = base
        for w in (0, 0.5, 1.0, 2.0):
            r[f'mrr25_oracle_formula_w{w}'] = np.mean([oracle(m, w) for m in S])
        out[str(c)] = {k: (round(float(v), 4) if isinstance(v, (float, np.floating)) else v) for k, v in r.items()}
    return out


def main():
    P = json.load(open(sys.argv[1]))
    D = {}
    for p in sys.argv[2:]: D.update(json.load(open(p)))
    mols = build(D, P)
    mids = [m['mid'] for m in mols]
    cls = np.array([m['cls'] for m in mols])
    base = np.array([rr(m['keys'], m['ans']) for m in mols])
    print(f'{len(mols)} molecules; base blend MRR c1 {base[cls == 1].mean():.4f} c2 {base[cls == 2].mean():.4f}', flush=True)
    rng = np.random.default_rng(2026)           # same folds as e2ff100_cv.py
    fold = np.zeros(len(mids), int)
    for c in (1, 2):
        ii = np.where(cls == c)[0]; rng.shuffle(ii); fold[ii] = np.arange(len(ii)) % 5
    allidx = np.arange(len(mols))
    pol = [(l, w, g) for l in LAMS for w in WS for g in GUARDS]

    def evalR(lps):   # lps: list of log-posterior arrays per molecule -> policies x molecules delta
        return np.array([[rr(rerank(m, lp, l, w, g), m['ans']) for m, lp in zip(mols, lps)] for (l, w, g) in pol]) - base[None]

    def wdelta(dl, idx):
        return sum(CW[c] * dl[:, idx[cls[idx] == c]].mean(1) for c in (1, 2))

    arms = {'primary': (FEATS, None), 'lam0_ff_within_only': (FEATS, lambda p: p[0] == 0),
            'w0_formula_prior_only': (FEATS, lambda p: p[1] == 0), 'clogit_noFF_feats': (FEATS_NOFF, None)}
    results = {}; diag = None; coefs = {}
    cache = {}
    for arm, (feats, filt) in arms.items():
        cols = [FEATS.index(f) for f in feats]
        key = tuple(cols)
        if key not in cache:
            outer_lp = [None] * len(mols); inner = {}
            for f in range(5):
                tr = allidx[fold != f]
                mdl = fit_clogit(mols, tr, cols)
                for i in allidx[fold == f]: outer_lp[i] = post(mols[i], mdl, cols)
                lp_in = [None] * len(mols)
                for g in range(5):
                    if g == f: continue
                    mg = fit_clogit(mols, allidx[(fold != f) & (fold != g)], cols)
                    for i in allidx[fold == g]: lp_in[i] = post(mols[i], mg, cols)
                for i in allidx[fold == f]: lp_in[i] = outer_lp[i]   # placeholder (never used for selection)
                inner[f] = lp_in
            full = fit_clogit(mols, allidx, cols)
            coefs[arm] = dict(zip(feats, map(lambda x: round(float(x), 4), full[0])))
            dl_out = evalR(outer_lp)
            dl_in = {f: evalR(inner[f]) for f in range(5)}
            cache[key] = (outer_lp, dl_out, dl_in)
            print(f'  {arm}: posteriors + policy table done', flush=True)
        outer_lp, dl_out, dl_in = cache[key]
        if diag is None:
            diag = diagnostic(mols, {m['mid']: lp for m, lp in zip(mols, outer_lp)})
        allowed = np.array([True if filt is None else bool(filt(p)) for p in pol])
        oof = np.zeros(len(mols)); picks = []
        for f in range(5):
            tr = allidx[fold != f]; te = allidx[fold == f]
            sc = np.where(allowed, wdelta(dl_in[f], tr), -np.inf)
            b = int(np.argmax(sc)); picks.append(pol[b]); oof[te] = dl_out[b, te]
        c1, c2 = oof[cls == 1].mean(), oof[cls == 2].mean(); wt = CW[1] * c1 + CW[2] * c2
        i1, i2 = np.where(cls == 1)[0], np.where(cls == 2)[0]
        brng = np.random.default_rng(7); bs = []
        for _ in range(4000):
            a = brng.choice(i1, len(i1)); b = brng.choice(i2, len(i2))
            x1, x2 = oof[a].mean(), oof[b].mean(); bs.append((x1, x2, CW[1] * x1 + CW[2] * x2))
        ci = np.percentile(np.array(bs), [2.5, 97.5], axis=0)
        sc_full = np.where(allowed, wdelta(dl_out, allidx), -np.inf)   # outer-posterior in-sample (reference)
        bf = int(np.argmax(sc_full))
        results[arm] = dict(oof=dict(c1=c1, c2=c2, weighted=wt),
                            ci=dict(c1=list(ci[:, 0]), c2=list(ci[:, 1]), weighted=list(ci[:, 2])),
                            wins_losses={f'c{c}': [int((oof[cls == c] > 0).sum()), int((oof[cls == c] < 0).sum())] for c in (1, 2)},
                            fold_picks=[[str(l), w, g[0], g[1]] for l, w, g in picks],
                            best_insample_policy=[str(pol[bf][0]), pol[bf][1], *pol[bf][2]],
                            best_insample=dict(c1=float(dl_out[bf][cls == 1].mean()), c2=float(dl_out[bf][cls == 2].mean()),
                                               weighted=float(sc_full[bf])))
        results[arm]['gate_pass'] = bool(wt >= 0.005 and ci[0, 2] > 0 and c1 >= -0.002)
        print(arm, json.dumps(results[arm]), flush=True)
    # reference in-sample curves for the primary posteriors (not for selection)
    _, dl_out, _ = cache[tuple(range(len(FEATS)))]
    curves = {}
    for g in GUARDS:
        for l in LAMS:
            curves[f'{g[0]}{"" if g[1] is None else g[1]}|lam{l}'] = [
                [round(float(dl_out[pol.index((l, w, g))][cls == c].mean()), 4) for c in (1, 2)] for w in WS]
    out = dict(n=len(mols), base=dict(c1=float(base[cls == 1].mean()), c2=float(base[cls == 2].mean())),
               diagnostic=diag, clogit_coefs_full=coefs, arms=results, curves_insample_c1c2_by_w=curves, WS=WS)
    print(json.dumps(dict(diagnostic=diag, coefs=coefs), indent=1))
    json.dump(out, open(os.path.join(os.path.dirname(os.path.abspath(sys.argv[1])), 'ff1_cv.json'), 'w'), indent=1,
              default=float)


if __name__ == '__main__':
    main()
