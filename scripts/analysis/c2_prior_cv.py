"""C2P gate (research/ttt_model_designs.md, pre-registered 2026-12-07 ~18:00 UTC): structure-only natural-product /
chemistry prior on the Engine-2 top-100 blend list, key = z100(blend) + sum_k w_k f_k, with a class-1 guard. Policy
(arm, weights, guard) chosen by 5-fold CV over molecules (stratified by class, seed 2026 = e2ff100_cv.py folds) on
0.28*dc1 + 0.20*dc2; all reported numbers out-of-fold; also reported on the NP subset (answer in COCONUT or LOTUS).

python scripts/analysis/c2_prior_cv.py data/work/c2p_feats.parquet data/work/c2p_answers.csv <dump_top100.json ...>
-> prints + writes data/work/c2p_cv.json"""
import itertools
import json
import os
import sys

import numpy as np
import pandas as pd

CW = {1: 0.28, 2: 0.20}
WS = [-1, -.75, -.5, -.3, -.2, -.1, -.05, 0, .05, .1, .2, .3, .5, .75, 1]
G3 = [0, .1, .2, .3, .5]
GUARDS = [('none', None), ('lock1', None), ('margin', .1), ('margin', .3)]


def z(v):
    v = np.asarray(v, float); s = v.std()
    return (v - v.mean()) / s if s > 0 else v * 0.0


def rr(keys, ans):
    k = keys[:25]
    return 1.0 / (k.index(ans) + 1) if ans in k else 0.0


def build_policies():
    P = []   # (arm, {feature: weight}, guard)
    single = {'A1_np': ['np'], 'A2_npl': ['npl'], 'A3_halsp': ['hal', 'sp'], 'A4_cx': ['cx'], 'A5_pcl': ['pcl'],
              'A6_chl': ['chl']}
    for g in GUARDS:
        for arm, fs in single.items():
            for w in WS:
                if w == 0: continue
                P.append((arm, {f: w for f in fs}, g))
        for a, b, c in itertools.product(G3, G3, G3):
            if a == b == c == 0: continue
            P.append(('A7_combo', {'np': a, 'npl': b, 'hal': -c}, g))
    return [('base', {}, GUARDS[0])] + P


def rerank(m, F, wts, guard):
    keys = m['keys']
    if not wts or len(keys) < 2: return keys[:40]
    g, t = guard
    if g == 'margin':
        pv = np.sort(np.asarray(m['pv']))[::-1]
        if pv[0] - pv[1] >= t: return keys[:40]
    s = z(m['blend'])
    for f, w in wts.items():
        s = s + w * F[f]
    if g == 'lock1':
        o = [0] + [1 + i for i in np.argsort(-s[1:], kind='mergesort')]
    else:
        o = list(np.argsort(-s, kind='mergesort'))
    return [keys[i] for i in o][:40]


def main():
    feats = pd.read_parquet(sys.argv[1]); ansd = pd.read_csv(sys.argv[2], dtype={'mid': str})
    D = {}
    for p in sys.argv[3:]: D.update(json.load(open(p)))
    mids = sorted(D)
    npans = dict(zip(ansd.mid, ansd['np']))
    FM = {}
    for mid, g in feats.groupby('mid'):
        g = g.sort_values('pos')
        FM[mid] = dict(np=g['np'].values, pcl=g.pcl.values, chl=g.chl.values, hal=g.hal.values, sp=g.sp.values,
                       npl=z(g.npl.values), cx=z(g.cx.values))
        assert len(g) == len(D[mid]['keys'])
    cls = np.array([D[m]['sim_class'] for m in mids])
    isnp = np.array([bool(npans[m]) for m in mids])
    reach = np.array([D[m]['ans'] in D[m]['keys'][:100] for m in mids])
    pol = build_policies()
    R = np.array([[rr(rerank(D[m], FM[m], w, g), D[m]['ans']) for m in mids] for (_, w, g) in pol])
    base = R[0]; dl = R - base[None]
    print(f'{len(mids)} molecules ({(cls == 1).sum()} c1, {(cls == 2).sum()} c2; c2 NP {int(isnp[cls == 2].sum())}, '
          f'c2 answer in top-100 {int(reach[cls == 2].sum())}); {len(pol)} policies; base MRR c1 '
          f'{base[cls == 1].mean():.4f} c2 {base[cls == 2].mean():.4f} c2-NP {base[(cls == 2) & isnp].mean():.4f}', flush=True)

    def wdelta(idx, rows=slice(None)):
        return sum(CW[c] * dl[rows][:, idx[cls[idx] == c]].mean(1) for c in (1, 2))

    rng = np.random.default_rng(2026)
    fold = np.zeros(len(mids), int)
    for c in (1, 2):
        ii = np.where(cls == c)[0]; rng.shuffle(ii); fold[ii] = np.arange(len(ii)) % 5
    arms = sorted(set(p[0] for p in pol) - {'base'})
    subsets = {'primary': np.arange(len(pol))}
    subsets.update({a: np.array([0] + [i for i, p in enumerate(pol) if p[0] == a]) for a in arms})
    out = dict(n=len(mids), n_c1=int((cls == 1).sum()), n_c2=int((cls == 2).sum()), n_c2_np=int(((cls == 2) & isnp).sum()),
               n_c2_reach=int(((cls == 2) & reach).sum()),
               base=dict(c1=float(base[cls == 1].mean()), c2=float(base[cls == 2].mean()),
                         c2_np=float(base[(cls == 2) & isnp].mean())), arms={})
    i1, i2 = np.where(cls == 1)[0], np.where(cls == 2)[0]
    i2n = np.where((cls == 2) & isnp)[0]; i1n = np.where((cls == 1) & isnp)[0]
    for name, rows in subsets.items():
        oof = np.zeros(len(mids)); picks = []
        for f in range(5):
            tr = np.where(fold != f)[0]; te = np.where(fold == f)[0]
            b = int(rows[np.argmax(wdelta(tr, rows))])
            picks.append(pol[b]); oof[te] = dl[b, te]
        bs = []
        brng = np.random.default_rng(7)
        for _ in range(4000):
            a = brng.choice(i1, len(i1)); b = brng.choice(i2, len(i2)); c = brng.choice(i2n, len(i2n))
            c1 = oof[a].mean(); c2 = oof[b].mean()
            bs.append((c1, c2, CW[1] * c1 + CW[2] * c2, oof[c].mean()))
        bs = np.array(bs); lo, hi = np.percentile(bs, [2.5, 97.5], axis=0)
        c1 = oof[i1].mean(); c2 = oof[i2].mean(); w = CW[1] * c1 + CW[2] * c2; c2n = oof[i2n].mean()
        full = int(rows[np.argmax(wdelta(np.arange(len(mids)), rows))])
        r = dict(c1=c1, c2=c2, weighted=w, c2_np=c2n, c1_np=oof[i1n].mean(), c2_nonnp=oof[np.setdiff1d(i2, i2n)].mean(),
                 ci_c1=[lo[0], hi[0]], ci_c2=[lo[1], hi[1]], ci_w=[lo[2], hi[2]], ci_c2_np=[lo[3], hi[3]],
                 picks=[(p[0], p[1], list(p[2])) for p in picks], full_pick=(pol[full][0], pol[full][1], list(pol[full][2])),
                 full_insample=dict(c1=float(dl[full, i1].mean()), c2=float(dl[full, i2].mean()),
                                    c2_np=float(dl[full, i2n].mean())))
        r['gate'] = bool(w >= 0.005 and lo[2] > 0 and c1 >= -0.002 and c2n >= 0) if name == 'primary' else None
        out['arms'][name] = {k: (float(v) if isinstance(v, (float, np.floating)) else
                                 [float(x) for x in v] if k.startswith('ci') else v) for k, v in r.items()}
        print(f'{name:10s} OOF c1 {c1:+.4f} [{lo[0]:+.4f},{hi[0]:+.4f}]  c2 {c2:+.4f} [{lo[1]:+.4f},{hi[1]:+.4f}]  '
              f'W {w:+.4f} [{lo[2]:+.4f},{hi[2]:+.4f}]  c2-NP {c2n:+.4f} [{lo[3]:+.4f},{hi[3]:+.4f}]  '
              f'c2-nonNP {r["c2_nonnp"]:+.4f}  c1-NP {r["c1_np"]:+.4f}', flush=True)
        print(f'           folds: {[(p[0], p[1], p[2][0] if p[2][1] is None else p[2]) for p in picks]}', flush=True)
        print(f'           full-data pick {r["full_pick"]} in-sample {r["full_insample"]}', flush=True)
    print('GATE (primary):', 'PASS' if out['arms']['primary']['gate'] else 'FAIL', flush=True)
    dst = os.path.join(os.path.dirname(sys.argv[1]), 'c2p_cv.json')
    json.dump(out, open(dst, 'w'), indent=1, default=str)
    print('wrote', dst)


if __name__ == '__main__':
    main()
