"""E2FF100 gate (research/ttt_model_designs.md, pre-registered 2026-12-06 ~14:35 UTC): FragFormer re-rank of the
Engine-2 top-100 blend list, key = z100(blend) + w * z100(ff), with a class-1 guard; (w, guard) chosen by 5-fold CV
over molecules (stratified by class) on the weighted delta 0.28*dc1 + 0.20*dc2; all reported numbers out-of-fold.

python scripts/analysis/e2ff100_cv.py <dump_top100.json> [more shards...]  -> prints + writes e2ff100_cv.json next to
the first dump."""
import json
import os
import sys

import numpy as np

W_GRID = [round(0.1 * i, 1) for i in range(21)]
GUARDS = [('none', None), ('lock1', None)] + [('margin', t) for t in (0.05, 0.1, 0.2, 0.3, 0.5)]
CW = {1: 0.28, 2: 0.20}


def z(v):
    v = np.asarray(v, float); s = v.std()
    return (v - v.mean()) / s if s > 0 else v * 0.0


def rr(keys, ans):
    k = keys[:25]
    return 1.0 / (k.index(ans) + 1) if ans in k else 0.0


def rerank(m, w, guard):
    keys = m['keys']
    if w == 0 or 'ff' not in m or len(keys) < 2: return keys[:40]
    g, t = guard
    if g == 'margin':
        pv = np.sort(np.asarray(m['pv']))[::-1]
        if pv[0] - pv[1] >= t: return keys[:40]
    s = z(m['blend']) + w * z(m['ff'])
    if g == 'lock1':
        o = [0] + [1 + i for i in np.argsort(-s[1:], kind='mergesort')]
    else:
        o = list(np.argsort(-s, kind='mergesort'))
    return [keys[i] for i in o][:40]


def main():
    D = {}
    for p in sys.argv[1:]: D.update(json.load(open(p)))
    mids = sorted(D)
    cls = np.array([D[m]['sim_class'] for m in mids])
    base = np.array([rr(D[m]['keys'], D[m]['ans']) for m in mids])
    print(f'{len(mids)} molecules; base blend MRR c1 {base[cls == 1].mean():.4f} c2 {base[cls == 2].mean():.4f}; '
          f'ff present {sum("ff" in D[m] for m in mids)}')
    pol = [(w, g) for w in W_GRID for g in GUARDS]
    R = np.array([[rr(rerank(D[m], w, g), D[m]['ans']) for m in mids] for (w, g) in pol])   # policies x molecules
    dl = R - base[None]

    def wdelta(idx):
        return sum(CW[c] * dl[:, idx[cls[idx] == c]].mean(1) for c in (1, 2))

    rng = np.random.default_rng(2026)
    fold = np.zeros(len(mids), int)
    for c in (1, 2):
        ii = np.where(cls == c)[0]; rng.shuffle(ii); fold[ii] = np.arange(len(ii)) % 5
    oof = np.zeros(len(mids)); picks = []
    for f in range(5):
        tr = np.where(fold != f)[0]; te = np.where(fold == f)[0]
        best = int(np.argmax(wdelta(tr)))   # ties -> first (smallest w, simplest guard)
        picks.append(pol[best]); oof[te] = dl[best, te]

    def stats(d):
        c1 = d[cls == 1].mean(); c2 = d[cls == 2].mean(); return c1, c2, CW[1] * c1 + CW[2] * c2

    pt = stats(oof)
    i1, i2 = np.where(cls == 1)[0], np.where(cls == 2)[0]
    bs = []   # stratified paired bootstrap over molecules
    for _ in range(4000):
        a = rng.choice(i1, len(i1)); b = rng.choice(i2, len(i2))
        c1 = oof[a].mean(); c2 = oof[b].mean(); bs.append((c1, c2, CW[1] * c1 + CW[2] * c2))
    bs = np.array(bs)
    ci = np.percentile(bs, [2.5, 97.5], axis=0)
    full = int(np.argmax(wdelta(np.arange(len(mids)))))
    out = dict(n=len(mids), base=dict(c1=float(base[cls == 1].mean()), c2=float(base[cls == 2].mean())),
               oof=dict(c1=pt[0], c2=pt[1], weighted=pt[2]),
               ci=dict(c1=list(ci[:, 0]), c2=list(ci[:, 1]), weighted=list(ci[:, 2])),
               fold_picks=[[w, g[0], g[1]] for w, g in picks], full_pick=[pol[full][0], *pol[full][1]],
               full_pick_insample=dict(zip(('c1', 'c2', 'weighted'), map(float, stats(dl[full])))),
               wins_losses={f'c{c}': [int((oof[cls == c] > 0).sum()), int((oof[cls == c] < 0).sum())] for c in (1, 2)})
    gate = pt[2] >= 0.005 and ci[0, 2] > 0 and pt[0] >= -0.002
    out['gate_pass'] = bool(gate)
    # reference curves (in-sample, not for selection): weighted delta per w for each guard
    out['curves'] = {f'{g[0]}{"" if g[1] is None else g[1]}': [round(float(wdelta(np.arange(len(mids)))[pol.index((w, g))]), 5) for w in W_GRID] for g in GUARDS}
    print(json.dumps(out, indent=1))
    json.dump(out, open(os.path.join(os.path.dirname(os.path.abspath(sys.argv[1])), 'e2ff100_cv.json'), 'w'), indent=1)


if __name__ == '__main__':
    main()
