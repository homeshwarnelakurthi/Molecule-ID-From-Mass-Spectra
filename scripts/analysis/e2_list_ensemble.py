"""Offline holdout test: rank-fusion ensemble of our Engine-2 ranker variants (blend lists, 1,217 holdout molecules).
Answer key = the key at the answer's rank in any list where it was found. Paired bootstrap vs the fpnet2 base list."""
import json, itertools, sys
import numpy as np, pandas as pd
B = 'kaggle_pkg/out_casmi26-engine2-eval-{}/eval/'
V = {'base': 'ours', 'ff': 'ours-ff', 'molset': 'ours-molset', 'x2': 'ours-x2'}
L, P = {}, {}
for n, s in V.items():
    L[n] = json.load(open(B.format(s) + 'lists_ours.json'))
    p = pd.read_csv(B.format(s) + 'per_molecule_ours.csv'); P[n] = p[p.list == 'blend'].set_index('molecule_id')
mids = sorted(set.intersection(*[set(l) for l in L.values()]))
cls = P['base'].sim_class.to_dict()
ans = {}
for m in mids:
    for n in V:
        r = P[n].loc[m, 'rank'] if m in P[n].index else 0
        if r and r == r and int(r) > 0 and int(r) <= len(L[n][m]['keys']):
            ans[m] = L[n][m]['keys'][int(r) - 1]; break
def rr(keys, a):
    k = keys[:25]; return 1.0 / (k.index(a) + 1) if a in k else 0.0
def fuse(m, names, w=None, K=3.0):
    sc = {}
    for i, n in enumerate(names):
        for r, k in enumerate(L[n][m]['keys'][:60]):
            sc[k] = sc.get(k, 0.0) + (1 if w is None else w[i]) / (K + r)
    return sorted(sc, key=lambda k: -sc[k])
def score(fn):
    return np.array([rr(fn(m), ans[m]) if m in ans else 0.0 for m in mids])
c = np.array([cls[m] for m in mids])
def summ(x):
    return {k: round(float(x[c == k].mean()), 4) for k in (1, 2)}
def wdelta(x, y, nb=4000, seed=0):
    d1, d2 = (x - y)[c == 1], (x - y)[c == 2]; rng = np.random.default_rng(seed); bs = []
    for _ in range(nb):
        bs.append(0.28 * rng.choice(d1, len(d1)).mean() + 0.20 * rng.choice(d2, len(d2)).mean())
    return round(0.28 * d1.mean() + 0.20 * d2.mean(), 4), np.round(np.percentile(bs, [2.5, 97.5]), 4).tolist()
base = score(lambda m: L['base'][m]['keys'])
print('n', len(mids), 'answers', len(ans), 'base', summ(base))
for n in V:
    s = score(lambda m, n=n: L[n][m]['keys']); print('single', n, summ(s), wdelta(s, base))
for r in (2, 3, 4):
    for names in itertools.combinations(V, r):
        for K in (1.0, 3.0, 10.0):
            s = score(lambda m: fuse(m, names, K=K)); print('rrf', names, 'K', K, summ(s), wdelta(s, base))
