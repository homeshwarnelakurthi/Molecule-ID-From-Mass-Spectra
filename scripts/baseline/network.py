"""Test-set molecular-network rerank (applied last, on the final top-25 SMILES lists).

Query molecules are linked when their pooled spectra (same adduct, [M+H]+ / [M-H]-) have modified cosine >= TAU with
>= MIN_PEAKS matched peaks. Each candidate c of molecule a gains
    N(c) = sum_{neighbour b} w_ab^4 * sum_j p_j * Tanimoto(c, top_j(b)),   p_j ~ 1/j over b's top-5
and the list is re-sorted by z(-log rank) + LAM * z(N). Molecules without neighbours keep their order.
Recipe of the public 0.492 notebook (mathleteutd, "N-1c"); implementation is ours.

rerank(lists, queries, lam=LAM, holdout_fix=False) -> (dict molecule_id -> reordered SMILES list, stats)
"""
import time

import numpy as np
import pandas as pd

TAU, MIN_PEAKS, LAM, TOP_PEAKS, TOPN, TOL = 0.6, 6, 0.35, 120, 5, 0.0101
ADDUCTS = {'[M+H]+': ('positive', 1.007276), '[M-H]-': ('negative', -1.007276)}


def log(msg):
    print(f'[network] {msg}', flush=True)


def pooled_spectra(q):
    """molecule -> {mode: (mz, it, prec)}; spectra of one adduct pooled (0.01 rounding, top peaks, sqrt, L2)."""
    out = {}
    for (mid, add), g in q[q.adduct.isin(ADDUCTS)].groupby(['molecule_id', 'adduct']):
        prec = float(np.median(g.precursor_mz))
        mz = np.concatenate([np.asarray(x, float) for x in g.ms2_mzs])
        it = np.concatenate([np.asarray(x, float) / (np.max(x) if len(x) and np.max(x) > 0 else 1) for x in g.ms2_normalized_intensities])
        keep = mz < prec - 1.5
        mz, it = np.round(mz[keep], 2), it[keep]
        if len(mz) < MIN_PEAKS:
            continue
        s = pd.Series(it).groupby(mz).sum()
        s = s.nlargest(TOP_PEAKS).sort_index()
        v = np.sqrt(s.to_numpy())
        out.setdefault(mid, {})[ADDUCTS[add][0]] = (s.index.to_numpy(float), v / np.linalg.norm(v), prec)
    return out


def _mcos(a, b):
    qmz, qit, qp = a
    lmz, lit, lp = b
    diff = qmz[:, None] - lmz[None, :]
    d = qp - lp
    m = (np.abs(diff) <= TOL) | (np.abs(diff - d) <= TOL)
    i, j = np.nonzero(m)
    if len(i) < MIN_PEAKS:
        return 0.0, 0
    sc = qit[i] * lit[j]
    o = np.argsort(-sc)
    ui, uj, tot, n = set(), set(), 0.0, 0
    for k in o:
        if i[k] in ui or j[k] in uj:
            continue
        ui.add(i[k]); uj.add(j[k]); tot += sc[k]; n += 1
    return tot, n


def edges(spec, prefilter=30):
    """Modified-cosine links between molecules (binned-cosine prefilter to `prefilter` partners per molecule)."""
    import scipy.sparse as sp
    E = {}
    for mode in ('positive', 'negative'):
        ids = [m for m, d in spec.items() if mode in d]
        if len(ids) < 2:
            continue
        rows, cols, vals = [], [], []
        for r, m in enumerate(ids):
            mz, it, prec = spec[m][mode]
            c = np.minimum((mz / 0.01).round().astype(int), 200000)
            rows += [r] * len(c); cols += list(c); vals += list(it)
            nl = prec - mz                                       # neutral losses: shift-invariant prefilter
            c2 = 200001 + np.minimum((nl / 0.01).round().astype(int), 200000)
            rows += [r] * len(c2); cols += list(c2); vals += list(it)
        X = sp.csr_matrix((vals, (rows, cols)), shape=(len(ids), 400002))
        S = (X @ X.T).tocsr()
        done = set()
        for r in range(len(ids)):
            a, b = S.indptr[r], S.indptr[r + 1]
            js, ss = S.indices[a:b], S.data[a:b]
            for j in js[np.argsort(-ss)][:prefilter + 1]:
                pair = (min(r, j), max(r, j))
                if j == r or pair in done:
                    continue
                done.add(pair)
                s, n = _mcos(spec[ids[r]][mode], spec[ids[j]][mode])
                if s >= TAU and n >= MIN_PEAKS:
                    key = tuple(sorted((ids[r], ids[j])))
                    E[key] = max(E.get(key, 0.0), s)
    return E


def rerank(lists, queries, lam=LAM, holdout_fix=False):
    from rdkit import Chem, DataStructs, RDLogger
    from rdkit.Chem import rdFingerprintGenerator
    RDLogger.DisableLog('rdApp.*')
    t0 = time.time()
    q = queries
    if holdout_fix:                                    # holdout rows carry the enveda electron offset; harmless for links
        pass
    spec = pooled_spectra(q)
    E = edges(spec)
    nb = {}
    for (a, b), w in E.items():
        nb.setdefault(a, []).append((b, w))
        nb.setdefault(b, []).append((a, w))
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    fpc = {}

    def fp(s):
        if s not in fpc:
            m = Chem.MolFromSmiles(s)
            fpc[s] = gen.GetFingerprint(m) if m is not None else None
        return fpc[s]

    out, moved = {}, 0
    for mid, lst in lists.items():
        if mid not in nb or len(lst) < 2:
            out[mid] = lst
            continue
        N = np.zeros(len(lst))
        fps = [fp(s) for s in lst]
        for b, w in nb[mid]:
            lb = lists.get(b, [])[:TOPN]
            if not lb:
                continue
            p = 1 / np.arange(1, len(lb) + 1)
            p = p / p.sum()
            bf = [fp(s) for s in lb]
            for i, f in enumerate(fps):
                if f is None:
                    continue
                N[i] += w ** 4 * sum(pp * DataStructs.TanimotoSimilarity(f, g) for g, pp in zip(bf, p) if g is not None)
        base = -np.log(np.arange(1, len(lst) + 1))
        z = lambda x: (x - x.mean()) / (x.std() + 1e-9)
        sc = z(base) + lam * (z(N) if N.std() > 0 else 0)
        o = np.argsort(-sc, kind='stable')
        moved += int(o[0] != 0)
        out[mid] = [lst[i] for i in o]
    stats = dict(molecules=len(spec), edges=len(E), with_neighbours=len(nb), rank1_changed=moved, secs=round(time.time() - t0))
    log(str(stats))
    return out, stats
