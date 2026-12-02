"""Mass-independent analog library search (modified cosine) + analog features.

For each query molecule, every query spectrum is searched against the whole library of the same polarity with a
fragment + neutral-loss binned prefilter (sparse matmul). The top `--pre` library spectra are then rescored with an
exact greedy modified cosine (a peak matches directly or shifted by the precursor difference). Results are aggregated
per library structure (max over query x library spectra) and annotated with
  dM  = M_query - M_struct
  mod = names of the modifications (single step or two-step combo) whose mass matches dM.

python -I scripts/class3/analog.py search --tag holdout_lenient --mols mols.txt --out hits.parquet --holdout
"""
import argparse
import itertools
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'scripts/baseline'))
import features as fe  # noqa: E402
from common import ADDUCTS, WORK  # noqa: E402

BIN = fe.BIN
NBINS = fe.NBINS

# neutral modification masses (monoisotopic, Da); '+X' means the query = analog + X
MODS = {
    'O': 15.994915, 'CH2': 14.015650, 'H2O': 18.010565, 'H2': 2.015650, 'CH2O': 30.010565, 'C2H2O': 42.010565,
    'hex': 162.052824, 'dhex': 146.057909, 'pent': 132.042259, 'glcA': 176.032088, 'C5H8': 68.062600,
    'SO3': 79.956815, 'CO2': 43.989829, 'malonyl': 86.000394, 'coum': 146.036779, 'caff': 162.031694,
    'fer': 176.047344, 'gall': 152.010959, 'C2H4': 28.031300, 'O2': 31.989829, 'CO': 27.994915,
}
SMALL = ['O', 'CH2', 'H2O', 'H2', 'CH2O', 'C2H2O', 'CO2', 'CO', 'C2H4']


def mod_table():
    """(name, delta) incl. sign, two-step combos of small mods (incl. dM = 0 isomerisations), glycoside +/- small."""
    rows = [('0', 0.0)]
    for k, v in MODS.items():
        rows += [('+' + k, v), ('-' + k, -v)]
    signed = [('+' + k, MODS[k]) for k in SMALL] + [('-' + k, -MODS[k]) for k in SMALL]
    for (a, x), (b, y) in itertools.combinations_with_replacement(signed, 2):
        rows.append((f'{a}{b}', x + y))
    for k in ['hex', 'dhex', 'pent', 'glcA']:
        for s, v in signed:
            rows.append((f'+{k}{s}', MODS[k] + v))
            rows.append((f'-{k}{s}', -MODS[k] + v))
    return rows


MOD_ROWS = mod_table()
MOD_D = np.array([d for _, d in MOD_ROWS])


def nsteps(name):
    return name.count('+') + name.count('-')


def match_mods(dM, M, ppm=10.0, floor=0.003):
    """All modification names whose delta matches dM, simplest first."""
    tol = max(floor, M * ppm * 1e-6)
    hit = np.flatnonzero(np.abs(MOD_D - dM) <= tol)
    return sorted({MOD_ROWS[i][0] for i in hit}, key=lambda s: (nsteps(s), s))


def load_lib(tag, cap=6, seed=0):
    d = WORK / tag
    meta = pd.read_parquet(d / 'lib_meta.parquet', columns=['struct_id', 'mode', 'adduct', 'M_obs', 'family'])
    z = np.load(d / 'lib_spec.npz')
    off = z['off']
    # cap spectra per (structure, polarity): prefer timsTOF, then random
    rng = np.random.default_rng(seed)
    meta['r'] = rng.random(len(meta)) + (meta.family.to_numpy() != 'timsTOF')
    keep = meta.sort_values('r').groupby(['struct_id', 'mode']).head(cap).index.sort_values().to_numpy()
    lens = np.diff(off)[keep]
    sel_off = np.concatenate([[0], np.cumsum(lens)])
    idx = np.repeat(off[keep], lens) + (np.arange(sel_off[-1]) - np.repeat(sel_off[:-1], lens))
    mz = z['mz'][idx]
    it = z['it'][idx]
    del z, idx
    meta = meta.loc[keep].reset_index(drop=True)
    n_, z_, d_ = zip(*[ADDUCTS[x] for x in meta.adduct])
    prec = (np.array(n_) * meta.M_obs.to_numpy() + np.array(d_)) / np.abs(np.array(z_))
    cols = np.minimum((mz / BIN).round().astype(np.int32), NBINS - 1)
    L = sp.csr_matrix((it, cols, sel_off), shape=(len(meta), NBINS))
    nl = np.repeat(prec, lens) - mz
    ncol = np.clip((nl / BIN).round(), 0, NBINS - 1).astype(np.int32)
    nval = np.where(nl > 0.5, it, 0).astype(np.float32)
    del nl, mz
    N = sp.csr_matrix((nval, ncol, sel_off), shape=(len(meta), NBINS))
    by_mode = {}
    for m in ['positive', 'negative']:
        rows = np.flatnonzero(meta['mode'].to_numpy() == m)
        by_mode[m] = (rows, L[rows], N[rows])
    del N
    return meta[['struct_id', 'mode', 'adduct', 'M_obs']], prec, L, by_mode


def _greedy(i, j, sc):
    o = np.argsort(-sc)
    ui, uj = set(), set()
    tot, n = 0.0, 0
    for k in o:
        a, b = i[k], j[k]
        if a in ui or b in uj:
            continue
        ui.add(a); uj.add(b); tot += sc[k]; n += 1
    return tot, n


def mod_cos(qmz, qit, qprec, lmz, lit, lprec, tol=0.011):
    """Greedy modified cosine on L2-normalised sqrt intensities -> (score, n_matched, plain cosine)."""
    diff = qmz[:, None] - lmz[None, :]
    m1 = np.abs(diff) <= tol
    d = qprec - lprec
    m = m1 | (np.abs(diff - d) <= tol) if abs(d) > tol else m1
    i, j = np.nonzero(m)
    if len(i) == 0:
        return 0.0, 0, 0.0
    tot, n = _greedy(i, j, qit[i] * lit[j])
    i1, j1 = np.nonzero(m1)
    plain = _greedy(i1, j1, qit[i1] * lit[j1])[0] if len(i1) else 0.0
    return float(tot), n, float(plain)


def search_molecule(g, lib, pre=300, topk=150):
    meta, prec, L, by_mode = lib
    sids_all = meta.struct_id.to_numpy()
    M = float(np.median(g.M))
    best = {}
    for r in g.itertuples():
        if len(r.mz) < 3 or r.mode not in by_mode:
            continue
        rows, Lm, Nm = by_mode[r.mode]
        qmz = np.asarray(r.mz, np.float64)
        qf = fe.query_vector(qmz, r.it)
        nl = r.prec - qmz
        ok = nl > 0.5
        qn = fe.query_vector(nl[ok], r.it[ok]) if ok.any() else np.zeros(NBINS, np.float32)
        s = Lm @ qf + Nm @ qn
        k = min(pre, len(s))
        top = rows[np.argpartition(-s, k - 1)[:k]]
        for li in top:
            a, b = L.indptr[li], L.indptr[li + 1]
            sc, n, plain = mod_cos(qmz, r.it, r.prec, L.indices[a:b] * BIN, L.data[a:b], prec[li])
            sid = int(sids_all[li])
            cur = best.get(sid)
            if cur is None or sc > cur[0]:
                best[sid] = (sc, n, max(plain, cur[2]) if cur else plain)
    if not best:
        return None
    df = pd.DataFrame([(s, *v) for s, v in best.items()], columns=['struct_id', 'mcos', 'n_match', 'cos'])
    df = df.sort_values('mcos', ascending=False).head(topk).reset_index(drop=True)
    df['M_query'] = M
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['search'])
    ap.add_argument('--tag', default='holdout_lenient')
    ap.add_argument('--queries', default=str(ROOT / 'data/holdout/test.parquet'))
    ap.add_argument('--mols', default=None, help='text file with molecule ids (one per line); default all')
    ap.add_argument('--out', required=True)
    ap.add_argument('--holdout', action='store_true')
    ap.add_argument('--pre', type=int, default=300)
    ap.add_argument('--topk', type=int, default=150)
    ap.add_argument('--cap', type=int, default=6)
    a = ap.parse_args()
    fe.HOLDOUT_FIX = a.holdout
    t0 = time.time()
    lib = load_lib(a.tag, a.cap)
    st = pd.read_parquet(WORK / a.tag / 'structs.parquet', columns=['struct_id', 'ik14', 'smiles', 'M_formula'])
    print(f'library {lib[2].shape[0]} spectra (cap {a.cap}/struct/polarity) {time.time() - t0:.0f}s', flush=True)
    q = pd.read_parquet(a.queries)
    if a.mols:
        mols = [x.strip() for x in open(a.mols) if x.strip()]
        q = q[q.molecule_id.isin(set(mols))]
    q = fe.prepare_queries(q)
    parts = []
    for n, (mid, g) in enumerate(q.groupby('molecule_id', sort=False)):
        df = search_molecule(g, lib, a.pre, a.topk)
        if df is None:
            continue
        df.insert(0, 'molecule_id', mid)
        parts.append(df)
        if (n + 1) % 25 == 0:
            print(f'{n + 1} molecules ({time.time() - t0:.0f}s)', flush=True)
    H = pd.concat(parts, ignore_index=True).merge(st, on='struct_id', how='left')
    H['dM'] = H.M_query - H.M_formula
    H['mod'] = ['|'.join(match_mods(d, m)[:4]) for d, m in zip(H.dM, H.M_query)]
    H.to_parquet(a.out, index=False)
    print(f'done {H.molecule_id.nunique()} molecules, {len(H)} hits ({time.time() - t0:.0f}s)')


if __name__ == '__main__':
    main()
