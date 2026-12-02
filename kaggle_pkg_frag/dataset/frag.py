"""MetFrag-lite fragment-explanation features for candidate re-ranking.

For each candidate structure we enumerate fragments produced by up to two "cleavage events":
  B  = cutting one acyclic bond (a bridge of the molecular graph)
  R  = cutting a pair of ring bonds that together disconnect the graph (2-edge cut)
  BB, BR = combinations of two events (fragments = intersections of the two cut sides; exact components)
Fragment masses are computed in one shot with matrix products  (side_mask * atom_mass) @ side_mask.T,
so a candidate costs a few ms.  Each fragment carries a MetFrag-style cleavage cost (aromatic/double bonds expensive).

Ions: positive  m_frag + H+  + k*H   (k = -2..2 hydrogen rearrangements; Na adducts also m_frag + Na+)
      negative  m_frag - H+  + k*H
Peaks are matched within max(0.005 Da, 10 ppm).

Features (per molecule x candidate, averaged over the molecule's spectra):
  frag_ei      explained intensity fraction, |k|<=1
  frag_ei2     explained intensity fraction, |k|<=2
  frag_np      explained peak-count fraction (|k|<=1)
  frag_top10   number of top-10 peaks explained (|k|<=1)
  frag_score   sum_I * 1/(1+cost_min) / sum_I  (cost incl. 0.5 per H shift)
  frag_nfrag   number of distinct fragment masses (size control: random-match rate)
  frag_dens    ion masses per Da in [50, precursor] (expected random hit density)
  frag_ei_x    frag_ei minus the expected random explained fraction (dens * 2 * tol * ...)
  nl_match_n / nl_miss_n / nl_match_int / nl_miss_int
               common neutral losses seen in the spectrum (precursor->peak and peak->peak) whose chemical
               group the candidate has (match) / lacks (miss)

CLI (used by the Kaggle notebook):
  python -I frag.py --test test.parquet --cands topk.parquet --out frag_feats.parquet --workers 4 [--holdout-fix]
cands parquet needs columns molecule_id, smiles (+ any id columns, passed through).
"""
from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger

RDLogger.DisableLog('rdApp.*')

PROTON = 1.007276467
ELECTRON = 0.000548580
H_MASS = 1.00782503207
NA_ION = 22.989218  # Na+ (atom - electron)

# adduct -> (n_M, charge, delta)  (mirror of scripts/baseline/common.py ADDUCTS; kept local so the file is standalone)
ADDUCTS = {
    '[M+H]+': (1, 1, PROTON), '[M+NH4]+': (1, 1, 18.033825568), '[M+Na]+': (1, 1, 22.989218),
    '[M+K]+': (1, 1, 38.963158), '[M-H2O+H]+': (1, 1, PROTON - 18.010564684),
    '[M-2H2O+H]+': (1, 1, PROTON - 2 * 18.010564684), '[M]+': (1, 1, -ELECTRON),
    '[M-H]-': (1, -1, -PROTON), '[M-H2O-H]-': (1, -1, -PROTON - 18.010564684),
    '[M+CH2O2-H]-': (1, -1, 44.998202), '[M+Cl]-': (1, -1, 34.969402), '[M+C2H4O2-H]-': (1, -1, 59.013852),
}

# bond cleavage costs (MetFrag-like ordering; ring cut = sum of its two bonds)
def _bond_cost(b):
    t = b.GetBondType()
    if b.GetIsAromatic() or t == Chem.BondType.AROMATIC:
        return 2.5
    if t == Chem.BondType.DOUBLE:
        return 2.0
    if t == Chem.BondType.TRIPLE:
        return 3.0
    # single: heteroatom bonds (C-O, C-N, ester/amide/glycosidic) break more easily
    a, c = b.GetBeginAtom().GetAtomicNum(), b.GetEndAtom().GetAtomicNum()
    return 0.8 if (a != 6 or c != 6) else 1.0


# neutral losses: name -> (mass, SMARTS of the group that must be present in the candidate)
NEUTRAL_LOSSES = {
    'H2O': (18.010565, '[OX2H1,OX2H0;!$(O=*)]'),          # hydroxyl / ether O (incl. glycosides)
    'CO': (27.994915, '[#6]=O'),
    'CO2': (43.989829, '[CX3](=O)[OX2]'),                  # acid / ester / lactone
    'NH3': (17.026549, '[NX3;H2,H1;!$(NC=O)]'),
    'CH3': (15.023475, '[CH3][O,N,S,c,C]'),                 # methyl radical
    'CH3OH': (32.026215, '[CH3][OX2]'),                     # methoxy (as methanol)
    'OCH3': (31.018390, '[CH3][OX2]'),                      # methoxy radical
    'HEX': (162.052824, '[OX2]C1OC([CH2][OX2])C([OX2])C([OX2])C1[OX2]'),
    'DHEX': (146.057909, '[OX2]C1OC([CH3])C([OX2])C([OX2])C1[OX2]'),
    'PENT': (132.042259, '[$([OX2]C1O[CH2]C([OX2])C([OX2])C1[OX2]),$([OX2]C1OC([CH2][OX2])C([OX2])C1[OX2])]'),
    'GLCA': (176.032088, '[OX2]C1OC(C(=O)[OX2])C([OX2])C([OX2])C1[OX2]'),
}
NL_NAMES = list(NEUTRAL_LOSSES)
NL_MASS = np.array([NEUTRAL_LOSSES[k][0] for k in NL_NAMES])
_NL_PATT = {k: Chem.MolFromSmarts(v[1]) for k, v in NEUTRAL_LOSSES.items()}

_PT = Chem.GetPeriodicTable()
_MASS_CACHE: dict[int, float] = {}


def _atom_mass(z):
    m = _MASS_CACHE.get(z)
    if m is None:
        m = _MASS_CACHE[z] = _PT.GetMostCommonIsotopeMass(z)
    return m


# --------------------------------------------------------------------------------------------- graph helpers
def _dfs_bridges(n, adj, skip_edge=-1):
    """Iterative Tarjan. adj[u] = list of (v, edge_id). Returns (bridges list of (edge_id, child), tin, tout)."""
    tin = [-1] * n
    tout = [0] * n
    low = [0] * n
    t = 0
    bridges = []
    for root in range(n):
        if tin[root] >= 0:
            continue
        tin[root] = low[root] = t
        t += 1
        stack = [(root, -1, iter(adj[root]))]
        while stack:
            u, pe, it = stack[-1]
            advanced = False
            for v, e in it:
                if e == pe or e == skip_edge:
                    continue
                if tin[v] < 0:
                    tin[v] = low[v] = t
                    t += 1
                    stack.append((v, e, iter(adj[v])))
                    advanced = True
                    break
                elif tin[v] < low[u]:
                    low[u] = tin[v]
            if not advanced:
                stack.pop()
                tout[u] = t
                if stack:
                    p = stack[-1][0]
                    if low[u] < low[p]:
                        low[p] = low[u]
                    if low[u] > tin[p]:
                        bridges.append((pe, u))
    return bridges, np.asarray(tin), np.asarray(tout)


def _side(tin, tout, child):
    return (tin >= tin[child]) & (tin < tout[child])


# --------------------------------------------------------------------------------------------- fragments
def mol_fragments(smiles: str, ring_cuts: bool = True, max_ring_cuts: int = 400):
    """Return dict(mass=float64[], cost=float32[], M=float, groups=bool[len(NL)]) or None."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    n = mol.GetNumAtoms()
    am = np.empty(n)
    for a in mol.GetAtoms():
        am[a.GetIdx()] = _atom_mass(a.GetAtomicNum()) + a.GetTotalNumHs() * H_MASS
    M = float(am.sum())
    adj = [[] for _ in range(n)]
    cost = []
    ring = []
    for b in mol.GetBonds():
        i, j, e = b.GetBeginAtomIdx(), b.GetEndAtomIdx(), b.GetIdx()
        adj[i].append((j, e))
        adj[j].append((i, e))
        cost.append(_bond_cost(b))
        ring.append(b.IsInRing())
    cost = np.asarray(cost, np.float32)
    bridges, tin, tout = _dfs_bridges(n, adj)
    sides, scost = [], []
    for e, child in bridges:
        sides.append(_side(tin, tout, child))
        scost.append(cost[e])
    rsides, rcost = [], []
    if ring_cuts:
        seen = set()
        ring_edges = [e for e in range(len(cost)) if ring[e]]
        for e in ring_edges:
            br, tin2, tout2 = _dfs_bridges(n, adj, skip_edge=e)
            for f, child in br:
                if ring[f] and (f, e) not in seen:
                    seen.add((e, f))
                    rsides.append(_side(tin2, tout2, child))
                    rcost.append(cost[e] + cost[f])
            if len(rsides) >= max_ring_cuts:
                break
    masses, costs = [], []
    S = np.array(sides, np.float64).reshape(-1, n)
    R = np.array(rsides, np.float64).reshape(-1, n)
    sc = np.asarray(scost, np.float32)
    rc = np.asarray(rcost, np.float32)
    # level 1
    for X, c in ((S, sc), (R, rc)):
        if len(X):
            mx = X @ am
            masses += [mx, M - mx]
            costs += [c, c]
    # level 2: intersections of sides (exact connected components for BB and BR)
    def pair(X, cx, Y, cy, triu):
        if not len(X) or not len(Y):
            return
        Xm = X * am
        Xc = 1.0 - X
        Xcm = Xc * am
        Yc = 1.0 - Y
        cc = cx[:, None] + cy[None, :]
        if triu:
            iu = np.triu_indices(len(X), 1)
        for A in (Xm, Xcm):
            for B in (Y, Yc):
                mm = A @ B.T
                if triu:
                    masses.append(mm[iu]); costs.append(cc[iu])
                else:
                    masses.append(mm.ravel()); costs.append(cc.ravel())
    pair(S, sc, S, sc, True)
    pair(S, sc, R, rc, False)
    if masses:
        m = np.concatenate(masses)
        c = np.concatenate(costs).astype(np.float32)
        keep = (m > 25.0) & (m < M - 1.0)
        m, c = m[keep], c[keep]
        # dedupe by mass (1e-4 Da), keep min cost
        key = np.round(m * 1e4).astype(np.int64)
        o = np.lexsort((c, key))
        key, m, c = key[o], m[o], c[o]
        first = np.r_[True, key[1:] != key[:-1]]
        m, c = m[first], c[first]
    else:
        m, c = np.zeros(0), np.zeros(0, np.float32)
    groups = np.array([mol.HasSubstructMatch(_NL_PATT[k]) for k in NL_NAMES], bool)
    return dict(mass=m, cost=c, M=M, groups=groups)


# --------------------------------------------------------------------------------------------- spectra
def prep_spectra(rows: pd.DataFrame, holdout_fix: bool = False, top_n: int = 30, rel_floor: float = 0.01):
    """rows = test.parquet rows for one molecule -> list of spectrum dicts."""
    out = []
    for r in rows.itertuples(index=False):
        if r.adduct not in ADDUCTS:
            continue
        mz = np.asarray(r.ms2_mzs, np.float64)
        it = np.asarray(r.ms2_normalized_intensities, np.float64)
        prec = float(r.precursor_mz)
        if holdout_fix and r.ionization_mode == 'positive' and getattr(r, 'instrument_type', None) == 'timsTOF':
            mz = mz - ELECTRON
            prec -= ELECTRON
        keep = (mz >= 30) & (mz <= prec - 0.5) & (it > 0)
        mz, it = mz[keep], it[keep]
        if mz.size == 0:
            continue
        it = it / it.max()
        keep = it >= rel_floor
        mz, it = mz[keep], it[keep]
        if mz.size > top_n:
            idx = np.argpartition(-it, top_n)[:top_n]
            mz, it = mz[idx], it[idx]
        o = np.argsort(mz)
        mz, it = mz[o], it[o]
        top10 = np.zeros(mz.size, bool)
        top10[np.argsort(-it)[:10]] = True
        tol = np.maximum(0.005, mz * 10e-6)
        # observed neutral losses: precursor->peak and peak->peak
        allmz = np.r_[mz, prec]
        allit = np.r_[it, 1.0]
        d = allmz[None, :] - allmz[:, None]          # d[i,j] = mz_j - mz_i (loss from j to i)
        w = np.minimum(allit[:, None], allit[None, :])
        tt = np.maximum(0.005, allmz[None, :] * 10e-6) * 1.5
        nl_int = np.zeros(len(NL_NAMES))
        for k, lm in enumerate(NL_MASS):
            hit = np.abs(d - lm) <= tt
            if hit.any():
                nl_int[k] = w[hit].max()
        out.append(dict(mode=r.ionization_mode, adduct=r.adduct, prec=prec, mz=mz, it=it, top10=top10,
                        tol=tol, nl_int=nl_int))
    return out


def _ion_table(fr, mode, adduct):
    m, c = fr['mass'], fr['cost']
    if mode == 'positive':
        base = [m + PROTON]
        if adduct in ('[M+Na]+',):
            base.append(m + NA_ION)
        if adduct in ('[M+K]+',):
            base.append(m + 38.963158)
    else:
        base = [m - PROTON]
    mz, cost, shift = [], [], []
    for b in base:
        for k in (-2, -1, 0, 1, 2):
            mz.append(b + k * H_MASS)
            cost.append(c + 0.5 * abs(k))
            shift.append(np.full(len(m), abs(k), np.int8))
    mz = np.concatenate(mz)
    o = np.argsort(mz)
    return mz[o], np.concatenate(cost)[o], np.concatenate(shift)[o]


FEATURE_NAMES = ['frag_ei', 'frag_ei2', 'frag_np', 'frag_top10', 'frag_score', 'frag_nfrag', 'frag_dens', 'frag_ei_x',
                 'nl_match_n', 'nl_miss_n', 'nl_match_int', 'nl_miss_int']


def score_candidate(fr, spectra):
    if fr is None or not spectra:
        return {k: np.nan for k in FEATURE_NAMES}
    acc = np.zeros(8)
    nl_acc = np.zeros(4)
    ns = 0
    tables = {}
    for s in spectra:
        key = (s['mode'], s['adduct'])
        if key not in tables:
            tables[key] = _ion_table(fr, *key)
        imz, icost, ishift = tables[key]
        mz, it, tol = s['mz'], s['it'], s['tol']
        lo = np.searchsorted(imz, mz - tol)
        hi = np.searchsorted(imz, mz + tol, side='right')
        m1 = np.zeros(mz.size, bool)
        m2 = hi > lo
        best = np.full(mz.size, np.inf)
        for p in np.nonzero(m2)[0]:
            sh = ishift[lo[p]:hi[p]]
            cc = icost[lo[p]:hi[p]]
            best[p] = cc.min()
            m1[p] = (sh <= 1).any()
        tot = it.sum()
        sel = (imz > 50) & (imz < s['prec'])
        dens = sel.sum() / max(s['prec'] - 50.0, 1.0)
        ei = it[m1].sum() / tot
        exp_rand = 1.0 - np.exp(-dens * 2 * tol * 0.6)   # rough expected chance-match per peak (|k|<=1 ~ 60% of ions)
        acc += [ei, it[m2].sum() / tot, m1.mean(), (m1 & s['top10']).sum(),
                (it * np.where(m2, 1.0 / (1.0 + best), 0.0)).sum() / tot, len(fr['mass']), dens,
                ei - float((it * exp_rand).sum() / tot)]
        obs = s['nl_int']
        has = fr['groups']
        o = obs > 0
        nl_acc += [(o & has).sum(), (o & ~has).sum(), obs[has].sum(), obs[~has].sum()]
        ns += 1
    v = np.r_[acc / ns, nl_acc / ns]
    return dict(zip(FEATURE_NAMES, v))


# --------------------------------------------------------------------------------------------- batch driver
_SPEC = None


def _init(spec):
    global _SPEC
    _SPEC = spec


def _work(chunk):
    """chunk: list of (row_index, molecule_id, smiles). Fragment cache by SMILES within the worker."""
    cache = {}
    out = []
    t_frag = 0.0
    for idx, mid, smi in chunk:
        fr = cache.get(smi)
        if fr is None and smi not in cache:
            t0 = time.perf_counter()
            try:
                fr = mol_fragments(smi)
            except Exception:
                fr = None
            t_frag += time.perf_counter() - t0
            cache[smi] = fr
        f = score_candidate(fr, _SPEC.get(mid, []))
        f['_idx'] = idx
        out.append(f)
    return out, t_frag, len(cache)


def compute(cands: pd.DataFrame, spec: dict, workers: int = 4, chunk: int = 500, log=True):
    """cands: DataFrame with molecule_id, smiles. spec: molecule_id -> prep_spectra(...) list."""
    items = list(zip(range(len(cands)), cands.molecule_id.to_numpy(), cands.smiles.to_numpy()))
    # group by SMILES so a chunk shares its cache
    items.sort(key=lambda x: x[2])
    chunks = [items[i:i + chunk] for i in range(0, len(items), chunk)]
    t0 = time.time()
    res = []
    tf = 0.0
    if workers <= 1:
        _init(spec)
        for k, ch in enumerate(chunks):
            r, t, _ = _work(ch)
            res += r
            tf += t
    else:
        from multiprocessing import get_context
        with get_context('spawn').Pool(workers, initializer=_init, initargs=(spec,)) as pool:
            for k, (r, t, _) in enumerate(pool.imap_unordered(_work, chunks)):
                res += r
                tf += t
                if log and (k % 20 == 0 or k == len(chunks) - 1):
                    el = time.time() - t0
                    print(f'  chunk {k + 1}/{len(chunks)}  {len(res)} cands  {el:.0f}s  '
                          f'{1000 * el * workers / max(len(res), 1):.1f} ms/cand (cpu)', flush=True)
    F = pd.DataFrame(res).set_index('_idx').sort_index()
    F.index = cands.index
    if log:
        el = time.time() - t0
        print(f'frag features: {len(cands)} cands in {el:.0f}s wall ({1000 * el * max(workers, 1) / max(len(cands), 1):.1f} '
              f'ms/cand cpu; fragmentation {1000 * tf / max(len(cands), 1):.1f} ms/cand)', flush=True)
    return F


def build_spec(test: pd.DataFrame, holdout_fix: bool, mols=None):
    if mols is not None:
        test = test[test.molecule_id.isin(set(mols))]
    return {m: prep_spectra(g, holdout_fix) for m, g in test.groupby('molecule_id', sort=False)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--test', required=True)
    ap.add_argument('--cands', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--holdout-fix', action='store_true')
    ap.add_argument('--limit-mols', type=int, default=0)
    a = ap.parse_args()
    C = pd.read_parquet(a.cands)
    if a.limit_mols:
        C = C[C.molecule_id.isin(C.molecule_id.drop_duplicates().head(a.limit_mols))]
    T = pd.read_parquet(a.test)
    spec = build_spec(T, a.holdout_fix, C.molecule_id.unique())
    print(f'{len(C)} candidates, {C.molecule_id.nunique()} molecules, {C.smiles.nunique()} unique SMILES', flush=True)
    F = compute(C, spec, a.workers)
    out = pd.concat([C.drop(columns=['smiles']).reset_index(drop=True), F.reset_index(drop=True)], axis=1)
    out.to_parquet(a.out, index=False)
    print('wrote', a.out, out.shape)


if __name__ == '__main__':
    main()
