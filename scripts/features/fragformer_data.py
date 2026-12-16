"""FragFormer (M1) training / evaluation data: per-peak fragment annotations of (spectrum, candidate) pairs.

Design: research/ttt_model_designs.md section 2, M1. Fragment enumeration follows scripts/features/frag.py
(bridge cuts B, ring-pair cuts R, and their depth-2 combinations BB / BR, MetFrag-like bond costs), extended so every
fragment carries its composition, ring / aromatic fraction and the types of the bonds that were cut.

Modes
  train    groups = one training spectrum (holdout structures excluded) + its true structure + up to 31 same-formula
           decoys (train structures, COCONUT, LOTUS, PubChem); 50% of the spectra are timsTOF; the 10 test adducts only.
  holdout  groups = one holdout query spectrum x the molecule's top-K candidates of the holdout ranker (label = answer),
           for gate G1 (same-formula AUC vs the hand-set frag_score).

Output: chunk_XXXX.npz files (np.savez_compressed), one per CHUNK groups, with
  g_*   per group   [G]          g_key (str), g_ik14 (true ik14 or ''), g_formula, g_adduct, g_lib, g_row (train row or -1)
        g_cand0 [G] int64 first candidate index, g_ncand [G] int16
        spec_tok [G, 26] float32  adduct one-hot (ADDUCT_LIST order) x10, positive, CE eV/100 (-0.01 if unknown),
                                  timsTOF, log1p(raw peaks), precursor m/z / 1000, observed neutral-loss intensity x11
        peaks [G, 40, 4] float16  m/z / 1000, sqrt intensity (max 1), mass defect (m/z - round(m/z)), intensity rank / 40
        peak_n [G] int8           number of valid peaks (rest zero-padded)
  c_*   per candidate [C]       c_group int32, c_ik14, c_smiles, c_formula, c_src int8 (0 true, 1 train, 2 coconut,
                                3 lotus, 4 pubchem, 9 holdout list), c_label int8, c_rank int16 (holdout orig rank, else -1),
                                c_score float32 (holdout model_score, else nan)
        cand_tok [C, 22] float16  heavy atoms/50, rings/10, aromatic atom frac, sp3 C frac, rot bonds/20, HBD/10, HBA/20,
                                  log1p(n fragment masses), fragment-ion density per Da, log(M), 11 neutral-loss group flags,
                                  fragmentation ok flag
        match [C, 40, 28] float16 per peak of the group spectrum (see MATCH_NAMES)
"""
from __future__ import annotations

import glob
import json
import math
import os
import sys
import time

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, Lipinski, rdMolDescriptors

RDLogger.DisableLog('rdApp.*')
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import frag as F  # noqa: E402  (scripts/features/frag.py)

ADDUCT_LIST = ['[M+H]+', '[M-H]-', '[M+Na]+', '[M+NH4]+', '[M+CH2O2-H]-', '[M-H2O+H]+', '[M+K]+', '[M-2H2O+H]+',
               '[M+Cl]-', '[M-H2O-H]-']
TOP_N, REL_FLOOR = 40, 0.01
ELEMS = ['C', 'H', 'N', 'O', 'S', 'P']
MATCH_NAMES = (['matched2', 'matched1', 'cost', 'hshift', 'nbonds', 'cut_cc', 'cut_chet', 'cut_dbl', 'cut_arom',
                'cut_ring'] + [f'frag_{e}' for e in ELEMS] + ['frag_ringf', 'frag_aromf', 'frag_sizef']
               + [f'loss_{e}' for e in ELEMS] + ['n_match_log', 'ppm10', 'level'])
assert len(MATCH_NAMES) == 28
D_MATCH, D_CAND, D_SPEC = 28, 22, 26
SRC = {'true': 0, 'train': 1, 'coconut': 2, 'lotus': 3, 'pubchem': 4, 'holdout': 9}


# ------------------------------------------------------------------------------------------------ fragmentation
def _cut_vec(b):
    """[single C-C, single C-hetero, double/triple, aromatic] one-hot of a bond."""
    t = b.GetBondType()
    if b.GetIsAromatic() or t == Chem.BondType.AROMATIC:
        return (0, 0, 0, 1)
    if t in (Chem.BondType.DOUBLE, Chem.BondType.TRIPLE):
        return (0, 0, 1, 0)
    a, c = b.GetBeginAtom().GetAtomicNum(), b.GetEndAtom().GetAtomicNum()
    return (0, 1, 0, 0) if (a != 6 or c != 6) else (1, 0, 0, 0)


def frag_full(smiles: str, max_ring_cuts: int = 400):
    """Fragments with attributes. Returns dict or None.
    mass[F], cost[F], attr[F, 15] = C,H,N,O,S,P counts, ring frac, aromatic frac, size frac, cut_cc, cut_chet, cut_dbl,
    cut_arom, cut_ring (events), level; plus M, comp[6], groups[11], tok[22]."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None or mol.GetNumAtoms() < 2:
        return None
    n = mol.GetNumAtoms()
    am = np.empty(n)
    E = np.zeros((n, 6))
    inring = np.zeros(n)
    arom = np.zeros(n)
    for a in mol.GetAtoms():
        i = a.GetIdx()
        nh = a.GetTotalNumHs()
        am[i] = F._atom_mass(a.GetAtomicNum()) + nh * F.H_MASS
        s = a.GetSymbol()
        if s in ELEMS:
            E[i, ELEMS.index(s)] = 1
        E[i, 1] += nh
        inring[i] = a.IsInRing()
        arom[i] = a.GetIsAromatic()
    M = float(am.sum())
    comp = E.sum(0)
    adj = [[] for _ in range(n)]
    cost, ring, cvec = [], [], []
    for b in mol.GetBonds():
        i, j, e = b.GetBeginAtomIdx(), b.GetEndAtomIdx(), b.GetIdx()
        adj[i].append((j, e))
        adj[j].append((i, e))
        cost.append(F._bond_cost(b))
        ring.append(b.IsInRing())
        cvec.append(_cut_vec(b))
    cost = np.asarray(cost, np.float32)
    cvec = np.asarray(cvec, np.float32).reshape(-1, 4)
    bridges, tin, tout = F._dfs_bridges(n, adj)
    sides, scost, scut = [], [], []
    for e, child in bridges:
        sides.append(F._side(tin, tout, child))
        scost.append(cost[e])
        scut.append(np.r_[cvec[e], 0.0])
    rsides, rcost, rcut = [], [], []
    seen = set()
    for e in [e for e in range(len(cost)) if ring[e]]:
        br, tin2, tout2 = F._dfs_bridges(n, adj, skip_edge=e)
        for f, child in br:
            if ring[f] and (f, e) not in seen:
                seen.add((e, f))
                rsides.append(F._side(tin2, tout2, child))
                rcost.append(cost[e] + cost[f])
                rcut.append(np.r_[cvec[e] + cvec[f], 1.0])
        if len(rsides) >= max_ring_cuts:
            break
    S = np.array(sides, np.float64).reshape(-1, n)
    R = np.array(rsides, np.float64).reshape(-1, n)
    sc, rc = np.asarray(scost, np.float32), np.asarray(rcost, np.float32)
    scu, rcu = np.asarray(scut, np.float32).reshape(-1, 5), np.asarray(rcut, np.float32).reshape(-1, 5)
    W = np.c_[am, E, inring, arom, np.ones(n)]          # per-atom weights: mass, C..P, ring, arom, count  (10 cols)
    out_w, out_c, out_cut, out_lvl = [], [], [], []

    def emit(Wsum, c, cut, lvl):                        # Wsum [k, 10]
        out_w.append(Wsum)
        out_c.append(c)
        out_cut.append(cut)
        out_lvl.append(np.full(len(c), lvl, np.float32))

    tot = W.sum(0)
    for X, c, cu in ((S, sc, scu), (R, rc, rcu)):          # level 1: both sides of every cut
        if len(X):
            ws = X @ W
            emit(ws, c, cu, 1)
            emit(tot[None, :] - ws, c, cu, 1)

    def pair(X, cx, ux, Y, cy, uy, triu):                    # level 2: intersections of sides
        if not len(X) or not len(Y):
            return
        cc = cx[:, None] + cy[None, :]
        cu = ux[:, None, :] + uy[None, :, :]
        iu = np.triu_indices(len(X), 1) if triu else None
        for A in (X, 1.0 - X):
            for B in (Y, 1.0 - Y):
                ws = np.einsum('xn,nk,yn->xyk', A, W, B, optimize=True)
                if triu:
                    emit(ws[iu], cc[iu], cu[iu], 2)
                else:
                    emit(ws.reshape(-1, W.shape[1]), cc.ravel(), cu.reshape(-1, 5), 2)

    pair(S, sc, scu, S, sc, scu, True)
    pair(S, sc, scu, R, rc, rcu, False)
    if out_w:
        ws = np.concatenate(out_w)
        c = np.concatenate(out_c).astype(np.float32)
        cu = np.concatenate(out_cut).astype(np.float32)
        lv = np.concatenate(out_lvl)
        m = ws[:, 0]
        keep = (m > 25.0) & (m < M - 1.0)
        ws, c, cu, lv, m = ws[keep], c[keep], cu[keep], lv[keep], m[keep]
        key = np.round(m * 1e4).astype(np.int64)
        o = np.lexsort((c, key))
        key = key[o]
        first = np.r_[True, key[1:] != key[:-1]] if len(key) else np.zeros(0, bool)
        sel = o[first]
        ws, c, cu, lv, m = ws[sel], c[sel], cu[sel], lv[sel], m[sel]
        cnt = np.maximum(ws[:, 9], 1.0)
        attr = np.c_[ws[:, 1:7], ws[:, 7] / cnt, ws[:, 8] / cnt, ws[:, 9] / n, cu, lv].astype(np.float32)
    else:
        m, c, attr = np.zeros(0), np.zeros(0, np.float32), np.zeros((0, 15), np.float32)
    groups = np.array([mol.HasSubstructMatch(F._NL_PATT[k]) for k in F.NL_NAMES], np.float32)
    heavy = n
    n_arom = float(arom.sum())
    try:
        fsp3 = rdMolDescriptors.CalcFractionCSP3(mol)
        rot = rdMolDescriptors.CalcNumRotatableBonds(mol)
        hbd, hba = Lipinski.NumHDonors(mol), Lipinski.NumHAcceptors(mol)
        nring = rdMolDescriptors.CalcNumRings(mol)
    except Exception:
        fsp3 = rot = hbd = hba = nring = 0
    dens = float(((m > 50) & (m < M)).sum()) / max(M - 50.0, 1.0)
    tok = np.r_[heavy / 50.0, nring / 10.0, n_arom / heavy, fsp3, rot / 20.0, hbd / 10.0, hba / 20.0,
                math.log1p(len(m)), dens, math.log(max(M, 1.0)), groups, 1.0].astype(np.float32)
    return dict(mass=m, cost=c, attr=attr, M=M, comp=comp.astype(np.float32), tok=tok)


# ------------------------------------------------------------------------------------------------ spectra
def prep_spectrum(mz, it, prec, mode, adduct, instrument, ce_ev, n_raw):
    """Top-40 peaks (>=1% base, <= precursor - 0.5) -> (peaks[40,4], n, spec_tok[26], mz, tol) or None."""
    mz = np.asarray(mz, np.float64)
    it = np.asarray(it, np.float64)
    prec = float(prec)
    if mode == 'positive' and instrument == 'timsTOF':        # enveda positive-mode electron offset (eda_report 5)
        mz = mz - F.ELECTRON
        prec -= F.ELECTRON
    keep = (mz >= 30) & (mz <= prec - 0.5) & (it > 0)
    mz, it = mz[keep], it[keep]
    if mz.size == 0:
        return None
    it = it / it.max()
    keep = it >= REL_FLOOR
    mz, it = mz[keep], it[keep]
    if mz.size > TOP_N:
        idx = np.argpartition(-it, TOP_N)[:TOP_N]
        mz, it = mz[idx], it[idx]
    o = np.argsort(mz)
    mz, it = mz[o], it[o]
    k = mz.size
    rank = np.empty(k)
    rank[np.argsort(-it)] = np.arange(k)
    P = np.zeros((TOP_N, 4), np.float32)
    P[:k] = np.c_[mz / 1000.0, np.sqrt(it), mz - np.round(mz), rank / TOP_N]
    # observed neutral losses (frag.prep_spectra logic)
    allmz, allit = np.r_[mz, prec], np.r_[it, 1.0]
    d = allmz[None, :] - allmz[:, None]
    w = np.minimum(allit[:, None], allit[None, :])
    tt = np.maximum(0.005, allmz[None, :] * 10e-6) * 1.5
    nl = np.zeros(len(F.NL_NAMES), np.float32)
    for j, lm in enumerate(F.NL_MASS):
        hit = np.abs(d - lm) <= tt
        if hit.any():
            nl[j] = w[hit].max()
    oh = np.zeros(10, np.float32)
    if adduct in ADDUCT_LIST:
        oh[ADDUCT_LIST.index(adduct)] = 1
    ce = -0.01 if (ce_ev is None or not np.isfinite(ce_ev)) else ce_ev / 100.0
    tok = np.r_[oh, float(mode == 'positive'), ce, float(instrument == 'timsTOF'), math.log1p(n_raw), prec / 1000.0,
                nl].astype(np.float32)
    return P, k, tok, mz, np.maximum(0.005, mz * 10e-6)


def _ion_table(fr, mode, adduct):
    m, c, at = fr['mass'], fr['cost'], fr['attr']
    if mode == 'positive':
        base = [m + F.PROTON]
        if adduct == '[M+Na]+':
            base.append(m + F.NA_ION)
        if adduct == '[M+K]+':
            base.append(m + 38.963158)
    else:
        base = [m - F.PROTON]
    mz, cost, k_, idx = [], [], [], []
    ar = np.arange(len(m))
    for b in base:
        for k in (-2, -1, 0, 1, 2):
            mz.append(b + k * F.H_MASS)
            cost.append(c + 0.5 * abs(k))
            k_.append(np.full(len(m), k, np.int8))
            idx.append(ar)
    mz = np.concatenate(mz)
    o = np.argsort(mz)
    return mz[o], np.concatenate(cost)[o], np.concatenate(k_)[o], np.concatenate(idx)[o]


def annotate(fr, spec_mz, spec_tol, mode, adduct, table=None):
    """match [40, 28] for one (spectrum, candidate)."""
    out = np.zeros((TOP_N, D_MATCH), np.float32)
    if fr is None or len(fr['mass']) == 0:
        return out
    imz, icost, ik, iidx = table if table is not None else _ion_table(fr, mode, adduct)
    lo = np.searchsorted(imz, spec_mz - spec_tol)
    hi = np.searchsorted(imz, spec_mz + spec_tol, side='right')
    comp, at = fr['comp'], fr['attr']
    for p in np.nonzero(hi > lo)[0]:
        sl = slice(lo[p], hi[p])
        cc = icost[sl]
        j = int(np.argmin(cc))
        kk = int(ik[sl][j])
        a = at[iidx[sl][j]]
        out[p, 0] = 1.0
        out[p, 1] = float((np.abs(ik[sl]) <= 1).any())
        out[p, 2] = cc[j]
        out[p, 3] = kk
        out[p, 4] = a[9:13].sum()                        # bonds broken (a ring event counts both of its bonds)
        out[p, 5:10] = a[9:14]
        out[p, 10:16] = a[0:6]
        out[p, 16:19] = a[6:9]
        out[p, 19:25] = comp - a[0:6]
        out[p, 25] = math.log1p(hi[p] - lo[p])
        out[p, 26] = (spec_mz[p] - imz[sl][j]) / spec_mz[p] * 1e6 / 10.0
        out[p, 27] = a[14]
    return out


def formula_of(smiles):
    m = Chem.MolFromSmiles(smiles) if isinstance(smiles, str) else None
    if m is None:
        return None, None
    try:
        return rdMolDescriptors.CalcMolFormula(m), rdMolDescriptors.CalcExactMolWt(m)
    except Exception:
        return None, None


# ------------------------------------------------------------------------------------------------ worker
def work_groups(groups):
    """groups: list of dict(spec=(mz, it, prec, mode, adduct, instr, ce, nraw), cands=[(ik14, smiles, src, label,
    rank, score, formula)], meta=dict). Returns list of finished group records (None for skipped)."""
    cache = {}
    res = []
    t_frag = 0.0
    n_c = 0
    for g in groups:
        sp = prep_spectrum(*g['spec'])
        if sp is None:
            res.append(None)
            continue
        P, k, stok, smz, stol = sp
        mode, adduct = g['spec'][3], g['spec'][4]
        mats, toks = [], []
        for (ik, smi, src, lab, rk, scr, fo) in g['cands']:
            fr = cache.get(smi, 0)
            if fr == 0:
                t0 = time.perf_counter()
                try:
                    fr = frag_full(smi)
                except Exception:
                    fr = None
                t_frag += time.perf_counter() - t0
                cache[smi] = fr
            mats.append(annotate(fr, smz, stol, mode, adduct).astype(np.float16))
            toks.append((fr['tok'] if fr is not None else np.zeros(D_CAND, np.float32)).astype(np.float16))
            n_c += 1
        res.append(dict(meta=g['meta'], P=P.astype(np.float16), k=k, stok=stok, cands=g['cands'],
                        match=np.stack(mats), ctok=np.stack(toks)))
        if len(cache) > 4000:
            cache.clear()
    return res, t_frag, n_c


def write_chunk(path, recs):
    recs = [r for r in recs if r is not None]
    if not recs:
        return 0, 0
    G = len(recs)
    ncand = np.array([len(r['cands']) for r in recs], np.int16)
    c0 = np.r_[0, np.cumsum(ncand)[:-1]].astype(np.int64)
    cands = [c for r in recs for c in r['cands']]
    np.savez_compressed(
        path,
        g_key=np.array([r['meta']['key'] for r in recs]), g_ik14=np.array([r['meta']['ik14'] for r in recs]),
        g_formula=np.array([r['meta']['formula'] for r in recs]), g_adduct=np.array([r['meta']['adduct'] for r in recs]),
        g_lib=np.array([r['meta']['lib'] for r in recs]), g_row=np.array([r['meta']['row'] for r in recs], np.int64),
        g_cand0=c0, g_ncand=ncand,
        spec_tok=np.stack([r['stok'] for r in recs]), peaks=np.stack([r['P'] for r in recs]),
        peak_n=np.array([r['k'] for r in recs], np.int8),
        c_group=np.repeat(np.arange(G, dtype=np.int32), ncand),
        c_ik14=np.array([c[0] for c in cands]), c_smiles=np.array([c[1] for c in cands]),
        c_src=np.array([c[2] for c in cands], np.int8), c_label=np.array([c[3] for c in cands], np.int8),
        c_rank=np.array([c[4] for c in cands], np.int16), c_score=np.array([c[5] for c in cands], np.float32),
        c_formula=np.array([c[6] or '' for c in cands]),
        cand_tok=np.concatenate([r['ctok'] for r in recs]), match=np.concatenate([r['match'] for r in recs]))
    return G, len(cands)


def run_pool(groups, out_dir, chunk, workers, deadline, log, prefix='chunk'):
    """Process groups in chunks with a process pool; write one npz per chunk; stop at the deadline."""
    os.makedirs(out_dir, exist_ok=True)
    batches = [groups[i:i + chunk] for i in range(0, len(groups), chunk)]
    stats = dict(groups=0, cands=0, chunks=0, t_frag=0.0, cpu_s=0.0, stopped_early=False)
    t0 = time.time()
    sub = max(1, chunk // (workers * 4))

    def process(b, pool):
        if pool is None:
            parts = [work_groups(b)]
        else:
            parts = pool.map(work_groups, [b[i:i + sub] for i in range(0, len(b), sub)])
        recs = [r for p in parts for r in p[0]]
        return recs, sum(p[1] for p in parts), sum(p[2] for p in parts)

    pool = None
    if workers > 1:
        from multiprocessing import get_context
        pool = get_context('fork' if sys.platform.startswith('linux') else 'spawn').Pool(workers)
    try:
        for bi, b in enumerate(batches):
            if time.time() > deadline:
                stats['stopped_early'] = True
                log(f'time guard: stopping before chunk {bi}/{len(batches)}')
                break
            tb = time.time()
            recs, tf, nc = process(b, pool)
            g, c = write_chunk(os.path.join(out_dir, f'{prefix}_{bi:04d}.npz'), recs)
            stats['groups'] += g
            stats['cands'] += c
            stats['chunks'] += 1
            stats['t_frag'] += tf
            el = time.time() - tb
            stats['cpu_s'] += el * max(workers, 1)
            log(f'chunk {bi + 1}/{len(batches)}: {g} groups, {c} cands, {el:.0f}s wall, '
                f'{1000 * el * max(workers, 1) / max(c, 1):.2f} ms/cand cpu (fragmentation {1000 * tf / max(c, 1):.2f})')
    finally:
        if pool is not None:
            pool.close()
            pool.join()
    stats['wall_s'] = time.time() - t0
    stats['ms_per_cand_cpu'] = 1000 * stats['cpu_s'] / max(stats['cands'], 1)
    return stats


# ------------------------------------------------------------------------------------------------ train groups
def _ce_mean(v):
    try:
        a = np.asarray(v, np.float64)
        return float(a.mean()) if a.size else float('nan')
    except Exception:
        return float('nan')


def select_rows(meta, n_total, seed, timstof_frac=0.5, max_per_ik=2):
    """Deterministic global selection of training spectra (same in every shard)."""
    rng = np.random.default_rng(seed)
    out = []
    for is_t, n_want in ((True, int(round(n_total * timstof_frac))), (False, n_total - int(round(n_total * timstof_frac)))):
        sub = meta[(meta.instrument_type == 'timsTOF') == is_t]
        perm = rng.permutation(len(sub))
        sub = sub.iloc[perm]
        sub = sub[sub.groupby('inchikey14').cumcount() < max_per_ik]
        out.append(sub.head(n_want))
    sel = pd.concat(out)
    return sel.iloc[rng.permutation(len(sel))]


def mine_decoys(need, train_structs, coconut, lotus, pubchem_parts, exclude_ik, seed, log, caps=(8, 12, 31),
                pc_sample=80, tol=0.0005):
    """need: DataFrame formula, mass (unique formulas). Returns dict formula -> list of (ik14, smiles, src)."""
    rng = np.random.default_rng(seed)
    pools = {f: [] for f in need.formula}
    masses = np.sort(need.mass.to_numpy())

    def near(m):
        i = np.searchsorted(masses, m)
        d = np.full(len(m), np.inf)
        for j in (i - 1, i):
            ok = (j >= 0) & (j < len(masses))
            d[ok] = np.minimum(d[ok], np.abs(masses[j[ok]] - m[ok]))
        return d <= tol

    want = set(need.formula)
    for name, tab in (('train', train_structs), ('coconut', coconut), ('lotus', lotus)):
        t0 = time.time()
        if tab is None or not len(tab):
            continue
        if 'formula' not in tab:
            tab = tab[near(tab.mass.to_numpy())].copy()
            fo = [formula_of(s)[0] for s in tab.smiles]
            tab['formula'] = fo
        tab = tab[tab.formula.isin(want) & ~tab.ik14.isin(exclude_ik)]
        for f, sub in tab.groupby('formula'):
            pools[f] += [(ik, s, name) for ik, s in zip(sub.ik14, sub.smiles)]
        log(f'decoys {name}: {len(tab):,} same-formula rows ({time.time() - t0:.0f}s)')
    # PubChem: per mass-sorted part, mass window then RDKit formula check on a random sample
    by_mass = need.sort_values('mass')
    n_pc = 0
    for p in pubchem_parts:
        t0 = time.time()
        import pyarrow.parquet as pq
        pf = pq.ParquetFile(p)
        cols = pf.read(columns=['mass', 'multi', 'charged', 'isotopic']).to_pandas()
        lo_m, hi_m = cols.mass.iloc[0] - tol, cols.mass.iloc[-1] + tol
        sub = by_mass[(by_mass.mass >= lo_m) & (by_mass.mass <= hi_m)]
        if not len(sub):
            continue
        ok = ~(cols.multi.to_numpy() | cols.charged.to_numpy() | cols.isotopic.to_numpy())
        mm = cols.mass.to_numpy()
        take = {}
        for f, m in zip(sub.formula, sub.mass):
            a, b = np.searchsorted(mm, m - tol), np.searchsorted(mm, m + tol, side='right')
            idx = np.arange(a, b)[ok[a:b]]
            if len(idx) > pc_sample:
                idx = rng.choice(idx, pc_sample, replace=False)
            if len(idx):
                take[f] = idx
        if not take:
            continue
        allidx = np.unique(np.concatenate(list(take.values())))
        tab = pf.read(columns=['smiles', 'ik14']).to_pandas().iloc[allidx]
        tab.index = allidx
        for f, idx in take.items():
            rows = tab.loc[idx]
            for ik, s in zip(rows.ik14, rows.smiles):
                if ik in exclude_ik or '.' in s:
                    continue
                if formula_of(s)[0] == f:
                    pools[f].append((ik, s, 'pubchem'))
                    n_pc += 1
        log(f'decoys pubchem {os.path.basename(p)}: {len(sub)} formulas, {len(allidx):,} sampled ({time.time() - t0:.0f}s)')
    log(f'decoys pubchem total {n_pc:,}')
    return pools


def build_train_groups(meta, sel, pools, seed, n_dec=31, min_dec=4, caps=(8, 12)):
    """Assemble candidate lists per selected spectrum (no spectra yet)."""
    rng = np.random.default_rng(seed + 1)
    groups, skipped = [], 0
    for r in sel.itertuples():
        pool = pools.get(r.formula, [])
        seen = {r.inchikey14}
        by = {'train': [], 'np': [], 'pubchem': []}
        for ik, s, src in pool:
            if ik in seen:
                continue
            seen.add(ik)
            by['np' if src in ('coconut', 'lotus') else src].append((ik, s, src))
        dec = []
        for key, cap in (('train', caps[0]), ('np', caps[1])):
            lst = by[key]
            if len(lst) > cap:
                lst = [lst[i] for i in rng.choice(len(lst), cap, replace=False)]
            dec += lst
        rest = [x for k in ('pubchem', 'np', 'train') for x in by[k] if x not in dec]
        need = n_dec - len(dec)
        if need > 0 and rest:
            pick = rng.choice(len(rest), min(need, len(rest)), replace=False)
            dec += [rest[i] for i in pick]
        if len(dec) < min_dec:
            skipped += 1
            continue
        cands = [(r.inchikey14, r.normalized_smiles, SRC['true'], 1, -1, float('nan'), r.formula)]
        cands += [(ik, s, SRC[src], 0, -1, float('nan'), r.formula) for ik, s, src in dec]
        groups.append(dict(row=int(r.Index), cands=cands,
                           meta=dict(key=f'tr{int(r.Index)}', ik14=r.inchikey14, formula=r.formula, adduct=r.adduct,
                                     lib=r.ingest_lib, row=int(r.Index))))
    return groups, skipped


def attach_train_spectra(train_path, groups, log):
    """Read ms2 arrays only for the selected rows (by row group)."""
    import pyarrow.parquet as pq
    pf = pq.ParquetFile(train_path)
    rg_start = np.r_[0, np.cumsum([pf.metadata.row_group(i).num_rows for i in range(pf.num_row_groups)])]
    rows = np.array(sorted(g['row'] for g in groups))
    want = {}
    for i in range(pf.num_row_groups):
        a, b = np.searchsorted(rows, rg_start[i]), np.searchsorted(rows, rg_start[i + 1])
        if b > a:
            want[i] = rows[a:b]
    spec = {}
    cols = ['ms2_mzs', 'ms2_normalized_intensities', 'precursor_mz', 'ionization_mode', 'adduct', 'instrument_type',
            'collision_energy_ev', 'num_peaks']
    t0 = time.time()
    for i, rr in want.items():
        t = pf.read_row_group(i, columns=cols).to_pandas()
        for r in rr:
            x = t.iloc[r - rg_start[i]]
            spec[int(r)] = (x.ms2_mzs, x.ms2_normalized_intensities, x.precursor_mz, x.ionization_mode, x.adduct,
                            x.instrument_type, _ce_mean(x.collision_energy_ev), int(x.num_peaks))
    log(f'spectra read for {len(spec):,} rows from {len(want)} row groups ({time.time() - t0:.0f}s)')
    for g in groups:
        g['spec'] = spec[g['row']]
    return groups


def run_train(train_path, exclude_rows_path, exclude_ik_path, coconut_path, lotus_path, pubchem_dir, out_dir, shard,
              n_shards, groups_per_shard, workers, deadline, log, seed=20261205, chunk=1000):
    t0 = time.time()
    meta = pd.read_parquet(train_path, columns=['ingest_lib', 'normalized_smiles', 'inchikey14', 'ionization_mode',
                                                'instrument_type', 'adduct', 'precursor_mz', 'precursor_error_ppm',
                                                'num_peaks'])
    excl_rows = np.load(exclude_rows_path)
    excl_ik = set(open(exclude_ik_path).read().split())
    keep = np.ones(len(meta), bool)
    keep[excl_rows] = False
    keep &= meta.adduct.isin(ADDUCT_LIST).to_numpy() & (meta.num_peaks.to_numpy() >= 5)
    keep &= (meta.precursor_error_ppm.abs().fillna(0).to_numpy() <= 10)
    keep &= ~meta.inchikey14.isin(excl_ik).to_numpy()
    cand_meta = meta[keep]
    log(f'train rows {len(meta):,}; eligible after holdout exclusion / adduct / ppm / peaks filters {len(cand_meta):,}')
    sel = select_rows(cand_meta, groups_per_shard * n_shards, seed)
    sel = sel.iloc[shard::n_shards]
    # formulas of the selected true structures (RDKit, same function as for decoys)
    fm = {s: formula_of(s) for s in sel.normalized_smiles.unique()}
    sel = sel.assign(formula=[fm[s][0] for s in sel.normalized_smiles], fmass=[fm[s][1] for s in sel.normalized_smiles])
    sel = sel[sel.formula.notna()]
    log(f'shard {shard}/{n_shards}: {len(sel):,} spectra selected ({(sel.instrument_type == "timsTOF").mean():.0%} timsTOF), '
        f'{sel.formula.nunique():,} formulas ({time.time() - t0:.0f}s)')
    need = sel.groupby('formula').fmass.first().reset_index().rename(columns={'fmass': 'mass'})
    # train-structure decoy table (unique structures outside the holdout set), formula by RDKit for mass-near ones
    ts = meta[~meta.inchikey14.isin(excl_ik)].drop_duplicates('inchikey14')[['inchikey14', 'normalized_smiles']]
    ts = ts.rename(columns={'inchikey14': 'ik14', 'normalized_smiles': 'smiles'})
    t1 = time.time()
    ts = ts.assign(mass=[(lambda m: rdMolDescriptors.CalcExactMolWt(m) if m is not None else np.nan)(Chem.MolFromSmiles(s))
                         for s in ts.smiles])
    ts = ts[ts.mass.notna()].sort_values('mass')
    log(f'train structures for decoys: {len(ts):,} ({time.time() - t1:.0f}s)')
    co = pd.read_parquet(coconut_path, columns=['smiles', 'ik14', 'mass']) if coconut_path else None
    lo = pd.read_parquet(lotus_path, columns=['smiles', 'ik14', 'mass']) if lotus_path else None
    parts = (sorted(glob.glob(os.path.join(pubchem_dir, 'part_*.parquet'))) if isinstance(pubchem_dir, str)
             else list(pubchem_dir or []))
    pools = mine_decoys(need, ts, co, lo, parts, excl_ik, seed + shard, log)
    groups, skipped = build_train_groups(meta, sel, pools, seed + shard)
    nd = np.array([len(g['cands']) - 1 for g in groups])
    log(f'groups {len(groups):,} (skipped {skipped:,} with < 4 decoys); decoys per group mean {nd.mean():.1f}, '
        f'median {np.median(nd):.0f}')
    groups = attach_train_spectra(train_path, groups, log)
    st = run_pool(groups, out_dir, chunk, workers, deadline, log)
    st.update(shard=shard, n_shards=n_shards, selected=int(len(sel)), skipped_lt4=int(skipped),
              decoys_mean=float(nd.mean()) if len(nd) else 0.0)
    return st


# ------------------------------------------------------------------------------------------------ holdout groups
def run_holdout(test_path, top_path, sol_meta_path, sol_path, out_dir, top_k, workers, deadline, log, chunk=500):
    T = pd.read_parquet(test_path)
    C = pd.read_parquet(top_path)
    C = C[C.orig_rank <= top_k]
    sm = pd.read_csv(sol_meta_path)[['molecule_id', 'ik14', 'sim_class']]
    sol = pd.read_csv(sol_path)[['molecule_id', 'smiles']]
    ans = dict(zip(sm.molecule_id, sm.ik14))
    cls = dict(zip(sm.molecule_id, sm.sim_class.astype(str)))
    afo = {m: (formula_of(s)[0] or '') for m, s in zip(sol.molecule_id, sol.smiles)}
    fo = {s: formula_of(s)[0] for s in C.smiles.unique()}
    log(f'holdout: {T.molecule_id.nunique()} molecules, {len(T)} spectra, {len(C):,} candidates (top {top_k}), '
        f'{len(fo):,} unique SMILES')
    byc = {m: g.sort_values('orig_rank') for m, g in C.groupby('molecule_id')}
    groups = []
    for r in T.itertuples():
        g = byc.get(r.molecule_id)
        if g is None:
            continue
        a = ans.get(r.molecule_id, '')
        cands = [(ik, s, SRC['holdout'], int(ik == a), int(rk), float(sc), fo[s])
                 for ik, s, rk, sc in zip(g.ik14, g.smiles, g.orig_rank, g.model_score)]
        ce = _ce_mean(r.collision_energy_ev) if r.collision_energy_ev is not None else float('nan')
        groups.append(dict(spec=(r.ms2_mzs, r.ms2_normalized_intensities, r.precursor_mz, r.ionization_mode, r.adduct,
                                 r.instrument_type, ce, len(r.ms2_mzs)),
                           cands=cands,
                           meta=dict(key=f'{r.molecule_id}|{r.spectrum_id}', ik14=a, formula=afo.get(r.molecule_id, ''),
                                     adduct=r.adduct, lib=cls.get(r.molecule_id, ''), row=-1)))
    groups.sort(key=lambda g: g['meta']['key'])   # molecule-contiguous, so fragment caches are shared in a batch
    st = run_pool(groups, out_dir, chunk, workers, deadline, log, prefix='ho')
    st.update(molecules=int(T.molecule_id.nunique()), top_k=top_k)
    return st
