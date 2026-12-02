"""Candidate retrieval + per-candidate features for a query set (holdout or real test).

Output: data/work/<tag>/feats_<name>.parquet with one row per (molecule_id, cand_id) and features.

Holdout mode (--holdout) applies the class-3 candidate exclusions of validation_design.md:
  - candidate_exclude.csv (train-tier neighbours, per molecule)
  - external tiers: drop candidates with Morgan Tanimoto >= 0.7 to the answer for class-3 molecules (oracle filter).
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ADDUCTS, DATA, ELECTRON, WORK, needs_electron_fix, preprocess  # noqa: E402

BIN = 0.01
NBINS = 200_000          # up to m/z 2000
POPCOUNT = np.array([bin(i).count('1') for i in range(256)], np.uint8)


def load_library(tag):
    d = WORK / tag
    meta = pd.read_parquet(d / 'lib_meta.parquet', columns=['struct_id', 'mode', 'family', 'adduct', 'lib'])
    z = np.load(d / 'lib_spec.npz')
    mz, it, off = z['mz'], z['it'], z['off']
    cols = np.minimum((mz / BIN).round().astype(np.int64), NBINS - 1)
    L = sp.csr_matrix((it, cols, off), shape=(len(off) - 1, NBINS))
    L.sum_duplicates()
    # struct_id -> spectrum indices
    order = np.argsort(meta.struct_id.to_numpy(), kind='stable')
    sids = meta.struct_id.to_numpy()[order]
    bounds = np.searchsorted(sids, np.arange(sids.max() + 2))
    return meta, L, order, bounds


def query_vector(mz, it):
    b = np.minimum((mz / BIN).round().astype(np.int64), NBINS - 1)
    cols = np.concatenate([b - 1, b, b + 1])
    vals = np.concatenate([it, it, it])
    v = np.zeros(NBINS, np.float32)
    np.maximum.at(v, cols, vals)
    return v


def tanimoto_packed(a, B):
    inter = POPCOUNT[np.bitwise_and(B, a)].sum(1).astype(np.float32)
    union = POPCOUNT[np.bitwise_or(B, a)].sum(1).astype(np.float32)
    return inter / np.maximum(union, 1)


def prepare_queries(q):
    rows = []
    for r in q.itertuples(index=False):
        if r.adduct not in ADDUCTS:
            continue
        n, z, d = ADDUCTS[r.adduct]
        prec = r.precursor_mz
        fix = needs_electron_fix(None, r.ionization_mode, r.instrument_type) and HOLDOUT_FIX
        mz = np.asarray(r.ms2_mzs, np.float64)
        if fix:
            prec -= ELECTRON
            mz = mz - ELECTRON
        sm, si = preprocess(mz, r.ms2_normalized_intensities, prec)
        ce = r.collision_energy_ev
        ce = float(np.mean(ce)) if ce is not None and len(ce) else np.nan
        rows.append((r.molecule_id, r.spectrum_id, r.ionization_mode, r.adduct, (prec * abs(z) - d) / n, sm, si,
                     prec, ce))
    return pd.DataFrame(rows, columns=['molecule_id', 'spectrum_id', 'mode', 'adduct', 'M', 'mz', 'it', 'prec', 'ce'])


HOLDOUT_FIX = True


def main():
    global HOLDOUT_FIX
    ap = argparse.ArgumentParser()
    ap.add_argument('--tag', required=True)
    ap.add_argument('--queries', default=str(DATA / 'holdout/test.parquet'))
    ap.add_argument('--name', default='holdout')
    ap.add_argument('--holdout', action='store_true')
    ap.add_argument('--ppm', type=float, default=10.0)
    ap.add_argument('--max-cands', type=int, default=3000)
    a = ap.parse_args()
    # Holdout queries come from train rows that still carry the enveda electron offset; the hidden test does not.
    HOLDOUT_FIX = a.holdout
    out = WORK / a.tag
    t0 = time.time()
    meta, L, order, bounds = load_library(a.tag)
    lib_mode = meta['mode'].to_numpy()
    cands = pd.read_parquet(out / 'cands.parquet')
    cfp = np.load(out / 'cand_fp.npy')
    cmass = cands.mass.to_numpy()
    c_sid = cands.struct_id.to_numpy()
    print(f'loaded library {L.shape[0]} spectra, {len(cands)} candidates ({time.time() - t0:.0f}s)', flush=True)

    q = prepare_queries(pd.read_parquet(a.queries))
    excl = {}
    ans_fp = {}
    if a.holdout:
        ce = pd.read_csv(DATA / 'holdout/candidate_exclude.csv')
        excl = ce.groupby('molecule_id').ik14.apply(set).to_dict()
        hs = pd.read_csv(DATA / 'holdout/holdout_structures.csv')
        sol = pd.read_csv(DATA / 'holdout/solution_meta.csv') if (DATA / 'holdout/solution_meta.csv').exists() else None
        from build_candidates import fp_chunk
        mol2ik = sol.set_index('molecule_id')['ik14'].to_dict() if sol is not None and 'ik14' in sol else {}
        cls = sol.set_index('molecule_id')['sim_class'].to_dict() if sol is not None and 'sim_class' in sol else {}
        ik2smi = hs.set_index('ik14').smiles.to_dict()
        c3 = [m for m, c in cls.items() if c == 3]
        fps, ok = fp_chunk([ik2smi[mol2ik[m]] for m in c3])
        ans_fp = {m: f for m, f, k in zip(c3, fps, ok) if k}
        print(f'holdout exclusions: {len(excl)} molecules with train-tier exclusions, {len(ans_fp)} class-3 oracle filters')

    out_rows = []
    for mid, g in q.groupby('molecule_id', sort=False):
        M = float(np.median(g.M))
        tol = M * a.ppm * 1e-6
        lo, hi = np.searchsorted(cmass, [M - tol, M + tol])
        idx = np.arange(lo, hi)
        if mid in excl:
            idx = idx[~np.isin(cands.ik14.to_numpy()[idx], list(excl[mid]))]
        if mid in ans_fp and len(idx):
            tc = tanimoto_packed(ans_fp[mid], cfp[idx])
            idx = idx[(tc < 0.7) | (c_sid[idx] >= 0)]   # train tier already handled by candidate_exclude
        if len(idx) == 0:
            continue
        # library similarity per candidate
        qv = {m: [query_vector(r.mz, r.it) for r in gg.itertuples() if len(r.mz) >= 3] for m, gg in g.groupby('mode')}
        lib_max = np.zeros(len(idx), np.float32)
        lib_n = np.zeros(len(idx), np.int32)
        lib_mean = np.zeros(len(idx), np.float32)
        sids = c_sid[idx]
        has = np.where(sids >= 0)[0]
        if len(has):
            spec_lists = [order[bounds[s]:bounds[s + 1]] for s in sids[has]]
            flat = np.concatenate(spec_lists) if spec_lists else np.zeros(0, np.int64)
            owner = np.repeat(np.arange(len(has)), [len(x) for x in spec_lists])
            best = np.zeros(len(flat), np.float32)
            for m, vecs in qv.items():
                if not vecs:
                    continue
                sel = lib_mode[flat] == m
                if not sel.any():
                    continue
                Q = np.stack(vecs, 1)                       # NBINS x nq
                s = (L[flat[sel]] @ Q).max(1)
                best[sel] = np.maximum(best[sel], s)
            lib_n[has] = np.bincount(owner, minlength=len(has))
            lib_max[has] = np.maximum.reduceat(best, np.r_[0, np.cumsum([len(x) for x in spec_lists])[:-1]]) if len(flat) else 0
            sums = np.bincount(owner, weights=best, minlength=len(has))
            lib_mean[has] = sums / np.maximum(lib_n[has], 1)
        f = pd.DataFrame({
            'molecule_id': mid, 'cand_id': cands.cand_id.to_numpy()[idx], 'ik14': cands.ik14.to_numpy()[idx],
            'mass_ppm': (cmass[idx] - M) / M * 1e6, 'lib_max': lib_max, 'lib_mean': lib_mean, 'lib_n': lib_n,
            'in_train': cands.in_train.to_numpy()[idx], 'in_coconut': cands.in_coconut.to_numpy()[idx],
            'in_lotus': cands.in_lotus.to_numpy()[idx], 'n_cands': len(idx),
            'n_spec': len(g), 'has_pos': (g['mode'] == 'positive').any(), 'has_neg': (g['mode'] == 'negative').any(),
        })
        out_rows.append(f)
        if len(out_rows) % 200 == 0:
            print(f'{len(out_rows)} molecules ({time.time() - t0:.0f}s)', flush=True)
    F = pd.concat(out_rows, ignore_index=True)
    F.to_parquet(out / f'feats_{a.name}.parquet', index=False)
    print(f'done: {F.molecule_id.nunique()} molecules, {len(F)} rows, median cands '
          f'{F.groupby("molecule_id").size().median():.0f} ({time.time() - t0:.0f}s)')


if __name__ == '__main__':
    main()
