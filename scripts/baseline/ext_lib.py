"""External reference library (MassBank / MoNA / GNPS, built by scripts/data/build_ext_library.py): precursor-matched
spectral search + rank-1 rule, applied after the final ranking.

Rule (public-notebook recipe, research/public_notebooks_1110_*.md): for each query molecule take the best external hit
over its spectra with |prec_lib - prec_query| <= PPM ppm + ABS_TOL Da, same polarity; if cosine >= TAU with >= K_PEAKS
matched peaks and our own train-library match for the molecule (max lib_max over its candidates) is < OWN_MAX, the hit
structure goes to rank 1 (inserted if absent, InChIKey14-deduplicated). Cosine = the same binned (0.01 Da, +-1 bin)
sqrt-intensity cosine as features.py; matched peaks = library peaks within +-1 bin of a query peak.
"""
import time
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp

PPM, ABS_TOL, TAU, K_PEAKS, OWN_MAX = 10.0, 0.002, 0.85, 6, 0.90   # stricter than public 0.80/4: our binned cosine runs higher


def log(msg):
    print(f'[ext_lib] {msg}', flush=True)


def load(ext_dir):
    from features import BIN, NBINS
    d = Path(ext_dir)
    meta = pd.read_parquet(d / 'ext_meta.parquet', columns=['ik14', 'smiles', 'prec_mz', 'mode', 'source'])
    z = np.load(d / 'ext_spec.npz')
    mz, it, off = z['mz'], z['it'], z['off']
    cols = np.minimum((mz / BIN).round().astype(np.int64), NBINS - 1)
    L = sp.csr_matrix((it.astype(np.float32), cols, off), shape=(len(off) - 1, NBINS))
    L.sum_duplicates()
    B = L.copy()
    B.data[:] = 1.0                                    # peak indicator (matched-peak count)
    by_mode = {}
    for m in ['positive', 'negative']:
        rows = np.flatnonzero(meta['mode'].to_numpy() == m)
        rows = rows[np.argsort(meta.prec_mz.to_numpy()[rows], kind='stable')]
        by_mode[m] = (rows, meta.prec_mz.to_numpy()[rows])
    return meta, L.tocsr(), B.tocsr(), by_mode


def search(queries_path, ext_dir, holdout_fix=False, mols=None):
    """Best external hit per (molecule, ik14): DataFrame(molecule_id, ik14, smiles, ext_cos, ext_npk)."""
    import features as fe
    fe.HOLDOUT_FIX = holdout_fix
    t0 = time.time()
    meta, L, B, by_mode = load(ext_dir)
    log(f'external library {L.shape[0]} spectra, {meta.ik14.nunique()} structures ({time.time() - t0:.0f}s)')
    q = pd.read_parquet(queries_path)
    if mols is not None:
        q = q[q.molecule_id.isin(set(mols))]
    q = fe.prepare_queries(q)
    out = []
    for r in q.itertuples(index=False):
        if len(r.mz) < 3 or r.mode not in by_mode:
            continue
        rows, pm = by_mode[r.mode]
        tol = r.prec * PPM * 1e-6 + ABS_TOL
        lo, hi = np.searchsorted(pm, [r.prec - tol, r.prec + tol])
        if hi <= lo:
            continue
        idx = rows[lo:hi]
        qv = fe.query_vector(r.mz, r.it)
        cos = np.asarray(L[idx] @ qv).ravel()
        npk = np.asarray(B[idx] @ (qv > 0).astype(np.float32)).ravel()
        out.append(pd.DataFrame({'molecule_id': r.molecule_id, 'row': idx, 'ext_cos': cos, 'ext_npk': npk}))
    if not out:
        return pd.DataFrame(columns=['molecule_id', 'ik14', 'smiles', 'ext_cos', 'ext_npk'])
    H = pd.concat(out, ignore_index=True)
    H['ik14'] = meta.ik14.to_numpy()[H.row]
    H['smiles'] = meta.smiles.to_numpy()[H.row]
    H = (H.sort_values(['molecule_id', 'ext_cos'], ascending=[True, False])
         .drop_duplicates(['molecule_id', 'ik14']).drop(columns='row'))
    log(f'hits for {H.molecule_id.nunique()} molecules, {int(((H.ext_cos >= TAU) & (H.ext_npk >= K_PEAKS)).sum())} '
        f'pass cos>={TAU}, peaks>={K_PEAKS} ({time.time() - t0:.0f}s)')
    return H


def apply_rule(T, H, own_best):
    """T: final top list (molecule_id, ik14, smiles, _s; higher _s = better). own_best: Series molecule_id -> max
    train-library cosine. Returns (T with promoted hits, number of molecules changed)."""
    ok = H[(H.ext_cos >= TAU) & (H.ext_npk >= K_PEAKS)]
    ok = ok[own_best.reindex(ok.molecule_id).fillna(0).to_numpy() < OWN_MAX]
    best = ok.sort_values(['molecule_id', 'ext_cos'], ascending=[True, False]).drop_duplicates('molecule_id')
    if best.empty:
        return T, 0
    top = T.groupby('molecule_id')._s.max()
    T = T[~T.set_index(['molecule_id', 'ik14']).index.isin(best.set_index(['molecule_id', 'ik14']).index)]
    add = best.assign(_s=top.reindex(best.molecule_id).fillna(0).to_numpy() + 1.0)[['molecule_id', 'ik14', 'smiles', '_s']]
    return pd.concat([T, add], ignore_index=True), len(best)
