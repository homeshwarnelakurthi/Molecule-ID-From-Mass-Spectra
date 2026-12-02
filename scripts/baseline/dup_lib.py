"""Exact library-duplicate rule (v15 probe).

Almost every real test spectrum (396/400 molecules) has an exact copy in the training library: plain cosine >= 0.999
on L2-normalised sqrt intensities, same precursor mass, 3-64 matched peaks. The first-stage / stage-2 rankers never saw
that situation (holdout queries have no identical library spectrum), so they put the duplicated structure only at rank 1-4.
This rule moves the duplicated structure(s) to the top of the final list; everything else keeps its order.

search(queries, tag) -> DataFrame(molecule_id, ik14, smiles, cos, n_match)
apply_rule(T, H)     -> (T with the duplicates on top, number of molecules changed)
"""
import time

import numpy as np
import pandas as pd

from common import WORK

COS_MIN = 0.999      # plain cosine of the best spectrum pair
NPK_MIN = 3          # matched peaks


def log(msg):
    print(f'[dup_lib] {msg}', flush=True)


def search(queries, tag, holdout_fix=False, cap=6):
    import analog
    import features as fe
    fe.HOLDOUT_FIX = holdout_fix
    t0 = time.time()
    lib = analog.load_lib(tag, cap=cap)
    st = pd.read_parquet(WORK / tag / 'structs.parquet', columns=['struct_id', 'ik14', 'smiles'])
    q = fe.prepare_queries(pd.read_parquet(queries))
    out = []
    for n, (mid, g) in enumerate(q.groupby('molecule_id', sort=False)):
        h = analog.search_molecule(g, lib, 300, 20)
        if h is not None and len(h):
            h = h[(h.cos >= COS_MIN) & (h.n_match >= NPK_MIN)]
            if len(h):
                out.append(h.assign(molecule_id=mid))
        if (n + 1) % 100 == 0:
            log(f'{n + 1} molecules ({time.time() - t0:.0f}s)')
    if not out:
        return pd.DataFrame(columns=['molecule_id', 'ik14', 'smiles', 'cos', 'n_match'])
    H = pd.concat(out, ignore_index=True).merge(st, on='struct_id', how='left')
    H = H[H.smiles.notna()]
    log(f'exact duplicates for {H.molecule_id.nunique()}/{q.molecule_id.nunique()} molecules, '
        f'{len(H)} structures ({time.time() - t0:.0f}s)')
    return H[['molecule_id', 'ik14', 'smiles', 'cos', 'n_match']]


def apply_rule(T, H):
    """T: final list (molecule_id, ik14, smiles, _s; higher = better). Duplicated structures go on top (more matched
    peaks first), the rest keeps its order."""
    if H is None or not len(H):
        return T, 0
    H = (H.sort_values(['molecule_id', 'n_match', 'cos'], ascending=[True, False, False])
         .drop_duplicates(['molecule_id', 'ik14']))
    H = H.assign(_o=H.groupby('molecule_id').cumcount())
    top = T.groupby('molecule_id')._s.max()
    H = H[H.molecule_id.isin(top.index)]
    first = T.sort_values(['molecule_id', '_s'], ascending=[True, False]).drop_duplicates('molecule_id').set_index('molecule_id').ik14
    h1 = H[H._o == 0].set_index('molecule_id').ik14
    changed = int((first.reindex(h1.index) != h1).sum())
    T = T[~T.set_index(['molecule_id', 'ik14']).index.isin(H.set_index(['molecule_id', 'ik14']).index)]
    add = H.assign(_s=top.reindex(H.molecule_id).to_numpy() + 10.0 - 0.01 * H._o.to_numpy())[['molecule_id', 'ik14', 'smiles', '_s']]
    return pd.concat([T, add], ignore_index=True), changed
