"""Add the PubChem tier and fingerprint-model features to a feature table.

python -I scripts/baseline/fp_features.py --tag holdout --feats feats_holdout.parquet --holdout [--pubchem]
-> writes feats_<name>_fp.parquet with extra columns: in_pubchem, fp_ll, fp_ll_z, fp_cos, fp_rank
"""
import argparse
import glob
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parent))
import features as fe  # noqa: E402
from build_candidates import fp_chunk  # noqa: E402
from common import DATA, WORK  # noqa: E402
from fp_model import ion_prec, load_model, predict_probs, tokenize  # noqa: E402


def load_pubchem():
    """Mass-sorted PubChem tier built by build_pubchem_ext.py ('pure' PubChem shards + all train structures)."""
    t = pq.read_table(WORK / 'pubchem_ext.parquet', columns=['smiles', 'ik14', 'mass'])
    return t, t.column('mass').to_numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tag', required=True)
    ap.add_argument('--feats', required=True)
    ap.add_argument('--queries', default=str(DATA / 'holdout/test.parquet'))
    ap.add_argument('--holdout', action='store_true')
    ap.add_argument('--pubchem', action='store_true')
    ap.add_argument('--ppm', type=float, default=10.0)
    ap.add_argument('--max-pubchem', type=int, default=2000)
    ap.add_argument('--model', default='fpnet.pt')
    ap.add_argument('--suffix', default='')
    a = ap.parse_args()
    t0 = time.time()
    out = WORK / a.tag
    fe.HOLDOUT_FIX = a.holdout
    F = pd.read_parquet(out / a.feats)
    cands = pd.read_parquet(out / 'cands.parquet', columns=['cand_id', 'smiles'])
    cfp = np.load(out / 'cand_fp.npy')
    q = fe.prepare_queries(pd.read_parquet(a.queries))
    model = load_model(a.tag, a.model)

    # oracle filter data for holdout class 3
    ans_fp, excl = {}, {}
    if a.holdout:
        sol = pd.read_csv(DATA / 'holdout/solution_meta.csv')
        hs = pd.read_csv(DATA / 'holdout/holdout_structures.csv').set_index('ik14').smiles.to_dict()
        c3 = sol[sol.sim_class == 3]
        fps, ok = fp_chunk([hs[k] for k in c3.ik14])
        ans_fp = {m: f for m, f, k in zip(c3.molecule_id, fps, ok) if k}
        excl = pd.read_csv(DATA / 'holdout/candidate_exclude.csv').groupby('molecule_id').ik14.apply(set).to_dict()

    if a.pubchem:
        pct, pcm = load_pubchem()
        print(f'pubchem loaded: {len(pcm)} rows ({time.time() - t0:.0f}s)', flush=True)

    parts = []
    for n, (mid, g) in enumerate(q.groupby('molecule_id', sort=False)):
        f = F[F.molecule_id == mid].copy()
        f['in_pubchem'] = False
        fp_rows = cfp[f.cand_id.to_numpy()] if len(f) else np.zeros((0, 256), np.uint8)
        smiles = cands.smiles.to_numpy()[f.cand_id.to_numpy()] if len(f) else np.zeros(0, object)
        M = float(np.median(g.M))
        if a.pubchem:
            tol = M * a.ppm * 1e-6
            lo, hi = np.searchsorted(pcm, [M - tol, M + tol])
            if hi - lo > a.max_pubchem:           # keep the closest in mass
                mid_i = np.searchsorted(pcm, M)
                lo, hi = max(lo, mid_i - a.max_pubchem // 2), min(hi, mid_i + a.max_pubchem // 2)
            if hi > lo:
                sl = pct.slice(lo, hi - lo).to_pandas()
                have = set(f.ik14)
                sl = sl[~sl.ik14.isin(have)].drop_duplicates('ik14')
                if mid in excl:
                    sl = sl[~sl.ik14.isin(excl[mid])]
                if len(sl):
                    pfp, ok = fp_chunk(sl.smiles.tolist())
                    sl, pfp = sl[ok], pfp[ok]
                    if mid in ans_fp and len(sl):
                        keep = fe.tanimoto_packed(ans_fp[mid], pfp) < 0.7
                        sl, pfp = sl[keep], pfp[keep]
                    if len(sl):
                        add = pd.DataFrame({'molecule_id': mid, 'cand_id': -1, 'ik14': sl.ik14.to_numpy(),
                                            'mass_ppm': (sl.mass.to_numpy() - M) / M * 1e6, 'lib_max': 0.0,
                                            'lib_mean': 0.0, 'lib_n': 0, 'in_train': False, 'in_coconut': False,
                                            'in_lotus': False, 'in_pubchem': True})
                        f = pd.concat([f, add], ignore_index=True)
                        fp_rows = np.concatenate([fp_rows, pfp])
                        smiles = np.concatenate([smiles, sl.smiles.to_numpy()])
        if len(f) == 0:
            continue
        # fingerprint model: mean probability over the molecule's spectra
        items = [tokenize(r.mz, r.it, r.M, ion_prec(r.M, r.adduct), r.adduct, r.mode, np.nan)
                 for r in g.itertuples() if len(r.mz) >= 3]
        if items:
            P = predict_probs(model, items).mean(0).clip(1e-4, 1 - 1e-4)
            bits = np.unpackbits(fp_rows, axis=1).astype(np.float32)
            lp, lq = np.log(P), np.log1p(-P)
            ll = bits @ lp + (1 - bits) @ lq
            cos = bits @ P / (np.sqrt(bits.sum(1)) * np.linalg.norm(P) + 1e-9)
        else:
            ll = np.zeros(len(f)); cos = np.zeros(len(f))
        f['fp_ll'] = ll
        f['fp_cos'] = cos
        f['fp_ll_z'] = (ll - ll.mean()) / (ll.std() + 1e-6)
        f['fp_rank'] = pd.Series(ll).rank(ascending=False).to_numpy()
        f['smiles'] = smiles
        f['n_cands'] = len(f)
        parts.append(f)
        if (n + 1) % 200 == 0:
            print(f'{n + 1} molecules ({time.time() - t0:.0f}s)', flush=True)
    G = pd.concat(parts, ignore_index=True)
    name = Path(a.feats).stem + ('_pc' if a.pubchem else '') + '_fp' + a.suffix + '.parquet'
    G.to_parquet(out / name, index=False)
    print(f'done -> {name}: {G.molecule_id.nunique()} molecules, {len(G)} rows, median cands '
          f'{G.groupby("molecule_id").size().median():.0f} ({time.time() - t0:.0f}s)')


if __name__ == '__main__':
    main()
