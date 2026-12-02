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
    """LEGACY mass-sorted PubChem tier built by build_pubchem_ext.py ('pure' PubChem shards + ALL train structures).
    Note: injecting all train structures guarantees every holdout class-2 answer is in the pool, which overstated
    class-2 recall versus the real test (LB probe 2026-11-09). Prefer PubChemFull."""
    t = pq.read_table(WORK / 'pubchem_ext.parquet', columns=['smiles', 'ik14', 'mass'])
    return t, t.column('mass').to_numpy()


_POOL = None


def fp_parallel(smiles, chunk=2000):
    """Morgan FPs for many SMILES using a process pool (workers set by --fp-workers; 1 = in-process)."""
    if _POOL is None or len(smiles) < 2 * chunk:
        return fp_chunk(smiles)
    parts = [smiles[i:i + chunk] for i in range(0, len(smiles), chunk)]
    res = list(_POOL.map(fp_chunk, parts))
    return np.concatenate([r[0] for r in res]), np.concatenate([r[1] for r in res])


def fp_loglik(packed, P):
    bits = np.unpackbits(packed, axis=1).astype(np.float32)
    return bits @ np.log(P) + (1 - bits) @ np.log1p(-P)


class PubChemFull:
    """Complete PubChem candidate table from build_candidate_dbs.py pubchem_full (mass-sorted part files + index.json,
    small row groups). window(lo, hi) reads only the row groups whose mass statistics overlap [lo, hi]."""

    def __init__(self, root=None, drop_multi=True):
        import json
        self.root = Path(root or DATA / 'external_rebuilt/pubchem_full')
        idx = json.loads((self.root / 'index.json').read_text())
        parts = idx['parts'] if isinstance(idx, dict) and 'parts' in idx else idx
        self.parts = [(self.root / p['file'], float(p['min_mass']), float(p['max_mass'])) for p in parts]
        self.drop_multi = drop_multi
        cols_avail = idx.get('columns', []) if isinstance(idx, dict) else []
        self.flags = [c for c in (['multi', 'isotopic'] if drop_multi else []) if not cols_avail or c in cols_avail]
        self.cols = ['smiles', 'ik14', 'mass'] + self.flags

    def window(self, lo, hi):
        tabs = [pq.read_table(f, columns=self.cols, filters=[('mass', '>=', lo), ('mass', '<=', hi)])
                for f, a, b in self.parts if b >= lo and a <= hi]
        if not tabs:
            return pd.DataFrame(columns=['smiles', 'ik14', 'mass'])
        d = pa.concat_tables(tabs).to_pandas()
        for c in self.flags:                      # drop salts/mixtures and isotope-labelled records
            d = d[~d[c].astype(bool)]
        d = d.drop(columns=self.flags)
        return d.reset_index(drop=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tag', required=True)
    ap.add_argument('--feats', required=True)
    ap.add_argument('--queries', default=str(DATA / 'holdout/test.parquet'))
    ap.add_argument('--holdout', action='store_true')
    ap.add_argument('--pubchem', action='store_true')
    ap.add_argument('--ppm', type=float, default=10.0)
    ap.add_argument('--max-pubchem', type=int, default=2000)
    ap.add_argument('--model', default='fpnet.pt', help='model file; comma-separated list = ensemble (probabilities averaged)')
    ap.add_argument('--model-weights', default='', help='comma-separated ensemble weights (default: equal)')
    ap.add_argument('--prefilter', choices=['mass', 'fp'], default='mass',
                    help="how to cap the PubChem window: 'mass' = closest in mass (cuts isomer groups arbitrarily), "
                         "'fp' = fingerprint every window candidate and keep the top --max-pubchem by model log-likelihood")
    ap.add_argument('--max-window', type=int, default=40000, help='hard cap on window size before fp pre-filtering')
    ap.add_argument('--fp-workers', type=int, default=1, help='process pool size for candidate fingerprinting')
    ap.add_argument('--pubchem-src', choices=['ext', 'full'], default='ext',
                    help="'full' = complete PubChem from build_candidate_dbs.py (no train-structure injection)")
    ap.add_argument('--model-type', default='1',
                    help='1 = EmbeddingBag MLP (fp_model), 2 = PeakFormer (fp_model2); comma-separated per --model entry')
    ap.add_argument('--suffix', default='')
    a = ap.parse_args()
    t0 = time.time()
    out = WORK / a.tag
    fe.HOLDOUT_FIX = a.holdout
    F = pd.read_parquet(out / a.feats)
    cands = pd.read_parquet(out / 'cands.parquet', columns=['cand_id', 'smiles'])
    cfp = np.load(out / 'cand_fp.npy')
    q = fe.prepare_queries(pd.read_parquet(a.queries))
    names = [m for m in a.model.split(',') if m]
    types = [int(t) for t in str(a.model_type).split(',')]
    types = types * len(names) if len(types) == 1 else types
    weights = [float(w) for w in a.model_weights.split(',')] if a.model_weights else [1.0] * len(names)
    assert len(types) == len(names) == len(weights), (names, types, weights)
    weights = [w / sum(weights) for w in weights]
    models = []
    for nm, ty in zip(names, types):
        if ty == 2:
            from fp_model2 import load_model2
            models.append((load_model2(WORK / a.tag / nm), 2))
        else:
            models.append((load_model(a.tag, nm), 1))
    print(f'fingerprint model(s): {list(zip(names, types, [round(w, 3) for w in weights]))}', flush=True)

    # oracle filter data for holdout class 3
    ans_fp, excl = {}, {}
    if a.holdout:
        sol = pd.read_csv(DATA / 'holdout/solution_meta.csv')
        hs = pd.read_csv(DATA / 'holdout/holdout_structures.csv').set_index('ik14').smiles.to_dict()
        c3 = sol[sol.sim_class == 3]
        fps, ok = fp_chunk([hs[k] for k in c3.ik14])
        ans_fp = {m: f for m, f, k in zip(c3.molecule_id, fps, ok) if k}
        excl = pd.read_csv(DATA / 'holdout/candidate_exclude.csv').groupby('molecule_id').ik14.apply(set).to_dict()

    global _POOL
    if a.fp_workers > 1:
        from concurrent.futures import ProcessPoolExecutor
        _POOL = ProcessPoolExecutor(a.fp_workers)
    if a.pubchem:
        if a.pubchem_src == 'full':
            pcf = PubChemFull()
            print(f'pubchem_full: {len(pcf.parts)} parts ({time.time() - t0:.0f}s)', flush=True)
        else:
            pct, pcm = load_pubchem()
            print(f'pubchem loaded: {len(pcm)} rows ({time.time() - t0:.0f}s)', flush=True)

    parts = []
    for n, (mid, g) in enumerate(q.groupby('molecule_id', sort=False)):
        f = F[F.molecule_id == mid].copy()
        f['in_pubchem'] = False
        fp_rows = cfp[f.cand_id.to_numpy()] if len(f) else np.zeros((0, 256), np.uint8)
        smiles = cands.smiles.to_numpy()[f.cand_id.to_numpy()] if len(f) else np.zeros(0, object)
        M = float(np.median(g.M))
        # fingerprint model: mean probability over the molecule's spectra (computed first: also used to pre-filter)
        P = None
        if (g.mz.map(len) >= 3).any():
            P = 0.0
            for (model, ty), w in zip(models, weights):
                if ty == 2:
                    from fp_model2 import predict_spectra
                    items = [(r.mz, r.it, r.M, r.prec, r.adduct, r.mode, r.ce) for r in g.itertuples() if len(r.mz) >= 3]
                    Pk = predict_spectra(model, items)
                else:
                    items = [tokenize(r.mz, r.it, r.M, ion_prec(r.M, r.adduct), r.adduct, r.mode, np.nan)
                             for r in g.itertuples() if len(r.mz) >= 3]
                    Pk = predict_probs(model, items)
                P = P + w * Pk.mean(0)
            P = np.asarray(P).clip(1e-4, 1 - 1e-4)
        if a.pubchem:
            tol = M * a.ppm * 1e-6
            if a.pubchem_src == 'full':
                sl = pcf.window(M - tol, M + tol)
                cap = a.max_window if a.prefilter == 'fp' else a.max_pubchem
                if len(sl) > cap:                 # keep the closest in mass (whole isomer groups share one mass!)
                    sl = sl.iloc[np.argsort(np.abs(sl.mass.to_numpy() - M), kind='stable')[:cap]]
                lo, hi = 0, len(sl)
            else:
                lo, hi = np.searchsorted(pcm, [M - tol, M + tol])
                if hi - lo > a.max_pubchem:           # keep the closest in mass
                    mid_i = np.searchsorted(pcm, M)
                    lo, hi = max(lo, mid_i - a.max_pubchem // 2), min(hi, mid_i + a.max_pubchem // 2)
                sl = pct.slice(lo, hi - lo).to_pandas() if hi > lo else None
            if hi > lo:
                have = set(f.ik14)
                sl = sl[~sl.ik14.isin(have)].drop_duplicates('ik14')
                if mid in excl:
                    sl = sl[~sl.ik14.isin(excl[mid])]
                if len(sl):
                    pfp, ok = fp_parallel(sl.smiles.tolist())
                    sl, pfp = sl[ok], pfp[ok]
                    if mid in ans_fp and len(sl):
                        keep = fe.tanimoto_packed(ans_fp[mid], pfp) < 0.7
                        sl, pfp = sl[keep], pfp[keep]
                    if a.prefilter == 'fp' and P is not None and len(sl) > a.max_pubchem:
                        # keep the max_pubchem PubChem candidates most consistent with the predicted fingerprint
                        llp = fp_loglik(pfp, P)
                        top = np.argsort(-llp, kind='stable')[:a.max_pubchem]
                        sl, pfp = sl.iloc[top], pfp[top]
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
        if P is not None:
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
