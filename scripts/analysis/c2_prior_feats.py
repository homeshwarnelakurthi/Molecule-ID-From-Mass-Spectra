"""C2P features (research/ttt_model_designs.md, pre-registered 2026-12-07 ~18:00 UTC): structure-only prior features for
every candidate of the Engine-2 top-100 holdout dumps.

Maps each dumped `cand` index to its Engine-2 pool row (pool.parquet of kernel homeshwarrao/casmi26-engine2-pool, index
rebuilt as e2_engine.load_pool with the holdout library exclusion), checks canon_key(pool SMILES) against the dumped keys,
and writes one parquet: mid, pos (list position), ik14, srcmask, np, pcl, chl, npl, hal, sp, cx.

python scripts/analysis/c2_prior_feats.py --pool data/work/e2pool_meta/e2pool/pool.parquet --train data/train.parquet \
    --exclude data/holdout/train_exclude_rows.npy --out data/work/c2p_feats.parquet <dump_top100.json ...>"""
import argparse
import gzip
import json
import math
import os
import pickle
import sys
from multiprocessing import Pool

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

_NPM = None


def _init():
    global _NPM
    from rdkit import RDLogger
    from rdkit.Chem import RDConfig
    RDLogger.DisableLog('rdApp.*')
    with gzip.open(os.path.join(RDConfig.RDContribDir, 'NP_Score', 'publicnp.model.gz'), 'rb') as fh:
        _NPM = pickle.load(fh)


def _npl(m):
    """NP-likeness (Ertl et al. 2008), same computation as RDKit Contrib NP_Score/npscorer.py scoreMol."""
    from rdkit.Chem import rdMolDescriptors
    fp = rdMolDescriptors.GetMorganFingerprint(m, 2).GetNonzeroElements()
    if not fp: return 0.0
    s = sum(_NPM.get(b, 0) for b in fp) / float(m.GetNumAtoms())
    if s > 4: s = 4. + math.log10(s - 4. + 1.)
    elif s < -4: s = -4. - math.log10(-4. - s + 1.)
    return s


def _feat(smi):
    from rdkit import Chem
    from rdkit.Chem import GraphDescriptors
    m = Chem.MolFromSmiles(smi) if isinstance(smi, str) else None
    if m is None: return (np.nan, np.nan, np.nan, np.nan)
    el = {a.GetSymbol() for a in m.GetAtoms()}
    return (_npl(m), float(bool(el & {'F', 'Cl', 'Br', 'I'})), float(bool(el & {'S', 'P'})),
            math.log1p(GraphDescriptors.BertzCT(m)))


def _canon(smi):
    """= e2_engine.canon_key (tautomer-canonical InChIKey first block)."""
    from rdkit import Chem, RDLogger
    from rdkit.Chem.MolStandardize import rdMolStandardize
    RDLogger.DisableLog('rdApp.*')
    g = _canon.__dict__
    if 'te' not in g: g['te'] = rdMolStandardize.TautomerEnumerator()
    try:
        m = Chem.MolFromSmiles(smi)
        return Chem.MolToInchiKey(g['te'].Canonicalize(m))[:14] if m is not None else None
    except Exception:
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pool', required=True); ap.add_argument('--train', required=True)
    ap.add_argument('--exclude', required=True); ap.add_argument('--out', required=True)
    ap.add_argument('--check', type=int, default=3000)
    ap.add_argument('dumps', nargs='+')
    a = ap.parse_args()
    meta = pd.read_parquet(a.pool, columns=['smiles', 'ik14', 'srcmask', 'in_ext'])
    ik = pq.read_table(a.train, columns=['inchikey14']).column(0).to_pandas().values.astype(object)
    ik[np.load(a.exclude).astype(np.int64)] = None
    tk = set(k for k in ik if k is not None)
    idx = np.where(meta.in_ext.values | meta.ik14.isin(tk).values)[0]
    print(f'pool {len(meta):,} rows -> Engine-2 POOL {len(idx):,}', flush=True)
    D = {}
    for p in a.dumps: D.update(json.load(open(p)))
    rows = []
    for mid, m in D.items():
        for pos, (c, k) in enumerate(zip(m['cand'], m['keys'])):
            rows.append((mid, pos, k, int(idx[c])))
    df = pd.DataFrame(rows, columns=['mid', 'pos', 'key', 'prow'])
    print(f'{len(D)} molecules, {len(df):,} candidates, {df.prow.nunique():,} unique pool rows', flush=True)
    rng = np.random.default_rng(0)
    chk = df.iloc[rng.choice(len(df), min(a.check, len(df)), replace=False)]
    with Pool(os.cpu_count()) as P:
        ck = P.map(_canon, meta.smiles.values[chk.prow.values].tolist(), chunksize=50)
    agree = float(np.mean([x == y for x, y in zip(ck, chk.key.values)]))
    print(f'check canon_key(pool SMILES) == dumped key: {agree:.4f} on {len(chk)}', flush=True)
    assert agree >= 0.99, agree
    u = np.unique(df.prow.values)
    with Pool(os.cpu_count(), initializer=_init) as P:
        F = np.array(P.map(_feat, meta.smiles.values[u].tolist(), chunksize=200), float)
    fm = pd.DataFrame(F, index=u, columns=['npl', 'hal', 'sp', 'cx'])
    sm = meta.srcmask.values.astype(np.int64)[df.prow.values]
    df['ik14'] = meta.ik14.values[df.prow.values]
    df['srcmask'] = sm
    df['np'] = (((sm >> 1) & 1) | ((sm >> 2) & 1)).astype(float)
    df['chl'] = (((sm >> 3) & 1) | ((sm >> 4) & 1)).astype(float)
    df['pcl'] = ((sm >> 5) & 1).astype(float)
    df = df.join(fm, on='prow')
    df.to_parquet(a.out, index=False)
    print(f'wrote {a.out}: {len(df):,} rows; nan npl {int(df.npl.isna().sum())}', flush=True)


if __name__ == '__main__':
    main()
