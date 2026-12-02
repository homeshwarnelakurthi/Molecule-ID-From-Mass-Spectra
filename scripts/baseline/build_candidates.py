"""Build the candidate structure pool (train structures + COCONUT + LOTUS), mass-sorted, with Morgan FPs.

Output (data/work/<tag>/):
  cands.parquet   cand_id, ik14, smiles, mass, in_train, in_coconut, in_lotus, struct_id (train lib id or -1)
  cand_fp.npy     uint8 [n, NBITS/8] packed Morgan r=2 fingerprints (row = cand_id)
"""
import argparse
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import DATA, WORK  # noqa: E402

NBITS = 2048


def fp_chunk(smiles):
    from rdkit import Chem, RDLogger
    from rdkit.Chem import rdFingerprintGenerator
    RDLogger.DisableLog('rdApp.*')
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=NBITS)
    out = np.zeros((len(smiles), NBITS // 8), np.uint8)
    ok = np.zeros(len(smiles), bool)
    for i, s in enumerate(smiles):
        m = Chem.MolFromSmiles(s) if isinstance(s, str) else None
        if m is None:
            continue
        out[i] = np.packbits(gen.GetFingerprintAsNumPy(m).astype(np.uint8))
        ok[i] = True
    return out, ok


def morgan_packed(smiles, workers=8, chunk=20000):
    parts = [smiles[i:i + chunk] for i in range(0, len(smiles), chunk)]
    with ProcessPoolExecutor(workers) as ex:
        res = list(ex.map(fp_chunk, parts))
    return np.concatenate([r[0] for r in res]), np.concatenate([r[1] for r in res])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tag', required=True)
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--sources', choices=['legacy', 'rebuilt'], default='legacy',
                    help="'rebuilt' = complete COCONUT/LOTUS from build_candidate_dbs.py (reproducible, keeps train structures)")
    a = ap.parse_args()
    out = WORK / a.tag
    t0 = time.time()
    tr = pd.read_parquet(out / 'structs.parquet')[['ik14', 'smiles', 'M_formula', 'struct_id']]
    tr = tr.rename(columns={'M_formula': 'mass'}).assign(src='train')
    if a.sources == 'rebuilt':
        # complete tables rebuilt by scripts/data/build_candidate_dbs.py from official COCONUT / LOTUS releases
        co = pd.read_parquet(DATA / 'external_rebuilt/coconut/coconut.parquet', columns=['ik14', 'smiles', 'mass'])
        lo = pd.read_parquet(DATA / 'external_rebuilt/lotus/lotus.parquet', columns=['ik14', 'smiles', 'mass'])
        co, lo = co.assign(src='coconut'), lo.assign(src='lotus')
    else:  # 'legacy': third-party Kaggle copies (rishavae 'pure' COCONUT, qwertykeypadapple LOTUS)
        co = pd.read_parquet(DATA / 'external/coconut/coconut_pure_shard_01.parquet')
        co = co.drop(columns=['ik14'], errors='ignore').rename(columns={'inchikey14': 'ik14', 'exact_mass': 'mass'})[['ik14', 'smiles', 'mass']].assign(src='coconut')
        lo = pd.read_parquet(DATA / 'external/lotus/candidates_lotus.parquet')
        lo = lo.rename(columns={'inchikey14': 'ik14', 'monoisotopic_mass': 'mass'})[['ik14', 'smiles', 'mass']].assign(src='lotus')
    allc = pd.concat([tr, co, lo], ignore_index=True)
    allc = allc[allc.ik14.notna() & allc.mass.between(100, 1600)]
    flags = pd.crosstab(allc.ik14, allc.src).clip(upper=1).astype(bool)
    first = allc.drop_duplicates('ik14', keep='first').set_index('ik14')
    c = first[['smiles', 'mass']].join(flags).reset_index()
    for s in ['train', 'coconut', 'lotus']:
        if s not in c:
            c[s] = False
    c = c.rename(columns={'train': 'in_train', 'coconut': 'in_coconut', 'lotus': 'in_lotus'})
    c['struct_id'] = c.ik14.map(dict(zip(tr.ik14, tr.struct_id))).fillna(-1).astype(np.int32)
    c = c.sort_values('mass', kind='stable').reset_index(drop=True)
    print(f'pool {len(c)} structures (train {c.in_train.sum()}, coconut {c.in_coconut.sum()}, lotus {c.in_lotus.sum()}) '
          f'{time.time() - t0:.0f}s', flush=True)
    fp, ok = morgan_packed(c.smiles.tolist(), a.workers)
    c, fp = c[ok].reset_index(drop=True), fp[ok]
    c['cand_id'] = np.arange(len(c), dtype=np.int32)
    c.to_parquet(out / 'cands.parquet', index=False)
    np.save(out / 'cand_fp.npy', fp)
    print(f'done {len(c)} candidates with FPs ({(~ok).sum()} unparseable dropped), {time.time() - t0:.0f}s')


if __name__ == '__main__':
    main()
