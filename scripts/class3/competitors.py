"""Extra database competitors for class-3 molecules under lenient/medium: structures at the query mass (+-10 ppm) with
Tc(answer) >= 0.70 (absent from the strict feature pool) from the seed pool (train+COCONUT+LOTUS+lenient library)
and the PubChem window. Output: molecule_id, ik14, tc_answer, fp_ll (fpnet_e3).
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from rdkit import Chem

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'scripts/baseline'))
sys.path.insert(0, str(ROOT / 'scripts/class3'))
import features as fe  # noqa: E402
from build_candidates import fp_chunk  # noqa: E402
from fp_features import PubChemFull  # noqa: E402
from fp_model import FPNet  # noqa: E402
from generate import fp_ll, fp_packed, load_pool, predict_P  # noqa: E402
from common import WORK  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--mols', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--max-window', type=int, default=20000)
    a = ap.parse_args()
    torch.set_num_threads(1)
    model = FPNet()
    model.load_state_dict(torch.load(WORK / 'holdout/fpnet_e3.pt', map_location='cpu'))
    model.eval()
    fe.HOLDOUT_FIX = True
    pool, pool_fp = load_pool()
    pm = pool.mass.to_numpy()
    pcf = PubChemFull()
    sol = pd.read_csv(ROOT / 'data/holdout/solution_meta.csv').set_index('molecule_id')
    hs = pd.read_csv(ROOT / 'data/holdout/holdout_structures.csv').set_index('ik14').smiles
    mols = [x.strip() for x in open(a.mols) if x.strip()]
    q = pd.read_parquet(ROOT / 'data/holdout/test.parquet')
    q = fe.prepare_queries(q[q.molecule_id.isin(set(mols))])
    rows = []
    for n, (mid, g) in enumerate(q.groupby('molecule_id', sort=False)):
        M = float(np.median(g.M))
        P = predict_P(g, model)
        if P is None:
            continue
        aik = sol.at[mid, 'ik14']
        afp = fp_packed(Chem.MolFromSmiles(hs[aik]))
        tol = M * 10e-6
        lo, hi = np.searchsorted(pm, [M - tol, M + tol])
        iks, fps = [pool.ik14.to_numpy()[lo:hi]], [np.asarray(pool_fp[lo:hi])]
        w = pcf.window(M - tol, M + tol)
        if len(w) > a.max_window:
            w = w.iloc[np.argsort(np.abs(w.mass.to_numpy() - M))[:a.max_window]]
        if len(w):
            f, ok = fp_chunk(w.smiles.tolist())
            iks.append(w.ik14.to_numpy()[ok]); fps.append(f[ok])
        ik = np.concatenate(iks)
        fp = np.concatenate(fps)
        tc = fe.tanimoto_packed(afp, fp)
        k = (tc >= 0.70) & (ik != aik)
        if k.any():
            d = pd.DataFrame({'molecule_id': mid, 'ik14': ik[k], 'tc_answer': tc[k], 'fp_ll': fp_ll(fp[k], P)})
            rows.append(d.drop_duplicates('ik14'))
        if (n + 1) % 50 == 0:
            print(n + 1, flush=True)
    pd.concat(rows, ignore_index=True).to_parquet(a.out, index=False)
    print('done')


if __name__ == '__main__':
    main()
