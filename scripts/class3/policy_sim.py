"""Integration simulation: insert the top-g generated candidates after the DB top-k.
Class 1/2: DB ranks from the OOF v2 ranker (holdout2); an answer below k is pushed down by g.
Class 3: rr = 1/(k + r_gen) if r_gen <= g (r_gen from eval_gen CV ranking), per holdout variant.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[2]
SH = {1: 0.28, 2: 0.20, 3: 0.52}


def main(permol):
    sol = pd.read_csv(ROOT / 'data/holdout/solution_meta.csv').set_index('molecule_id')
    F = pq.read_table(ROOT / 'data/work/holdout2/feats_holdout_pc_fp_oof.parquet',
                      columns=['molecule_id', 'ik14', 'model_score']).to_pandas()
    F = F.sort_values(['molecule_id', 'model_score'], ascending=[True, False]).drop_duplicates(['molecule_id', 'ik14'])
    F['r'] = F.groupby('molecule_id').cumcount() + 1
    F['true'] = F.ik14.values == sol.ik14.reindex(F.molecule_id).values
    r12 = F[F.true].set_index('molecule_id').r
    m12 = sol[sol.sim_class < 3]
    r_db = r12.reindex(m12.index).fillna(10 ** 6).to_numpy()
    cls = m12.sim_class.to_numpy()
    P = pd.read_csv(permol)
    out = []
    base = {c: np.where(r_db[cls == c] <= 25, 1 / r_db[cls == c], 0).mean() for c in [1, 2]}
    for k in [0, 1, 2, 3, 5]:
        for g in [1, 2, 3, 5, 10]:
            rn = np.where(r_db <= k, r_db, r_db + g)
            m = {c: np.where(rn[cls == c] <= 25, 1 / rn[cls == c], 0).mean() for c in [1, 2]}
            row = dict(k=k, g=g, c1=m[1], c2=m[2], d_c1=m[1] - base[1], d_c2=m[2] - base[2])
            for v, d in P.groupby('variant'):
                rg = np.where(d.rr_cv > 0, 1 / d.rr_cv.clip(lower=1e-9), 10 ** 6)
                rr3 = np.where((rg <= g) & (k + rg <= 25), 1 / (k + rg), 0).mean()
                row[f'c3_{v}'] = rr3
                row[f'gain_{v}'] = SH[1] * row['d_c1'] + SH[2] * row['d_c2'] + SH[3] * rr3
            out.append(row)
    R = pd.DataFrame(out)
    pd.set_option('display.width', 250)
    print(f'baseline v2 OOF: class1 {base[1]:.4f} class2 {base[2]:.4f}')
    print(R.round(4).to_string(index=False))
    R.to_csv(permol.replace('_permol.csv', '_policy.csv'), index=False)


if __name__ == '__main__':
    main(sys.argv[1])
