"""Gated insertion: k = khi if the DB leader is confident (lib_max >= L or model-score margin >= M) else klo; g generated."""
import sys
from pathlib import Path
import numpy as np, pandas as pd, pyarrow.parquet as pq
ROOT = Path(__file__).resolve().parents[2]
sol = pd.read_csv(ROOT / 'data/holdout/solution_meta.csv').set_index('molecule_id')
F = pq.read_table(ROOT / 'data/work/holdout2/feats_holdout_pc_fp_oof.parquet', columns=['molecule_id', 'ik14', 'model_score', 'lib_max']).to_pandas()
F = F.sort_values(['molecule_id', 'model_score'], ascending=[True, False]).drop_duplicates(['molecule_id', 'ik14'])
F['r'] = F.groupby('molecule_id').cumcount() + 1
top = F[F.r == 1].set_index('molecule_id')
z = F.groupby('molecule_id').model_score.apply(lambda x: x.iloc[0] - x.iloc[1] if len(x) > 1 else 9)
F['true'] = F.ik14.values == sol.ik14.reindex(F.molecule_id).values
rdb = F[F.true].set_index('molecule_id').r.reindex(sol.index).fillna(1e6)
P = pd.read_csv(sys.argv[1])
SH = {1: .28, 2: .2, 3: .52}
cls = sol.sim_class
rows = []
for L in [0.6, 0.7, 0.8, 0.9, 9]:
    for M in [0.25, 0.5, 1, 2, 9]:
        conf = (top.lib_max.reindex(sol.index).fillna(0) >= L) | (z.reindex(sol.index).fillna(0) >= M)
        for khi in [2, 3, 5, 25]:
            for klo in [0, 1]:
                for g in [1, 2, 3, 5]:
                    k = np.where(conf, khi, klo)
                    rn = np.where(rdb <= k, rdb, rdb + g)
                    rr = np.where(rn <= 25, 1 / rn, 0); base = np.where(rdb <= 25, 1 / rdb, 0)
                    row = dict(L=L, M=M, khi=khi, klo=klo, g=g, conf_c1=conf[cls == 1].mean(), conf_c3=conf[cls == 3].mean(),
                               d_c1=(rr - base)[cls == 1].mean(), d_c2=(rr - base)[cls == 2].mean())
                    for v, dd in P.groupby('variant'):
                        kk = pd.Series(k, index=sol.index).reindex(dd.molecule_id).values
                        rg = np.where(dd.rr_cv > 0, 1 / dd.rr_cv.clip(lower=1e-9), 1e6)
                        row[f'c3_{v}'] = np.where((rg <= g) & (kk + rg <= 25), 1 / (kk + rg), 0).mean()
                        row[f'gain_{v}'] = SH[1] * row['d_c1'] + SH[2] * row['d_c2'] + SH[3] * row[f'c3_{v}']
                    rows.append(row)
R = pd.DataFrame(rows).sort_values('gain_medium', ascending=False)
pd.set_option('display.width', 250)
print(R.head(12).round(4).to_string(index=False))
print(R[(R.d_c1 > -0.005) & (R.d_c2 > -0.005)].head(5).round(4).to_string(index=False))
R.to_csv(str(sys.argv[1]).replace('_permol.csv', '_gate.csv'), index=False)
