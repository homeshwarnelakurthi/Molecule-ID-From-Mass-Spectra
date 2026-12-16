"""M5c: candidate table for the forward-model kernel casmi26-c3-fwd (research/ttt_model_designs.md, M5c).
Rows: every generated (molecule, ik14) of data/holdout_lenient/gate2/c3s_cands.parquet, the DB top-25 rows missing from
the fwd_holdout_150 cache, and a 500-row parity sample of cached DB rows. Output: kaggle_pkg/c3_fwd/data/c3_fwd_cands.parquet
(molecule_id, ik14, smiles, src, model_score) -> private dataset homeshwarrao/casmi26-c3-fwd-cands."""
import json
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[2]
C = pd.read_parquet(ROOT / 'data/holdout_lenient/gate2/c3s_cands.parquet')
E = pd.read_parquet(ROOT / 'kaggle_pkg/out_fwd_holdout_150/fwd_holdout_top150.parquet', columns=['molecule_id', 'ik14'])
G = pd.read_parquet(ROOT / 'kaggle_pkg/out_fwd_holdout_150/fwd_gl_holdout_top150.parquet', columns=['molecule_id', 'ik14'])
cached = set(zip(E.molecule_id, E.ik14)) & set(zip(G.molecule_id, G.ik14))
C['cached'] = [k in cached for k in zip(C.molecule_id, C.ik14)]
gen = C[C.src == 'gen']
dbm = C[(C.src == 'db') & ~C.cached]
par = C[(C.src == 'db') & C.cached].sample(500, random_state=0).assign(src='parity')
T = pd.concat([dbm, par, gen]).drop_duplicates(['molecule_id', 'ik14']).drop(columns='cached').reset_index(drop=True)
T['model_score'] = -np.arange(len(T), dtype=float)        # only orders jobs; fwd_features runs every row (--topk large)
out = Path(__file__).resolve().parent / 'data'
T.to_parquet(out / 'c3_fwd_cands.parquet', index=False)
json.dump({'title': 'casmi26-c3-fwd-cands', 'id': 'homeshwarrao/casmi26-c3-fwd-cands', 'licenses': [{'name': 'other'}]},
          open(out / 'dataset-metadata.json', 'w'))
print(T.src.value_counts().to_dict(), 'molecules', T.molecule_id.nunique(), 'max rows/mol', T.groupby('molecule_id').size().max())
