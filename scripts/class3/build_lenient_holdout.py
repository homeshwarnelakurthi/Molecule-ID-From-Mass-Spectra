"""Build data/holdout_lenient/: lenient (answer-only) and medium (Tc>=0.85) class-3 variants of the holdout.

The strict holdout (data/holdout/) removes, for each class-3 answer, every train structure with Morgan-2/2048
Tanimoto >= 0.7 from BOTH the reference library and the candidate pool. Real class-3 (novel, not in PubChem)
molecules usually have close analogs in libraries and databases, so the strict setting understates what analog
methods can do. Here:

  lenient : only the answer (exact ik14, and any candidate whose *metric* ik14 equals it) is removed
  medium  : the answer + every structure with Tc >= 0.85 to it is removed
  strict  : the original data/holdout setting (Tc >= 0.7)

Outputs (data/holdout_lenient/):
  train_exclude_rows_lenient.npy  library rows to drop (class-2/3 answers + class-1 same-family rows; NO neighbours)
  neighbours.csv                  answer_molecule_id, ik14, tanimoto (train-tier neighbours Tc >= 0.7, from strict)
  candidate_exclude_{lenient,medium,strict}.csv   molecule_id, ik14, tanimoto (train tier)
  variants.json                   thresholds for the per-molecule oracle filter on external tiers / library hits
One library is built with the lenient exclusions (data/work/holdout_lenient/); medium/strict are obtained by the
per-molecule oracle filter (drop library structures / candidates with Tc >= thr to that molecule's answer).
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[2]
H = ROOT / 'data/holdout'
OUT = ROOT / 'data/holdout_lenient'
OUT.mkdir(exist_ok=True)

sol = pd.read_csv(H / 'solution_meta.csv')
full = set((H / 'exclude_ik14_full.txt').read_text().split())
answers23 = set(sol.loc[sol.sim_class >= 2, 'ik14'])
neigh_only = full - answers23
print(f'fully excluded structures {len(full)}; class-2/3 answers {len(answers23)}; neighbour-only {len(neigh_only)}')

ex = np.load(H / 'train_exclude_rows.npy')
ik = pq.read_table(ROOT / 'data/train.parquet', columns=['inchikey14']).column(0).to_numpy(zero_copy_only=False)
ik_ex = ik[ex].astype(str)
keep_ex = ~np.isin(ik_ex, list(neigh_only))
ex_len = ex[keep_ex]
np.save(OUT / 'train_exclude_rows_lenient.npy', ex_len)
print(f'strict exclude rows {len(ex)} -> lenient {len(ex_len)} (restored {len(ex) - len(ex_len)} neighbour spectra)')

ce = pd.read_csv(H / 'candidate_exclude.csv')
mol_ans = sol.set_index('molecule_id').ik14
ce['is_answer'] = ce.ik14.values == mol_ans.reindex(ce.molecule_id).values
ce.to_csv(OUT / 'neighbours.csv', index=False)
ce[ce.is_answer][['molecule_id', 'ik14', 'tanimoto']].to_csv(OUT / 'candidate_exclude_lenient.csv', index=False)
ce[ce.is_answer | (ce.tanimoto >= 0.85)][['molecule_id', 'ik14', 'tanimoto']].to_csv(OUT / 'candidate_exclude_medium.csv', index=False)
ce[['molecule_id', 'ik14', 'tanimoto']].to_csv(OUT / 'candidate_exclude_strict.csv', index=False)
c3 = sol[sol.sim_class == 3]
# answer itself is always listed even if not a train structure
for n in ['lenient', 'medium', 'strict']:
    d = pd.read_csv(OUT / f'candidate_exclude_{n}.csv')
    add = c3[~c3.molecule_id.isin(d[d.ik14.values == mol_ans.reindex(d.molecule_id).values].molecule_id)]
    d = pd.concat([d, pd.DataFrame({'molecule_id': add.molecule_id, 'ik14': add.ik14, 'tanimoto': 1.0})])
    d.to_csv(OUT / f'candidate_exclude_{n}.csv', index=False)
    print(n, len(d), 'rows,', d.molecule_id.nunique(), 'molecules')
json.dump({'variants': {'lenient': {'tc_remove': None, 'remove': 'exact ik14 + same metric ik14'},
                        'medium': {'tc_remove': 0.85}, 'strict': {'tc_remove': 0.70}},
           'library_tag': 'holdout_lenient', 'fingerprint': 'Morgan r=2 2048 bits',
           'n_class3': int(len(c3))}, open(OUT / 'variants.json', 'w'), indent=1)
