"""class3_next exploration 1: generated-list recall / rank / standalone MRR, and molecule-level class-3 detectability.
python -I scripts/class3/next_explore.py"""
import sys, pickle
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT / 'scripts/class3'))
import gate_sim2 as g
O = ROOT / 'data/holdout_lenient/gate2'
sol, B, A, F, C, pm, H = g.load(O)
A = A.sort_values(['molecule_id', 'variant', 'gen_score'], ascending=[True, True, False])
A['gr'] = A.groupby(['molecule_id', 'variant'], sort=False).cumcount() + 1
cls = sol.sim_class
for v in ['strict', 'medium', 'lenient']:
    d = A[A.variant == v]; n3 = (cls == 3).sum()
    a = d[d.answer == True].drop_duplicates('molecule_id')
    print(f'{v}: class-3 mols {n3}, answer generated for {len(a)} ({len(a)/n3:.3f}); gen-rank<=1/3/10/25/100: ' +
          ' '.join(f'{(a.gr<=k).sum()/n3:.3f}' for k in (1, 3, 10, 25, 100)) + f'  standalone MRR@25 {((1/a.gr)*(a.gr<=25)).sum()/n3:.4f}')
    print('   n gens per mol median', d.groupby('molecule_id').size().median(), ' answer-steps', a.steps.value_counts().to_dict(),
          ' lib_s(ans) median %.2f' % a.lib_s.median())
# class-3 'is class 3' detectability
mf = g.mol_features(F, H, sol)
mf['c3'] = (cls == 3).astype(int)
from sklearn.metrics import roc_auc_score
for c in ['m_libmax', 'm_ncand', 'm_margin', 'm_lead_fp', 'm_hitmax', 'm_nmod']:
    print(c, round(roc_auc_score(mf.c3, mf[c].fillna(0)), 3))
print(mf.groupby(cls)[['m_libmax', 'm_margin', 'm_hitmax']].median())
