"""class3_next: can a learned ranker order the ~200 generated candidates better than gen_score? (class 3, OOF by `fold`)
Metric: standalone MRR@25 of the generated list for class-3 molecules (answer = exact ik14), per variant, plus recall@1/3/10.
python -I scripts/class3/next_genrank.py"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
import lightgbm as lgb
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, rdMolDescriptors
RDLogger.DisableLog('rdApp.*')
ROOT = Path(__file__).resolve().parents[2]
O = ROOT / 'data/holdout_lenient/gate2'
sol = pd.read_csv(ROOT / 'data/holdout/solution_meta.csv').set_index('molecule_id')
A = pd.read_parquet(O / 'gen_agg.parquet')
A = A[A.variant.isin(['strict', 'medium', 'lenient'])].copy()
A['fold'] = sol.fold.reindex(A.molecule_id).to_numpy()
# candidate descriptors (cheap)
u = A.smiles.drop_duplicates().tolist(); desc = {}
for s in u:
    m = Chem.MolFromSmiles(s)
    desc[s] = (m.GetNumHeavyAtoms(), rdMolDescriptors.CalcNumRings(m), rdMolDescriptors.CalcNumAromaticRings(m), rdMolDescriptors.CalcFractionCSP3(m),
               rdMolDescriptors.CalcNumHBD(m), rdMolDescriptors.CalcNumHBA(m), Descriptors.MolLogP(m), rdMolDescriptors.CalcNumRotatableBonds(m)) if m else (0,) * 8
D = pd.DataFrame([desc[s] for s in A.smiles], columns=['hac', 'rings', 'arom', 'fsp3', 'hbd', 'hba', 'logp', 'rot'], index=A.index)
A = A.join(D)
top_mods = A['mod'].fillna('').value_counts().head(30).index.tolist()
A['modc'] = A['mod'].fillna('').map({m: i for i, m in enumerate(top_mods)}).fillna(-1)
grp = A.groupby(['molecule_id', 'variant'], sort=False)
for c in ['gen_score', 'fp_ll', 'lib_s', 'n_seed']:
    A[c + '_z'] = (A[c] - grp[c].transform('mean')) / (grp[c].transform('std') + 1e-6)
    A[c + '_rk'] = grp[c].rank(ascending=False, method='first')
A['ngen'] = grp.gen_score.transform('size')
BASE = ['lib_s', 'lib1', 'n_lib', 'n_db', 'n_seed', 'db_s', 'steps', 'fp_ll', 'gen_score', 'gen_score_z', 'fp_ll_z', 'lib_s_z', 'n_seed_z', 'gen_score_rk', 'fp_ll_rk', 'lib_s_rk', 'ngen']
EXT = BASE + ['modc', 'hac', 'rings', 'arom', 'fsp3', 'hbd', 'hba', 'logp', 'rot']


def evalv(d, col):
    d = d.sort_values(['molecule_id', col], ascending=[True, False]); d['r'] = d.groupby('molecule_id').cumcount() + 1
    a = d[d.answer == True].drop_duplicates('molecule_id'); n = d.molecule_id.nunique()
    return dict(mrr=((1 / a.r) * (a.r <= 25)).sum() / n, r1=(a.r <= 1).sum() / n, r3=(a.r <= 3).sum() / n, r10=(a.r <= 10).sum() / n, r25=(a.r <= 25).sum() / n)


def oof(feats, seed=0):
    out = pd.Series(0.0, index=A.index)
    for f in range(5):
        tr = A[(A.fold != f) & (A.variant == 'medium')]; te = A.fold == f
        tr = tr.sort_values(['molecule_id'])
        mdl = lgb.LGBMRanker(n_estimators=300, learning_rate=0.04, num_leaves=15, min_child_samples=40, subsample=0.8, subsample_freq=1,
                             colsample_bytree=0.8, reg_lambda=5.0, random_state=seed, verbose=-1)
        mdl.fit(tr[feats], tr.answer.astype(int), group=tr.groupby('molecule_id', sort=False).size().to_numpy())
        out[te] = mdl.predict(A.loc[te, feats])
    return out


A['s_base'] = A.gen_score
A['s_lgb_base'] = oof(BASE)
A['s_lgb_ext'] = oof(EXT)
rows = []
for v in ['strict', 'medium', 'lenient']:
    for nm in ['s_base', 's_lgb_base', 's_lgb_ext']:
        rows.append(dict(variant=v, order=nm, **evalv(A[A.variant == v], nm)))
R = pd.DataFrame(rows).round(4); print(R.to_string())
R.to_csv(O / 'next_genrank.csv', index=False)
# paired bootstrap of MRR difference (ext vs base) on medium
def rr_per_mol(d, col):
    d = d.sort_values(['molecule_id', col], ascending=[True, False]); d['r'] = d.groupby('molecule_id').cumcount() + 1
    a = d[d.answer == True].drop_duplicates('molecule_id').set_index('molecule_id')
    return ((1 / a.r) * (a.r <= 25)).reindex(sorted(d.molecule_id.unique())).fillna(0)
rng = np.random.default_rng(0)
for v in ['strict', 'medium', 'lenient']:
    d = A[A.variant == v]; x = rr_per_mol(d, 's_lgb_ext') - rr_per_mol(d, 's_base')
    bs = [rng.choice(x.to_numpy(), len(x)).mean() for _ in range(2000)]
    print(v, 'MRR diff ext-base %+.4f [%+.4f, %+.4f]' % (x.mean(), *np.percentile(bs, [2.5, 97.5])))
