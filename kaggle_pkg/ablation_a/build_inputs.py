"""Local, light-weight preparation of the ablation-A upload (candidate top-300 with SMILES + fold map).
Run from the project root:  python -I kaggle_pkg/ablation_a/build_inputs.py
Writes kaggle_pkg/ablation_a/upload/{cand_top300.parquet, mol_fold.csv, dataset-metadata.json}
"""
import sys, json
from pathlib import Path
import numpy as np, pandas as pd
import pyarrow.dataset as ds
sys.stdout.reconfigure(encoding='utf8')
ROOT = Path(__file__).resolve().parents[2]
O = ROOT / 'kaggle_pkg/out_holdout_eval_pf2'
UP = ROOT / 'kaggle_pkg/ablation_a/upload'; UP.mkdir(exist_ok=True)
FOLDS = ROOT / 'research/public_nb/dl/folds/spectra_folds.parquet'

# ---- 1. fold of every holdout molecule, from the training-file row of its spectra (query_map.row) ----
sm = pd.read_csv(ROOT / 'data/holdout/solution_meta.csv')
qm = pd.read_parquet(ROOT / 'data/holdout/query_map.parquet')
st = pd.read_parquet(FOLDS).set_index('row')
qm['fold_identity'] = st.fold_identity.reindex(qm.row).values
qm['ik_row'] = st.inchikey14.reindex(qm.row).values
qm['identity_group'] = st.identity_group.reindex(qm.row).values
a = qm.merge(sm[['molecule_id', 'ik14', 'source', 'sim_class']], on='molecule_id')
assert (a.ik_row == a.ik14).all(), 'row->ik14 mismatch'
g = a.groupby('molecule_id').agg(k=('fold_identity', 'nunique'), fold_identity=('fold_identity', 'first'), identity_group=('identity_group', 'first'))
assert (g.k == 1).all()
mf = sm[['molecule_id', 'ik14', 'source', 'sim_class']].merge(g[['fold_identity', 'identity_group']], left_on='molecule_id', right_index=True)
# independent route: stored inchikey14 -> fold
u = st.drop_duplicates('inchikey14').set_index('inchikey14')
assert (mf.ik14.map(u.fold_identity).values == mf.fold_identity.values).all()
mf['fold_identity'] = mf.fold_identity.astype(int)
mf.to_csv(UP / 'mol_fold.csv', index=False)
print(mf.groupby(['source', 'fold_identity']).size().unstack())

# ---- 2. top-300 candidates per molecule with SMILES ----
F = pd.read_parquet(O / 'feats_holdout_pc_fp_oof.parquet', columns=['molecule_id', 'cand_id', 'ik14', 'model_score', 'fp_ll', 'fp_cos', 'fp_ll_z', 'fp_rank', 'in_pubchem', 'in_train', 'mass_ppm'])
F = F.sort_values(['molecule_id', 'model_score'], ascending=[True, False], kind='stable')
F['orig_rank'] = F.groupby('molecule_id').cumcount() + 1
T = F[F.orig_rank <= 300].drop_duplicates(['molecule_id', 'ik14']).reset_index(drop=True)
print('top300 rows', len(T), 'db-tier', (T.cand_id >= 0).sum(), 'pubchem-tier', (T.cand_id < 0).sum())
# NOTE: data/work/holdout/cands.parquet cand_ids do NOT match the cand_ids of the Kaggle-run feature table (SMILES->InChIKey14 mismatch
# for 100% of db-tier rows), so SMILES are resolved by ik14 from the source tables, never via cand_id.
T['smiles'] = None
def fill(tab, name, rows=None):
    rows = np.ones(len(T), bool) if rows is None else rows
    need = set(T.ik14[T.smiles.isna() & rows])
    if not need: return
    t = tab[tab.ik14.isin(need)].drop_duplicates('ik14')
    m = T.smiles.isna() & rows & T.ik14.isin(set(t.ik14))
    T.loc[m, 'smiles'] = T.loc[m, 'ik14'].map(dict(zip(t.ik14, t.smiles)))
    print(f'{name}: resolved {int(m.sum())} rows; still missing {int(T.smiles.isna().sum())}')
import pyarrow.parquet as pq
pcd = ds.dataset(sorted(str(x) for x in (ROOT / 'data/external_rebuilt/pubchem_full').glob('part_*.parquet')), format='parquet')
def pubchem(rows):
    need = list(set(T.ik14[T.smiles.isna() & rows]))
    if not need: return
    cols = ['smiles', 'ik14'] + [x for x in ('multi', 'isotopic') if x in pcd.schema.names]
    t = pcd.to_table(columns=cols, filter=ds.field('ik14').isin(need)).to_pandas()
    for f in ('multi', 'isotopic'):
        if f in t: t = t[~t[f].astype(bool)]
    fill(t, 'pubchem_full', rows)
pc_rows = (T.cand_id < 0).to_numpy(); db_rows = ~pc_rows
pubchem(pc_rows)                                   # PubChem-tier rows: PubChem SMILES (as in the pipeline)
tr = pq.read_table(ROOT / 'data/train.parquet', columns=['inchikey14', 'normalized_smiles']).to_pandas().drop_duplicates('inchikey14')
fill(tr.rename(columns={'inchikey14': 'ik14', 'normalized_smiles': 'smiles'}), 'train.parquet', db_rows)
for nm in ('coconut/coconut', 'lotus/lotus'):
    fill(pd.read_parquet(ROOT / f'data/external_rebuilt/{nm}.parquet', columns=['smiles', 'ik14']), nm, db_rows)
pubchem(np.ones(len(T), bool))                     # anything left
sol = sm.set_index('molecule_id').ik14
T['is_truth'] = T.ik14.values == sol.reindex(T.molecule_id).values
print('truth in top300 (molecules):', T.groupby('molecule_id').is_truth.any().sum())
T = T[T.smiles.notna()].reset_index(drop=True)
T.to_parquet(UP / 'cand_top300.parquet', index=False)
(UP / 'dataset-metadata.json').write_text(json.dumps({
    'title': 'casmi26-ablation-a-input', 'id': 'homeshwarrao/casmi26-ablation-a-input', 'licenses': [{'name': 'other'}],
    'isPrivate': True}, indent=1))
print('wrote', UP)
