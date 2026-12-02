"""LightGBM LambdaRank fusion of candidate features.

CV mode (holdout):  python -I scripts/baseline/ranker.py cv --tag holdout --feats feats_holdout_pc_fp.parquet
   -> out-of-fold 'model_score' column written to <feats>_oof.parquet (folds = solution_meta.fold, structure-grouped)
Fit mode:           python -I scripts/baseline/ranker.py fit --tag holdout --feats ... --model-out ranker.txt
"""
import argparse
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import DATA, WORK  # noqa: E402

FEATURES = ['lib_max', 'lib_mean', 'lib_n', 'abs_ppm', 'mass_ppm', 'in_train', 'in_coconut', 'in_lotus', 'in_pubchem',
            'fp_ll', 'fp_ll_z', 'fp_cos', 'fp_rank', 'n_cands', 'n_spec', 'has_pos', 'has_neg',
            'lib_max_rank', 'lib_gap', 'fp_gap', 'mol_lib_best']
PARAMS = dict(objective='lambdarank', metric='map', eval_at=[1, 5, 25], learning_rate=0.05, num_leaves=31,
              min_data_in_leaf=20, feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1, lambdarank_truncation_level=25,
              verbose=-1,
              # explicit seeds = LightGBM's own defaults (identical model to before; pinned so a library default change
              # cannot silently alter the ranker). num_threads/row-vs-col-wise auto choice can still cause tiny diffs.
              bagging_seed=3, feature_fraction_seed=2, data_random_seed=1)


def add_derived(F):
    F = F.copy()
    for c in ['in_pubchem', 'n_spec', 'has_pos', 'has_neg']:
        if c not in F:
            F[c] = np.nan
    F['abs_ppm'] = F.mass_ppm.abs()
    g = F.groupby('molecule_id')
    F['lib_max_rank'] = g.lib_max.rank(ascending=False)
    F['mol_lib_best'] = g.lib_max.transform('max')
    F['lib_gap'] = F.mol_lib_best - F.lib_max
    F['fp_gap'] = g.fp_ll.transform('max') - F.fp_ll
    for c in ['n_spec', 'has_pos', 'has_neg']:
        F[c] = g[c].transform('first')
    for c in FEATURES:
        F[c] = F[c].astype(float)
    return F


def labels(F):
    sol = pd.read_csv(DATA / 'holdout/solution_meta.csv')[['molecule_id', 'ik14', 'fold']]
    key = set(zip(sol.molecule_id, sol.ik14))
    F['y'] = [int((m, k) in key) for m, k in zip(F.molecule_id, F.ik14)]
    return F.merge(sol[['molecule_id', 'fold']], on='molecule_id', how='left')


def fit(F, rounds=400):
    F = F.sort_values('molecule_id', kind='stable')
    # only molecules whose answer is in the pool carry a ranking signal
    ok = F.groupby('molecule_id').y.transform('max') > 0
    T = F[ok]
    ds = lgb.Dataset(T[FEATURES], T.y, group=T.groupby('molecule_id', sort=False).size().to_numpy())
    return lgb.train(PARAMS, ds, num_boost_round=rounds)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['cv', 'fit'])
    ap.add_argument('--tag', required=True)
    ap.add_argument('--feats', required=True)
    ap.add_argument('--rounds', type=int, default=400)
    ap.add_argument('--model-out', default='ranker.txt')
    a = ap.parse_args()
    out = WORK / a.tag
    F = labels(add_derived(pd.read_parquet(out / a.feats)))
    if a.cmd == 'cv':
        F['model_score'] = np.nan
        for k in sorted(F.fold.dropna().unique()):
            m = fit(F[F.fold != k], a.rounds)
            te = F.fold == k
            F.loc[te, 'model_score'] = m.predict(F.loc[te, FEATURES])
            print(f'fold {k} done', flush=True)
        imp = pd.Series(m.feature_importance('gain'), FEATURES).sort_values(ascending=False)
        print('feature gain (last fold):\n', (imp / imp.sum()).round(3).head(15).to_string())
        F.drop(columns=['y']).to_parquet(out / (Path(a.feats).stem + '_oof.parquet'), index=False)
        print('wrote OOF scores')
    else:
        m = fit(F, a.rounds)
        m.save_model(str(out / a.model_out))
        print('saved', out / a.model_out)


def predict(F, model_path):
    """Score an unlabeled feature table (real test) with a saved ranker."""
    F = add_derived(F)
    F['model_score'] = lgb.Booster(model_file=str(model_path)).predict(F[FEATURES])
    return F


if __name__ == '__main__':
    main()
