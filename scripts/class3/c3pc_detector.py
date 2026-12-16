"""C3PC: does the PubChem-extended Engine-2 list sharpen the class-3 detector? (research/ttt_model_designs.md, C3PC)

python -I scripts/class3/c3pc_detector.py <eval out prefix, e.g. kaggle_pkg/out_casmi26-engine2-eval-ours-pc3-s>
Reads <prefix>*/eval/dump_top25.json (blend / pv / ours + PubChem flag per candidate) and the existing detector table
data/holdout_lenient/gate2/next_mol_p_ext.parquet (variant 'medium'). 5-fold OOF LightGBM (folds = solution_meta.fold),
base features vs base + PC features; AUC class 3 vs class 2 and class 3 vs rest, paired bootstrap of the AUC gain.
Writes data/holdout_lenient/gate2/c3pc_feats.parquet and c3pc_oof.parquet.
"""
import glob
import json
import os
import sys

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

R = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
G = os.path.join(R, 'data', 'holdout_lenient', 'gate2')
dump = {}
for p in sorted(glob.glob(sys.argv[1] + '*/eval/dump_top*.json')):
    dump.update(json.load(open(p)))
sol = pd.read_csv(os.path.join(R, 'data', 'holdout', 'solution_meta.csv')).set_index('molecule_id')


def feats(d):
    b = np.array(d['blend'], float); pv = np.array(d['pv'], float); ou = np.array(d['ours'], float)
    pc = np.array(d['pc'] if d.get('pc') is not None else [False] * len(b), bool)
    n = len(b)
    f = dict(e_b1=b[0] if n else np.nan, e_pv1=pv[0] if n else np.nan, e_ou1=ou[0] if n else np.nan,
             e_gap12=b[0] - b[1] if n > 1 else np.nan, e_top_pc=float(pc[0]) if n else np.nan,
             e_n_pc=float(pc.sum()), e_n=float(n))
    if pc.any():
        j = int(np.argmax(pc)); f.update(e_pc_rank=j + 1.0, e_pc_b=b[j], e_pc_pv=pv[j], e_pc_gap=b[0] - b[j])
    else:
        f.update(e_pc_rank=99.0, e_pc_b=np.nan, e_pc_pv=np.nan, e_pc_gap=np.nan)
    if (~pc).any():
        j = int(np.argmax(~pc)); f.update(e_np_b=b[j], e_np_pv=pv[j], e_pc_minus_np=(f['e_pc_b'] - b[j]) if pc.any() else np.nan)
    else:
        f.update(e_np_b=np.nan, e_np_pv=np.nan, e_pc_minus_np=np.nan)
    return f


E = pd.DataFrame({m: feats(d) for m, d in dump.items()}).T.astype(float)
E.index.name = 'molecule_id'
E.to_parquet(os.path.join(G, 'c3pc_feats.parquet'))
D = pd.read_parquet(os.path.join(G, 'next_mol_p_ext.parquet'))
if isinstance(D.index, pd.MultiIndex):   # class 1/2 rows are variant 'all'; class 3 rows come per variant: use 'medium'
    v = D.index.get_level_values(1)
    D = D[(v == 'all') | (v == 'medium')].droplevel(1)
base_cols = [c for c in D.columns if c != 'p']
X = D[base_cols].join(E, how='inner').join(sol[['sim_class', 'fold']], how='inner')
y = (X.sim_class == 3).astype(int).values
print(f'molecules {len(X)} (dump {len(E)}, detector table {len(D)}); classes {X.sim_class.value_counts().to_dict()}')
w = X.sim_class.map({1: 0.28 / (X.sim_class == 1).mean(), 2: 0.20 / (X.sim_class == 2).mean(),
                     3: 0.52 / (X.sim_class == 3).mean()}).values   # metric-weighted, as in class3_next
P = dict(objective='binary', learning_rate=0.03, num_leaves=15, min_data_in_leaf=20, feature_fraction=0.8,
         bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0, verbose=-1, seed=0)


def oof(cols):
    o = np.zeros(len(X))
    for f in sorted(X.fold.unique()):
        tr = (X.fold != f).values; te = ~tr
        m = lgb.train(P, lgb.Dataset(X.loc[tr, cols], y[tr], weight=w[tr]), num_boost_round=400)
        o[te] = m.predict(X.loc[te, cols])
    return o


ecols = list(E.columns)
res = {'base': oof(base_cols), 'base+pc': oof(base_cols + ecols), 'pc only': oof(ecols)}
c = X.sim_class.values
rng = np.random.default_rng(0)


def auc(o, a, b, idx=None):
    idx = np.arange(len(c)) if idx is None else idx
    s = idx[np.isin(c[idx], [a, b])]
    return roc_auc_score(c[s] == a, o[s])


for k, o in res.items():
    print(f'{k:8s} AUC 3v2 {auc(o, 3, 2):.4f}  3v1 {auc(o, 3, 1):.4f}  3vRest {roc_auc_score(y, o):.4f}')
for col in ecols:   # single-feature direction check (higher = more class 3?)
    if X[col].notna().sum() == 0 or len(set(c)) < 3: continue
    v = X[col].fillna(X[col].min() - 1).values
    print(f'   {col:14s} AUC 3v2 {auc(v, 3, 2):.3f}')
bs = []
for _ in range(2000):
    i = rng.integers(0, len(c), len(c))
    try:
        bs.append(auc(res['base+pc'], 3, 2, i) - auc(res['base'], 3, 2, i))
    except ValueError:
        pass
print(f'AUC 3v2 gain base+pc - base: {auc(res["base+pc"], 3, 2) - auc(res["base"], 3, 2):+.4f} '
      f'[{np.percentile(bs, 2.5):+.4f}, {np.percentile(bs, 97.5):+.4f}]')
pd.DataFrame({k: v for k, v in res.items()}, index=X.index).assign(sim_class=c).to_parquet(os.path.join(G, 'c3pc_oof.parquet'))
