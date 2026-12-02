"""Local sample evaluation of MetFrag-lite features (scripts/features/frag.py).

  python -I scripts/features/eval_frag.py compute --n2 400 --n1 200 --k 100 --workers 4
  python -I scripts/features/eval_frag.py eval
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
import frag  # noqa: E402

FEATS = ROOT / 'data/work/holdout2/feats_holdout_pc_fp_oof.parquet'
OUT = ROOT / 'data/work/frag'
OUT.mkdir(parents=True, exist_ok=True)
BASE_COLS = ['molecule_id', 'cand_id', 'ik14', 'smiles', 'model_score', 'fp_ll', 'fp_ll_z', 'lib_max', 'in_pubchem',
             'in_coconut', 'in_lotus', 'n_cands', 'mass_ppm']


def topk(F, k):
    F = F.sort_values(['molecule_id', 'model_score'], ascending=[True, False], kind='stable')
    F['orig_rank'] = F.groupby('molecule_id').cumcount() + 1
    return F[F.orig_rank <= k].reset_index(drop=True)


def cmd_compute(a):
    sol = pd.read_csv(ROOT / 'data/holdout/solution_meta.csv')
    rng = np.random.default_rng(0)
    m2 = sol[sol.sim_class == 2].molecule_id.to_numpy()
    m1 = sol[sol.sim_class == 1].molecule_id.to_numpy()
    mols = list(rng.choice(m2, min(a.n2, len(m2)), replace=False)) + list(rng.choice(m1, min(a.n1, len(m1)), replace=False))
    F = pd.read_parquet(FEATS, columns=BASE_COLS, filters=[('molecule_id', 'in', mols)])
    C = topk(F, a.k)
    T = pd.read_parquet(ROOT / 'data/holdout/test.parquet')
    spec = frag.build_spec(T, True, mols)
    print(f'{len(C)} cands, {C.molecule_id.nunique()} mols, {C.smiles.nunique()} unique smiles', flush=True)
    X = frag.compute(C, spec, a.workers)
    pd.concat([C, X], axis=1).to_parquet(OUT / 'sample_feats.parquet', index=False)


def mrr_vec(D, score):
    D = D.assign(_s=score)
    D['_r'] = D.groupby('molecule_id')._s.rank(ascending=False, method='first')
    r = D[D.y == 1].groupby('molecule_id')._r.min()
    rr = (1.0 / r).where(r <= 25, 0.0)
    return rr.reindex(D.molecule_id.unique()).fillna(0.0)


def boot(diff, n=2000, seed=0):
    rng = np.random.default_rng(seed)
    d = diff.to_numpy()
    b = rng.choice(d, (n, len(d))).mean(1)
    return d.mean(), np.percentile(b, 2.5), np.percentile(b, 97.5)


def cmd_eval(a):
    import lightgbm as lgb
    from rdkit import Chem
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula
    if a.src:   # Kaggle output (no smiles / base cols): re-attach from the top-K input and the holdout feats file
        # cand_id is not unique per molecule -> align by position (same stable top-K sort as holdout_top300.parquet)
        K = pd.read_parquet(a.src)
        B = topk(pd.read_parquet(FEATS, columns=BASE_COLS), 300)
        assert len(B) == len(K) and (B.ik14.to_numpy() == K.ik14.to_numpy()).all()
        D = pd.concat([B, K[frag.FEATURE_NAMES]], axis=1)
        D = D[D.orig_rank <= a.k].reset_index(drop=True)
    else:
        D = pd.read_parquet(OUT / 'sample_feats.parquet')
        D = D[D.orig_rank <= a.k].reset_index(drop=True)
    sol = pd.read_csv(ROOT / 'data/holdout/solution_meta.csv')[['molecule_id', 'ik14', 'sim_class', 'fold']]
    D = D.merge(sol.rename(columns={'ik14': 'true_ik'}), on='molecule_id')
    D['y'] = (D.ik14 == D.true_ik).astype(int)
    print(f'{D.molecule_id.nunique()} mols; true in top-K: {D.groupby("molecule_id").y.max().sum()}')

    def formula(s):
        m = Chem.MolFromSmiles(s)
        return CalcMolFormula(m) if m is not None else None
    D['formula'] = [formula(s) for s in D.smiles]
    tf = D[D.y == 1].groupby('molecule_id').formula.first()
    D['same_f'] = D.formula == D.molecule_id.map(tf)

    fr = frag.FEATURE_NAMES
    # ---- per-feature AUC: true vs same-formula decoys, within molecule, averaged
    print('\nwithin-molecule AUC (true vs same-formula decoys in top-K), mean over molecules with true present')
    rows = []
    for c in fr + ['model_score', 'fp_ll', 'lib_max']:
        for cls in (1, 2):
            aucs = []
            for m, g in D[(D.sim_class == cls) & D.same_f].groupby('molecule_id'):
                if g.y.sum() != 1 or len(g) < 2:
                    continue
                t = g.loc[g.y == 1, c].iloc[0]
                d = g.loc[g.y == 0, c].to_numpy()
                if np.isnan(t):
                    continue
                d = d[~np.isnan(d)]
                if len(d) == 0:
                    continue
                aucs.append(((t > d).sum() + 0.5 * (t == d).sum()) / len(d))
            rows.append((c, cls, np.mean(aucs), len(aucs)))
    A = pd.DataFrame(rows, columns=['feature', 'class', 'auc', 'n']).pivot(index='feature', columns='class', values='auc')
    print(A.round(3).to_string())
    A.to_csv(OUT / 'auc.csv')

    # ---- re-ranking with LambdaRank (OOF by fold)
    g = D.groupby('molecule_id')
    D['ms_gap'] = g.model_score.transform('max') - D.model_score
    for c in ['frag_ei', 'frag_ei2', 'frag_score', 'frag_ei_x', 'frag_top10', 'frag_np', 'nl_miss_int', 'nl_match_int']:
        D[c + '_rk'] = g[c].rank(ascending=False, pct=True)
        D[c + '_gap'] = g[c].transform('max') - D[c]
    base = ['model_score', 'ms_gap', 'orig_rank', 'fp_ll', 'fp_ll_z', 'lib_max', 'in_pubchem', 'in_coconut', 'in_lotus',
            'n_cands']
    fx = fr + [c for c in D.columns if (c.endswith('_rk') or c.endswith('_gap')) and c not in base]
    params = dict(objective='lambdarank', metric='map', eval_at=[25], learning_rate=0.03, num_leaves=15,
                  min_data_in_leaf=50, feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1,
                  lambdarank_truncation_level=25, verbose=-1, seed=0, num_threads=4)
    D = D.sort_values(['molecule_id', 'orig_rank'], kind='stable').reset_index(drop=True)

    def oof(cols, rounds=300):
        s = np.full(len(D), np.nan)
        for k in sorted(D.fold.unique()):
            tr = D[(D.fold != k) & (D.groupby('molecule_id').y.transform('max') > 0)]
            ds = lgb.Dataset(tr[cols].astype(float), tr.y, group=tr.groupby('molecule_id', sort=False).size().to_numpy())
            mdl = lgb.train(params, ds, rounds)
            te = (D.fold == k).to_numpy()
            s[te] = mdl.predict(D.loc[te, cols].astype(float))
        return s, mdl

    res = {'orig': mrr_vec(D, -D.orig_rank.to_numpy())}
    s_base, _ = oof(base)
    res['rerank_base'] = mrr_vec(D, s_base)
    s_frag, mdl = oof(base + fx)
    res['rerank_base+frag'] = mrr_vec(D, s_frag)
    s_nl, _ = oof(base + fr)
    res['rerank_base+frag_raw'] = mrr_vec(D, s_nl)
    imp = pd.Series(mdl.feature_importance('gain'), base + fx)
    print('\nfeature gain (last fold):\n', (imp / imp.sum()).sort_values(ascending=False).round(3).head(15).to_string())
    R = pd.DataFrame(res)
    R['cls'] = R.index.map(sol.set_index('molecule_id').sim_class)
    print('\nMRR@25 on sample molecules (all sampled, true outside top-K counts 0)')
    print(R.groupby('cls').mean().round(4).to_string())
    print(R.drop(columns='cls').mean().round(4).to_string())
    print('\npaired diff vs rerank_base (bootstrap 95% CI)')
    for cls in sorted(R.cls.unique()) + ['all']:
        sub = R if cls == 'all' else R[R.cls == cls]
        for c in ['rerank_base+frag', 'rerank_base+frag_raw']:
            m, lo, hi = boot(sub[c] - sub['rerank_base'])
            print(f'  class {cls:>3}  {c:22s} {m:+.4f}  [{lo:+.4f}, {hi:+.4f}]  n={len(sub)}')
        m, lo, hi = boot(sub['rerank_base+frag'] - sub['orig'])
        print(f'  class {cls:>3}  {"frag vs orig":22s} {m:+.4f}  [{lo:+.4f}, {hi:+.4f}]')
    R.to_csv(OUT / 'mrr_sample.csv')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['compute', 'eval'])
    ap.add_argument('--n2', type=int, default=400)
    ap.add_argument('--n1', type=int, default=200)
    ap.add_argument('--k', type=int, default=100)
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--src', default='', help='eval: Kaggle frag output parquet instead of the local sample')
    a = ap.parse_args()
    cmd_compute(a) if a.cmd == 'compute' else cmd_eval(a)
