"""Evaluate generated class-3 candidates (generate.py output) on the lenient / medium / strict holdout.

Reports per variant: recall (answer generated), #generated, MRR within the generated list, and MRR when the generated
list competes with the database pool at the query mass ("merged", all on fingerprint log-likelihood + bonus).
DB competitors per variant = feats-file pool (strict) + seed-pool / PubChem-window structures with
Tc(answer) in [thr_variant, 1) at the query mass (they are present in lenient / medium but absent in strict).

python -I scripts/class3/eval_gen.py --gen data/holdout_lenient/gen_c3.parquet
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'scripts/baseline'))
sys.path.insert(0, str(ROOT / 'scripts/class3'))
from analog import nsteps  # noqa: E402

VARIANTS = {'lenient': 1.01, 'medium': 0.85, 'strict': 0.70}


def aggregate(d, w):
    a = (d.assign(lib_s=np.where(d.kind == 'lib', d.seed_score, 0.0),
                  db_s=np.where(d.kind == 'db', d.seed_score, -5.0), steps=d['mod'].map(nsteps))
         .groupby(['molecule_id', 'ik14'])
         .agg(fp_ll=('fp_ll', 'max'), n_seed=('seed', 'nunique'), lib_s=('lib_s', 'max'), db_s=('db_s', 'max'),
              steps=('steps', 'min'), answer=('answer', 'max')).reset_index())
    a['score'] = (a.fp_ll + w[0] * np.log1p(a.n_seed) + w[1] * a.lib_s + w[2] * a.db_s.clip(-5, 5)
                  - w[3] * (a.steps - 1))
    return a


def ranks(a):
    a = a.sort_values(['molecule_id', 'score'], ascending=[True, False])
    a['r'] = a.groupby('molecule_id').cumcount() + 1
    return a


def rr_from(a, mols):
    r = a[a.answer].groupby('molecule_id').r.min().reindex(mols)
    return np.where(r <= 25, 1.0 / r, 0.0)


GRID = [(s, l, d, st) for s in [0, 5, 10, 20] for l in [0, 30, 60, 120] for d in [0, 2, 5] for st in [0, 5, 10, 20]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--gen', required=True)
    ap.add_argument('--comp', default=None, help='optional parquet of extra DB competitors (molecule_id, fp_ll, tc_answer)')
    a = ap.parse_args()
    G = pd.read_parquet(a.gen)
    st = pd.read_csv(a.gen.replace('.parquet', '_stats.csv'))
    mols = st.molecule_id.tolist()
    sol = pd.read_csv(ROOT / 'data/holdout/solution_meta.csv').set_index('molecule_id')
    fold = sol.fold.reindex(mols).to_numpy()
    src = sol.source.reindex(mols).to_numpy()
    # strict DB pool fp_ll from the OOF feature table (same fpnet_e3 model)
    F = pq.read_table(ROOT / 'data/work/holdout2/feats_holdout_pc_fp_oof.parquet',
                      columns=['molecule_id', 'ik14', 'fp_ll'], filters=[('molecule_id', 'in', mols)]).to_pandas()
    comp = pd.read_parquet(a.comp) if a.comp else None
    print(f'{len(mols)} molecules; sec/mol mean {st.sec.mean():.1f} median {st.sec.median():.1f}')
    rows, per_mol = [], []
    for v, thr in VARIANTS.items():
        d = G[G.variant == v]
        n_gen = d.groupby('molecule_id').ik14.nunique().reindex(mols).fillna(0)
        found = d.groupby('molecule_id').answer.max().reindex(mols).fillna(False).astype(bool)
        # choose weights by 5-fold CV over the holdout fold column (maximise within-generated MRR)
        cache = {w: rr_from(ranks(aggregate(d, w)), mols) for w in GRID}
        rr_cv = np.zeros(len(mols))
        picks = []
        for f in range(5):
            tr = fold != f
            best = max(GRID, key=lambda w: cache[w][tr].mean())
            picks.append(best)
            rr_cv[~tr] = cache[best][~tr]
        wall = max(GRID, key=lambda w: cache[w].mean())
        rr_fp = cache[(0, 0, 0, 0)]
        # merged with DB pool: rank of answer among generated + DB competitors on the same score scale
        # fair comparison: everything (generated and DB) on the plain fingerprint log-likelihood
        A = ranks(aggregate(d, (0, 0, 0, 0)))
        ans = A[A.answer].set_index('molecule_id')
        per_mol.append(pd.DataFrame({'molecule_id': mols, 'variant': v, 'rr_cv': rr_cv, 'found': found.to_numpy(),
                                     'n_gen': n_gen.to_numpy()}))
        merged = np.zeros(len(mols))
        for i, m in enumerate(mols):
            if m not in ans.index:
                continue
            s_ans = ans.at[m, 'score'] if np.ndim(ans.at[m, 'score']) == 0 else ans.loc[m, 'score'].max()
            r_gen = ans.at[m, 'r'] if np.ndim(ans.at[m, 'r']) == 0 else ans.loc[m, 'r'].min()
            # DB competitors scored with fp_ll only (+ the same seed bonuses are 0 for them)
            db = F.loc[F.molecule_id == m, 'fp_ll'].to_numpy()
            if comp is not None:
                c = comp[(comp.molecule_id == m) & (comp.tc_answer >= 0.70) & (comp.tc_answer < thr)]
                db = np.concatenate([db, c.fp_ll.to_numpy()])
            r = r_gen + int((db > s_ans).sum())
            merged[i] = 1.0 / r if r <= 25 else 0.0
        rows.append(dict(variant=v, recall=found.mean(), n_gen_median=n_gen.median(), n_gen_mean=n_gen.mean(),
                         mrr_gen_fp=rr_fp.mean(), mrr_gen_cv=rr_cv.mean(), mrr_gen_best=cache[wall].mean(),
                         top1_cv=(rr_cv == 1).mean(), top25_cv=(rr_cv > 0).mean(),
                         mrr_merged_fp=merged.mean(), w_all=str(wall), picks=str(sorted(set(picks)))))
        for s in ['np_ex', 'e180', 'public']:
            k = src == s
            rows[-1][f'recall_{s}'] = found.to_numpy()[k].mean()
            rows[-1][f'mrr_cv_{s}'] = rr_cv[k].mean()
    R = pd.DataFrame(rows)
    pd.set_option('display.width', 250)
    print(R.T.to_string())
    R.to_csv(a.gen.replace('.parquet', '_eval.csv'), index=False)
    pd.concat(per_mol).to_csv(a.gen.replace(".parquet", "_permol.csv"), index=False)


if __name__ == '__main__':
    main()
