"""Turn a feature table into a submission with a scoring rule, and print holdout diagnostics.

python -I scripts/baseline/rank.py --tag holdout --feats feats_holdout.parquet --rule lib --out sub_v0.csv [--diag]
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import DATA, WORK  # noqa: E402

FALLBACK = 'CCO'


def score_rule(F, rule):
    db = F.in_coconut.astype(float) + F.in_lotus.astype(float)
    mass = -np.abs(F.mass_ppm) / 10.0
    if rule == 'lib':
        return F.lib_max * 10 + 0.1 * db + 0.01 * mass
    if rule == 'lib_fp':
        fp = F.fp_ll_z.fillna(-3)
        has_lib = F.lib_max >= F.lib_gate if 'lib_gate' in F else F.lib_max >= 0.7
        return np.where(F.lib_max >= 0.7, 10 + F.lib_max, 0) + fp + 0.2 * db + 0.05 * mass
    if rule == 'fp':
        return F.fp_ll_z.fillna(-3) + 0.05 * mass
    if rule == 'model':
        return F.model_score
    raise ValueError(rule)


def write_submission(F, score, path, molecule_ids, k=25):
    F = F.assign(_s=np.asarray(score))
    if 'smiles' not in F:
        cands = pd.read_parquet(WORK / ARGS.tag / 'cands.parquet', columns=['cand_id', 'smiles'])
        F['smiles'] = F.cand_id.map(dict(zip(cands.cand_id, cands.smiles)))
    top = (F.sort_values(['molecule_id', '_s'], ascending=[True, False])
           .drop_duplicates(['molecule_id', 'ik14'])
           .groupby('molecule_id', sort=False).head(k))
    lists = top.groupby('molecule_id').smiles.apply(';'.join).to_dict()
    sub = pd.DataFrame({'molecule_id': molecule_ids})
    sub['smiles'] = sub.molecule_id.map(lists).fillna(FALLBACK)
    sub.to_csv(path, index=False)
    return sub


def diagnostics(F, score):
    """Fast ik14-based rank of the answer (shipped ik14; the official score is computed by score.py)."""
    sol = pd.read_csv(DATA / 'holdout/solution_meta.csv')[['molecule_id', 'ik14', 'sim_class', 'source']]
    F = F.assign(_s=np.asarray(score))
    F['rank'] = F.groupby('molecule_id')._s.rank(ascending=False, method='first')
    hit = F.merge(sol, on=['molecule_id', 'ik14'])[['molecule_id', 'rank']]
    d = sol.merge(hit, on='molecule_id', how='left')
    d['in_pool'] = d['rank'].notna()
    d['rr'] = np.where(d['rank'] <= 25, 1 / d['rank'], 0.0)
    d['top1'] = d['rank'] == 1
    t = d.groupby(['sim_class', 'source']).agg(n=('rr', 'size'), in_pool=('in_pool', 'mean'),
                                                  top1=('top1', 'mean'), mrr=('rr', 'mean'))
    print(t.round(3).to_string())
    by_c = d.groupby('sim_class').rr.mean()
    w = np.array([0.28, 0.20, 0.52])
    print('per-class MRR:', by_c.round(4).to_dict(), ' weighted(0.28/0.20/0.52) =', round(float((by_c.values * w).sum()), 4),
          ' unweighted =', round(d.rr.mean(), 4))
    return d


def main():
    global ARGS
    ap = argparse.ArgumentParser()
    ap.add_argument('--tag', required=True)
    ap.add_argument('--feats', required=True)
    ap.add_argument('--rule', default='lib')
    ap.add_argument('--out', default=None)
    ap.add_argument('--queries', default=str(DATA / 'holdout/test.parquet'))
    ap.add_argument('--diag', action='store_true')
    ARGS = a = ap.parse_args()
    F = pd.read_parquet(WORK / a.tag / a.feats)
    s = score_rule(F, a.rule)
    if a.diag:
        diagnostics(F, s)
    if a.out:
        mids = pd.read_parquet(a.queries, columns=['molecule_id']).molecule_id.drop_duplicates().tolist()
        write_submission(F, s, a.out, mids)
        print('wrote', a.out)


if __name__ == '__main__':
    main()
