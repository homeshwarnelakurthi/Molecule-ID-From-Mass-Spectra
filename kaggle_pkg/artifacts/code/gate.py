"""Class-1 gate: decide per molecule whether the library ordering should override the ranker at the top.

Research and validation: research/class1_gate.md.

Rules (all score-level, so the result is plugged into the usual "sort by score, dedup ik14, top 25"):
  promote(k, tau)  the molecule's library top-k candidates (by rank.score_rule 'lib') whose lib_max >= tau are
                   moved to the top in library order; everything else keeps the ranker (model_score) order.
  blendz(w)        z(model_score) + w * z(lib_max), z within molecule.
  hinge(w, tau)    model_score + w * max(lib_max - tau, 0).

Default = the class-2-safe CV choice, hinge(w=1, tau=0.8). Its effect is tiny (holdout class 1 +0.007, class 2
-0.002); the larger class-1 gains of promote/blendz/learned gates are paid for by class 2 (see the research note).

CLI:
  python -I scripts/baseline/gate.py --feats data/work/<tag>/feats_x.parquet --out sub_gate.csv \
      [--queries data/holdout/test.parquet] [--rule hinge --w 1 --tau 0.8 | --rule promote --k 1 --tau 0.9 | --rule blendz --w 0.1] [--cands data/work/<tag>/cands.parquet]
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from rank import score_rule  # noqa: E402

DEFAULT = dict(rule='hinge', k=1, tau=0.8, w=1.0)   # class-2-safe choice, see research/class1_gate.md
BIG = 1e3
FALLBACK = 'CCO'

GATE_FEATS = ['L1', 'L2', 'gap12', 'n_hits07', 'n_hits09', 'agree', 'log_l1_v2rank', 'v2_margin', 'l1_v2_deficit',
              'n_spec', 'has_pos', 'has_neg', 'log_n_cands', 'log_l1_libn']


def lib_score(F):
    return np.asarray(score_rule(F, 'lib'), float)


def _mol_index(F):
    """Integer molecule codes in order of appearance + counts (F need not be sorted)."""
    codes, uniq = pd.factorize(F.molecule_id, sort=False)
    return codes, len(uniq)


def _rank_within(codes, score):
    """1-based descending rank of each row within its molecule (ties broken by row order)."""
    order = np.lexsort((-score, codes))
    r = np.empty(len(score), np.int64)
    c_sorted = codes[order]
    start = np.r_[0, np.flatnonzero(np.diff(c_sorted)) + 1]
    pos = np.arange(len(order)) - np.repeat(start, np.diff(np.r_[start, len(order)]))
    r[order] = pos + 1
    return r


def gate_score(F, rule=None, k=None, tau=None, w=None, model_col='model_score'):
    """Final per-row score. Higher = earlier in the submission list."""
    if rule is None:
        rule, k, tau, w = DEFAULT['rule'], DEFAULT['k'], DEFAULT['tau'], DEFAULT['w']
    ms = F[model_col].to_numpy(float)
    lm = F.lib_max.to_numpy(float)
    codes, n = _mol_index(F)
    if rule == 'promote':
        ls = lib_score(F)
        lrank = _rank_within(codes, ls)
        promo = (lrank <= k) & (lm >= tau) & (lm > 0)
        # promoted rows keep library order among themselves (k - lrank), all above any ranker score
        return np.where(promo, BIG + (k - lrank), ms)
    if rule in ('blendz', 'hinge'):
        if rule == 'hinge':
            return ms + w * np.maximum(lm - tau, 0.0)
        g = pd.DataFrame({'c': codes, 'm': ms, 'l': lm}).groupby('c')
        mz = (ms - g.m.transform('mean').to_numpy()) / (g.m.transform('std').fillna(0).to_numpy() + 1e-9)
        lz = (lm - g.l.transform('mean').to_numpy()) / (g.l.transform('std').fillna(0).to_numpy() + 1e-9)
        return mz + w * lz
    raise ValueError(rule)


def mol_features(F, model_col='model_score'):
    """Molecule-level, test-time-available gate features (index = molecule_id)."""
    codes, n = _mol_index(F)
    ms = F[model_col].to_numpy(float)
    lm = F.lib_max.to_numpy(float)
    ls = lib_score(F)
    lrank = _rank_within(codes, ls)
    vrank = _rank_within(codes, ms)
    i1 = np.flatnonzero(lrank == 1)
    i2 = np.flatnonzero(lrank == 2)
    v1 = np.flatnonzero(vrank == 1)
    v2 = np.flatnonzero(vrank == 2)
    out = pd.DataFrame(index=pd.Index(pd.unique(F.molecule_id), name='molecule_id'))
    L1 = np.zeros(n); L1[codes[i1]] = lm[i1]
    L2 = np.zeros(n); L2[codes[i2]] = lm[i2]
    top_v = np.full(n, np.nan); top_v[codes[v1]] = ms[v1]
    sec_v = np.full(n, np.nan); sec_v[codes[v2]] = ms[v2]
    out['L1'] = L1
    out['L2'] = L2
    out['gap12'] = L1 - L2
    out['n_hits07'] = np.bincount(codes, weights=lm >= 0.7, minlength=n)
    out['n_hits09'] = np.bincount(codes, weights=lm >= 0.9, minlength=n)
    l1_v = np.zeros(n); l1_v[codes[i1]] = vrank[i1]
    out['agree'] = (l1_v == 1).astype(float)
    out['l1_v2rank'] = l1_v
    out['log_l1_v2rank'] = np.log(l1_v)
    out['v2_margin'] = np.nan_to_num(top_v - sec_v)
    l1_ms = np.zeros(n); l1_ms[codes[i1]] = ms[i1]
    out['l1_v2_deficit'] = top_v - l1_ms
    first_by_code = np.zeros(n, np.int64); first_by_code[codes[i1]] = i1
    for c in ('n_spec', 'has_pos', 'has_neg'):
        v = F[c].to_numpy(float) if c in F else np.zeros(len(F))
        mx = pd.Series(v).groupby(codes).max().reindex(range(n)).fillna(0).to_numpy()
        out[c] = mx
    out['log_n_cands'] = np.log1p(np.bincount(codes, minlength=n))
    libn = F.lib_n.to_numpy(float) if 'lib_n' in F else np.zeros(len(F))
    out['log_l1_libn'] = np.log1p(libn[first_by_code])
    return out


def write_submission(F, score, path, molecule_ids=None, k=25, cands=None):
    F = F.assign(_s=np.asarray(score))
    if 'smiles' not in F:
        if cands is None:
            raise SystemExit('feats has no smiles column; pass --cands')
        c = pd.read_parquet(cands, columns=['cand_id', 'smiles'])
        F['smiles'] = F.cand_id.map(dict(zip(c.cand_id, c.smiles)))
    top = (F.sort_values(['molecule_id', '_s'], ascending=[True, False], kind='stable')
           .drop_duplicates(['molecule_id', 'ik14'])
           .groupby('molecule_id', sort=False).head(k))
    lists = top.groupby('molecule_id').smiles.apply(';'.join).to_dict()
    if molecule_ids is None:
        molecule_ids = list(pd.unique(F.molecule_id))
    sub = pd.DataFrame({'molecule_id': molecule_ids})
    sub['smiles'] = sub.molecule_id.map(lists).fillna(FALLBACK)
    sub.to_csv(path, index=False)
    return sub


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--feats', required=True, help='feature parquet with model_score')
    ap.add_argument('--out', required=True)
    ap.add_argument('--queries', default=None, help='parquet with molecule_id (defines row set/order)')
    ap.add_argument('--cands', default=None, help='cands parquet (only if feats lack smiles)')
    ap.add_argument('--rule', default=DEFAULT['rule'], choices=['promote', 'blendz', 'hinge', 'model'])
    ap.add_argument('--k', type=int, default=DEFAULT['k'])
    ap.add_argument('--tau', type=float, default=DEFAULT['tau'])
    ap.add_argument('--w', type=float, default=DEFAULT['w'])
    ap.add_argument('--model-col', default='model_score')
    a = ap.parse_args()
    import pyarrow.parquet as pq
    have = set(pq.ParquetFile(a.feats).schema_arrow.names)
    need = ['molecule_id', 'ik14', 'cand_id', 'lib_max', 'lib_n', 'mass_ppm', 'in_coconut', 'in_lotus', a.model_col,
            'smiles']
    F = pd.read_parquet(a.feats, columns=[c for c in need if c in have])
    s = F[a.model_col].to_numpy() if a.rule == 'model' else gate_score(F, a.rule, a.k, a.tau, a.w, a.model_col)
    mids = (pd.read_parquet(a.queries, columns=['molecule_id']).molecule_id.drop_duplicates().tolist()
            if a.queries else None)
    sub = write_submission(F, s, a.out, mids, cands=a.cands)
    print(f'wrote {a.out}: {len(sub)} molecules, rule={a.rule} k={a.k} tau={a.tau} w={a.w}')


if __name__ == '__main__':
    main()
