"""Local 5-fold stage-2 CV on the honest holdout: frag_analog_fwd baseline vs the same + PubChem popularity features.

Read-only use of stage2.py (nothing shared is modified). Inputs (all local):
  kaggle_pkg/out_holdout_eval_pf2/feats_holdout_pc_fp_oof.parquet   first-stage OOF table
  kaggle_pkg/out_holdout_eval_pf2/stage2_feats_top300.parquet       stage-2 frag / analog cache
  kaggle_pkg/out_fwd_holdout/fwd_holdout_top60.parquet, fwd_gl_holdout_top60.parquet   forward-model features
  kaggle_pkg/out_pop_build/pubchem_pop_keys.parquet                 exact PubChem counts of the top-300 candidates and
                                                                    answers (Kaggle notebook homeshwarrao/casmi26-pubchem-pop,
                                                                    scripts/data/build_pubchem_pop.py)
Metric: reciprocal rank @25 by plain ik14 equality (class 3 answers are never in the candidate list -> 0 for every
variant; compare variants, not levels). Weighted = 0.28 / 0.20 / 0.52 over sim_class 1 / 2 / 3.
Deltas: paired bootstrap over molecules (2000 draws, stratified by class for the weighted score).

  python -I scripts/baseline/pop_cv.py [--seeds 3]
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'scripts/baseline'))
import stage2  # noqa: E402  (read-only import)

stage2.ensure_smiles = lambda T, tag: T          # SMILES are not needed when every raw feature comes from the cache
O = ROOT / 'kaggle_pkg/out_holdout_eval_pf2'
FW = ROOT / 'kaggle_pkg/out_fwd_holdout'
POP = ROOT / 'kaggle_pkg/out_pop_build/pubchem_pop_keys.parquet'
W = {1: .28, 2: .2, 3: .52}
RAW = {'pop_sid': 'n_sid', 'pop_pmid': 'n_pmid', 'pop_pat': 'n_patent', 'pop_cid': 'n_cid'}


def add_pop(T, P, suffix=''):
    """log1p counts, pop = ln(1+sid) + ln(1+pmid), and rank / gap / z of each within the molecule's top-K.
    suffix '' -> SUM over CIDs sharing the ik14; '_max' -> MAX (single best-documented CID)."""
    P = P.set_index('ik14')
    out = {}
    for f, c in RAW.items():
        src = c + suffix if (c + suffix) in P.columns else c
        out[f] = np.log1p(P[src].reindex(T.ik14).fillna(0).to_numpy(float))
    out['pop'] = out['pop_sid'] + out['pop_pmid']
    out['pop3'] = out['pop'] + out['pop_pat']
    D = pd.DataFrame(out, index=T.index)
    g = T.molecule_id
    for f in ['pop', 'pop_sid', 'pop_pmid', 'pop_pat']:
        grp = D[f].groupby(g)
        D[f + '_rk'] = grp.rank(ascending=False, method='average')
        mx = grp.transform('max')
        second = D[f].where(D[f] < mx).groupby(g).transform('max').fillna(mx)   # runner-up level for the leader
        D[f + '_gap'] = np.where(D[f] >= mx, D[f] - second, D[f] - mx)
        D[f + '_z'] = (D[f] - grp.transform('mean')) / (grp.transform('std').fillna(0) + 1e-6)
    return D.add_suffix(suffix) if suffix else D


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seeds', type=int, default=1, help='LightGBM seeds averaged per variant (rank-averaged scores)')
    ap.add_argument('--out', default=str(ROOT / 'kaggle_pkg/out_pop_build/pop_cv_report.txt'))
    a = ap.parse_args()
    lines = []

    def say(*x):
        s = ' '.join(str(v) for v in x)
        print(s, flush=True)
        lines.append(s)

    F = pd.read_parquet(O / 'feats_holdout_pc_fp_oof.parquet')
    T = stage2.build_table(F, None, 300, True, 4, 'holdout', str(O / 'stage2_feats_top300.parquet'),
                           want_frag=True, want_analog=True,
                           fwd=[str(FW / 'fwd_holdout_top60.parquet'), str(FW / 'fwd_gl_holdout_top60.parquet')])
    T = stage2._labels(T)
    P = pd.read_parquet(POP)
    D = pd.concat([add_pop(T, P), add_pop(T, P, '_max')], axis=1)
    T = pd.concat([T, D], axis=1)
    sol = pd.read_csv(ROOT / 'data/holdout/solution_meta.csv').set_index('molecule_id')
    cls, src = sol.sim_class, sol.source

    # ---------------- popularity of answers vs decoys ----------------
    say('== popularity of holdout ANSWERS vs DECOYS (top-300 non-answer candidates) ==')
    A = sol[['ik14', 'sim_class', 'source']].join(P.set_index('ik14'), on='ik14')
    A['pop'] = np.log1p(A.n_sid) + np.log1p(A.n_pmid)
    Td = T[T.y == 0].join(sol[['sim_class', 'source']], on='molecule_id')
    # percentile of the answer's pop among its own molecule's decoys (1 = most popular)
    dec = T[T.y == 0].groupby('molecule_id')['pop']
    pct = pd.Series({m: float((g.to_numpy() < A.at[m, 'pop']).mean() + 0.5 * (g.to_numpy() == A.at[m, 'pop']).mean())
                     for m, g in dec}).reindex(sol.index)
    A['pct_vs_decoys'] = pct
    A['top1_pop'] = pd.Series({m: float(A.at[m, 'pop'] > g.max()) for m, g in dec}).reindex(sol.index)
    rows = []
    for key, idx in [(('all', 'all'), A.index)] + [((c, s), g.index) for (c, s), g in A.groupby(['sim_class', 'source'])] \
            + [((c, 'all'), g.index) for c, g in A.groupby('sim_class')] + [(('all', s), g.index) for s, g in A.groupby('source')]:
        a_, d_ = A.loc[idx], Td[Td.molecule_id.isin(idx)]
        rows.append({'class': key[0], 'source': key[1], 'n': len(a_), 'ans_in_pubchem': round(a_.in_pubchem.mean(), 3),
                     'ans_med_sid': a_.n_sid.median(), 'ans_med_pmid': a_.n_pmid.median(),
                     'ans_med_patent': a_.n_patent.median(), 'ans_pmid>0': round((a_.n_pmid > 0).mean(), 3),
                     'dec_med_sid': np.expm1(d_.pop_sid).median().round(), 'dec_med_pmid': np.expm1(d_.pop_pmid).median().round(),
                     'dec_med_patent': np.expm1(d_.pop_pat).median().round(), 'dec_pmid>0': round((d_.pop_pmid > 0).mean(), 3),
                     'ans_pop_pctile_in_mol': round(a_.pct_vs_decoys.median(), 3),
                     'ans_is_most_popular': round(a_.top1_pop.mean(), 3)})
    say(pd.DataFrame(rows).to_string(index=False))

    # ---------------- CV ----------------
    def rr(Fv):
        d = Fv.sort_values(['molecule_id', 'final_score'], ascending=[True, False]).drop_duplicates(['molecule_id', 'ik14'])
        d['r'] = d.groupby('molecule_id').cumcount() + 1
        h = d[d.ik14.values == sol.ik14.reindex(d.molecule_id).values].groupby('molecule_id').r.min()
        r = h.reindex(sol.index)
        return pd.Series(np.where(r <= 25, 1 / r, 0), index=sol.index)

    base = stage2.VARIANTS['frag_analog_fwd']
    rel = lambda f, s='': [f + x + s for x in ('', '_rk', '_gap', '_z')]   # noqa: E731
    V = {'base': base,
         'pop1': base + ['pop'],
         'pop_core': base + ['pop_sid', 'pop_pmid'] + rel('pop'),
         'pop_core_max': base + ['pop_sid_max', 'pop_pmid_max'] + rel('pop', '_max'),
         'pop_pat': base + ['pop_sid', 'pop_pmid', 'pop_pat'] + rel('pop') + rel('pop_pat'),
         'pop_all': base + ['pop_cid'] + rel('pop') + rel('pop_sid') + rel('pop_pmid') + rel('pop_pat')}
    res, imps = {}, {}
    V = {k: list(dict.fromkeys(c)) for k, c in V.items()}
    for v, cols in V.items():
        t = time.time()
        s2 = np.zeros(len(T))
        imp = pd.Series(0.0, cols)
        for seed in range(a.seeds):
            stage2.PARAMS['seed'] = seed
            for f in sorted(T.fold.dropna().unique()):
                m = stage2.fit_model(T[T.fold != f], cols)
                te = (T.fold == f).to_numpy()
                p = m.predict(T.loc[te, cols])
                s2[te] += pd.Series(p).groupby(T.molecule_id[te].to_numpy()).rank().to_numpy() if a.seeds > 1 else p
                imp += pd.Series(m.feature_importance('gain'), cols)
        stage2.PARAMS['seed'] = 0
        res[v] = rr(stage2.final_order(F, T, s2))
        imps[v] = imp / imp.sum()
        pc = res[v].groupby(cls).mean()
        ps = res[v].groupby(src).mean()
        say(f'{v:13s} weighted {sum(pc[c] * w for c, w in W.items()):.4f}  class {pc.round(4).to_dict()}  '
            f'source {ps.round(4).to_dict()}  top1 {float((res[v] == 1).mean()):.4f}  ({time.time() - t:.0f}s)')

    rng = np.random.default_rng(0)

    def ci(x):
        x = np.asarray(x, float)
        if not len(x):
            return 'n=0'
        b = rng.choice(x, (2000, len(x))).mean(1)
        lo, hi = np.percentile(b, [2.5, 97.5])
        return f'{x.mean():+.4f} [{lo:+.4f},{hi:+.4f}] n={len(x)}'

    say('\n== paired deltas vs base (mean RR@25, 95% bootstrap CI) ==')
    for v in list(V)[1:]:
        d = res[v] - res['base']
        grp = {c: d[cls == c].values for c in W}
        bs = [sum(W[c] * rng.choice(grp[c], len(grp[c])).mean() for c in W) for _ in range(2000)]
        lo, hi = np.percentile(bs, [2.5, 97.5])
        say(f'-- {v}: weighted {sum(W[c] * grp[c].mean() for c in W):+.4f} [{lo:+.4f},{hi:+.4f}]')
        for c in W:
            say(f'   class {c}: {ci(grp[c])}')
        for s in sorted(src.unique()):
            say(f'   source {s}: {ci(d[src == s].values)}')
        for (c, s), g in d.groupby([cls, src]):
            say(f'   class {c} / {s}: {ci(g.values)}')
        nz = d[d != 0]
        say(f'   molecules changed {len(nz)}: improved {int((nz > 0).sum())}, worsened {int((nz < 0).sum())}')
    say('\n== feature importance (gain share, all folds) ==')
    for v in ['pop_core', 'pop_all']:
        i = imps[v].sort_values(ascending=False)
        say(f'-- {v}: popularity features hold {i[[c for c in i.index if c.startswith("pop")]].sum():.3f} of total gain')
        say(i.head(15).round(4).to_string())
        say('   pop features:', i[[c for c in i.index if c.startswith('pop')]].round(4).to_dict())
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text('\n'.join(lines) + '\n')


if __name__ == '__main__':
    main()
