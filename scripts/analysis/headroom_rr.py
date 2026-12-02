"""Per-molecule reciprocal ranks for v2 (OOF LambdaRank) and the 'lib' probe on the holdout,
plus per-class MRR on reweighted subsets with bootstrap 95% CIs.
Output: data/work/holdout/rr_v2_lib.parquet and printed tables (copied into research/headroom_and_probes.md)."""
import sys
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'scripts/baseline'))
import rank  # noqa

COLS = ['molecule_id', 'ik14', 'lib_max', 'in_coconut', 'in_lotus', 'mass_ppm', 'model_score']
F = pd.read_parquet(ROOT / 'data/work/holdout/feats_holdout_pc_fp_e3_oof.parquet', columns=COLS)
sol = pd.read_csv(ROOT / 'data/holdout/solution_meta.csv')


def rr_of(score):
    G = F[['molecule_id', 'ik14']].assign(_s=np.asarray(score))
    G['rank'] = G.groupby('molecule_id')._s.rank(ascending=False, method='first')
    hit = G.merge(sol[['molecule_id', 'ik14']], on=['molecule_id', 'ik14'])[['molecule_id', 'rank']]
    d = sol[['molecule_id']].merge(hit, on='molecule_id', how='left')
    return d.set_index('molecule_id')['rank']


r_v2 = rr_of(F.model_score)
r_lib = rr_of(rank.score_rule(F, 'lib'))
D = sol.set_index('molecule_id')[['sim_class', 'source', 'mass', 'Usage', 'split', 'n_spectra']].copy()
D['rank_v2'] = r_v2; D['rank_lib'] = r_lib
for k in ['v2', 'lib']:
    r = D[f'rank_{k}']
    D[f'rr_{k}'] = np.where(r <= 25, 1 / r, 0.0)
    D[f'top1_{k}'] = (r == 1).astype(float)
D['in_pool'] = D.rank_v2.notna()

# query-level attributes
t = pd.read_parquet(ROOT / 'data/holdout/test.parquet', columns=['molecule_id', 'adduct', 'instrument_type'])
D['tims'] = t.groupby('molecule_id').instrument_type.agg(lambda x: (x == 'timsTOF').mean()).reindex(D.index) > 0.5
D['frac_MH'] = t.groupby('molecule_id').adduct.agg(lambda x: (x == '[M+H]+').mean()).reindex(D.index)

# adduct importance weights: target = enveda-np-examples spectrum-level adduct mix
tr = pd.read_parquet(ROOT / 'data/train.parquet', columns=['ingest_lib', 'adduct'],
                     filters=[('ingest_lib', '==', 'enveda-np-examples')])
p_tgt = tr.adduct.value_counts(normalize=True)
p_src = t.adduct.value_counts(normalize=True)
ratio = (p_tgt.reindex(p_src.index).fillna(0) / p_src).clip(upper=5)
print('adduct mix  target(np-ex) vs holdout:\n', pd.DataFrame({'np_ex': p_tgt, 'holdout': p_src, 'ratio': ratio}).round(3).head(10).to_string())
t['w'] = t.adduct.map(ratio).fillna(0)
D['w_add'] = t.groupby('molecule_id').w.mean().reindex(D.index)
# timsTOF-only analogue
tt = t[t.instrument_type == 'timsTOF']
p_src_t = tt.adduct.value_counts(normalize=True)
ratio_t = (p_tgt.reindex(p_src_t.index).fillna(0) / p_src_t).clip(upper=5)
tt = tt.assign(w=tt.adduct.map(ratio_t).fillna(0))
D['w_add_t'] = tt.groupby('molecule_id').w.mean().reindex(D.index).fillna(0)

rng = np.random.default_rng(0)


def wmrr(df, col, wcol=None, B=2000):
    x = df[col].to_numpy(); w = np.ones(len(x)) if wcol is None else df[wcol].to_numpy()
    est = (x * w).sum() / w.sum()
    idx = rng.integers(0, len(x), size=(B, len(x)))
    bs = (x[idx] * w[idx]).sum(1) / w[idx].sum(1)
    return est, np.quantile(bs, .025), np.quantile(bs, .975), len(x)


subsets = {
    'all holdout': (D, None),
    '(a) timsTOF-only': (D[D.tims], None),
    '(b) mass>=157': (D[D.mass >= 157], None),
    '(c) adduct-reweighted (all)': (D, 'w_add'),
    '(d) timsTOF & mass>=157 & adduct-rw': (D[D.tims & (D.mass >= 157)], 'w_add_t'),
    'source=np_ex': (D[D.source == 'np_ex'], None),
}
rows = []
for name, (df, wc) in subsets.items():
    for k in ['v2', 'lib']:
        for c in [1, 2, 3]:
            e, lo, hi, n = wmrr(df[df.sim_class == c], f'rr_{k}', wc)
            rows.append(dict(subset=name, model=k, cls=c, n=n, mrr=e, lo=lo, hi=hi))
R = pd.DataFrame(rows)
R['cell'] = R.apply(lambda r: f"{r.mrr:.3f} [{r.lo:.3f},{r.hi:.3f}] n={r.n}", axis=1)
print(R.pivot_table(index=['subset', 'model'], columns='cls', values='cell', aggfunc='first').to_string())

# extra diagnostics per class: top1, in_pool, rank distribution
for c in [1, 2, 3]:
    d = D[D.sim_class == c]
    print(f'class {c}: n={len(d)} in_pool={d.in_pool.mean():.3f} top1_v2={d.top1_v2.mean():.3f} top1_lib={d.top1_lib.mean():.3f} '
          f'rank<=5 v2={(d.rank_v2<=5).mean():.3f} rank<=25 v2={(d.rank_v2<=25).mean():.3f} '
          f'pool-but->25 v2={((d.rank_v2>25)&d.in_pool).mean():.3f}')
    print('   MRR v2 | in_pool:', round(d[d.in_pool].rr_v2.mean(), 3), ' median rank in pool:', d.rank_v2.median())
# per-molecule SD for LB noise
for k in ['v2', 'lib']:
    print(k, 'per-class SD of RR:', D.groupby('sim_class')[f'rr_{k}'].std().round(3).to_dict(),
          ' frac molecules with differing RR v2 vs lib:', round((D.rr_v2 != D.rr_lib).mean(), 3))
print('SD of (rr_v2 - rr_lib) per class:', (D.rr_v2 - D.rr_lib).groupby(D.sim_class).std().round(3).to_dict())
print('mean of (rr_v2 - rr_lib) per class:', (D.rr_v2 - D.rr_lib).groupby(D.sim_class).mean().round(3).to_dict())
out = ROOT / 'data/work/holdout/rr_v2_lib.parquet'
D.to_parquet(out); R.to_csv(ROOT / 'data/work/holdout/rr_subsets.csv', index=False)
print('wrote', out)
