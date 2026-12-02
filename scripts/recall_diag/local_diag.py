"""Local diagnosis of missed class-1/2 answers in the holdout candidate pool (light pandas only)."""
import sys
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'scripts/baseline'))
import features as fe
fe.HOLDOUT_FIX = True
pd.set_option('display.width', 250); pd.set_option('display.max_columns', 40); pd.set_option('display.max_rows', 200)
t = pd.read_parquet(ROOT / 'data/holdout/test.parquet')
print(t.columns.tolist()); print(t.instrument_type.value_counts())
q = fe.prepare_queries(t)
q = q.merge(t[['spectrum_id', 'instrument_type']], on='spectrum_id')
sol = pd.read_csv(ROOT / 'data/holdout/solution_meta.csv')
F = pd.read_parquet(ROOT / 'kaggle_pkg/out_holdout_eval_pf2/feats_holdout_pc_fp_oof.parquet')
print(F.columns.tolist())
g = q.groupby('molecule_id')
m = pd.DataFrame({'M': g.M.median(), 'Mmin': g.M.min(), 'Mmax': g.M.max(), 'nspec': g.size(),
                  'inst': g.instrument_type.agg(lambda s: '|'.join(sorted(set(map(str, s))))),
                  'adducts': g.adduct.agg(lambda s: '|'.join(sorted(set(s)))),
                  'modes': g['mode'].agg(lambda s: '|'.join(sorted(set(s))))}).reset_index()
m = sol[['molecule_id', 'ik14', 'sim_class', 'source', 'mass']].merge(m, on='molecule_id', how='left')
m['ppm'] = (m.M - m.mass) / m.mass * 1e6           # query error relative to truth
m['spread_ppm'] = (m.Mmax - m.Mmin) / m.mass * 1e6
pool = F.merge(sol[['molecule_id', 'ik14']], on=['molecule_id', 'ik14'])
m['in_pool'] = m.molecule_id.isin(pool.molecule_id)
nc = F.groupby('molecule_id').agg(n_cands=('ik14', 'size'), n_pc=('in_pubchem', 'sum'))
m = m.merge(nc, on='molecule_id', how='left')
m['absppm'] = m.ppm.abs()
m['ppm_bin'] = pd.cut(m.absppm, [0, 2, 5, 10, 20, 1e9], labels=['<2', '2-5', '5-10', '10-20', '>20'], include_lowest=True)
m.to_csv(ROOT / 'scripts/recall_diag/local_diag.csv', index=False)
k = m[m.sim_class < 3]
print('\nppm quantiles by class/source'); print(k.groupby(['sim_class', 'source']).ppm.describe(percentiles=[.05, .5, .95]).round(2))
print('\nrecall by class/source/ppm_bin'); print(k.groupby(['sim_class', 'source', 'ppm_bin'], observed=True).in_pool.agg(['size', 'sum', 'mean']).round(3))
print('\nby instrument (class 2)'); print(k[k.sim_class == 2].groupby(['source', 'inst']).agg(n=('in_pool', 'size'), recall=('in_pool', 'mean'), med_ppm=('ppm', 'median'), p95abs=('absppm', lambda s: s.quantile(.95)), w5=('absppm', lambda s: (s <= 5).mean()), w10=('absppm', lambda s: (s <= 10).mean()), w20=('absppm', lambda s: (s <= 20).mean())).round(3))
miss = k[~k.in_pool]
print('\nmissed:', len(miss)); print(miss.groupby(['sim_class', 'source', 'ppm_bin'], observed=True).size())
print('\nmissed with |ppm|<=5: n_pc at cap?'); x = miss[miss.absppm <= 5]
print(x.assign(at_cap=x.n_pc >= 4000).groupby(['sim_class', 'source', 'at_cap']).size())
print(miss.sort_values(['sim_class', 'source', 'absppm'])[['molecule_id', 'sim_class', 'source', 'mass', 'ppm', 'spread_ppm', 'nspec', 'inst', 'adducts', 'n_cands', 'n_pc']].to_string())
print('\nall by adduct set, class2'); print(k[k.sim_class == 2].groupby('adducts').agg(n=('in_pool', 'size'), recall=('in_pool', 'mean'), medppm=('ppm', 'median'), w5=('absppm', lambda s: (s <= 5).mean())).query('n>=5').round(3))
