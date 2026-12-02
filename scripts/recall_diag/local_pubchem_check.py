"""Light local check: for class-1/2 holdout answers, is the answer in pubchem_full, flagged, and how far from the query M?
Also window sizes at +-5/10/20 ppm (rows after multi/isotopic drop)."""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd, pyarrow as pa, pyarrow.parquet as pq
ROOT = Path(__file__).resolve().parents[2]
root = ROOT / 'data/external_rebuilt/pubchem_full'
idx = json.loads((root / 'index.json').read_text())
print(idx.get('columns'))
parts = [(root / p['file'], float(p['min_mass']), float(p['max_mass'])) for p in idx['parts']]
def window(lo, hi):
    tabs = [pq.read_table(f, columns=['ik14', 'mass', 'multi', 'isotopic', 'charged'], filters=[('mass', '>=', lo), ('mass', '<=', hi)])
            for f, a, b in parts if b >= lo and a <= hi]
    return pa.concat_tables(tabs).to_pandas() if tabs else pd.DataFrame(columns=['ik14', 'mass', 'multi', 'isotopic', 'charged'])
m = pd.read_csv(ROOT / 'scripts/recall_diag/local_diag.csv')
sel = m[(m.sim_class == 2) | ((m.sim_class == 1) & ~m.in_pool)]
if len(sys.argv) > 1 and sys.argv[1] == 'missed':
    sel = sel[~sel.in_pool]
rows = []
for r in sel.itertuples():
    w = window(min(r.M, r.mass) * (1 - 25e-6), max(r.M, r.mass) * (1 + 25e-6))
    clean = w[~w.multi.astype(bool) & ~w.isotopic.astype(bool)]
    hit = w[w.ik14 == r.ik14]
    d = {'molecule_id': r.molecule_id, 'in_pc': len(hit) > 0}
    if len(hit):
        h = hit.iloc[0]
        d.update(pc_mass=h.mass, pc_multi=bool(h.multi), pc_iso=bool(h.isotopic), pc_charged=bool(h.charged),
                 pc_ppm_vs_query=(h.mass - r.M) / r.M * 1e6)
    for p in (5, 10, 20):
        d[f'win{p}'] = int((np.abs(clean.mass - r.M) <= r.M * p * 1e-6).sum())
    rows.append(d)
o = sel.merge(pd.DataFrame(rows), on='molecule_id')
o.to_csv(ROOT / 'scripts/recall_diag/local_pubchem_check.csv', index=False)
pd.set_option('display.width', 250); pd.set_option('display.max_rows', 300)
o['pcabs'] = o.pc_ppm_vs_query.abs()
def cause(r):
    if not r.in_pc: return 'A not in PubChem table (by ik14)'
    if r.pc_multi or r.pc_iso: return 'B in PubChem but flagged multi/isotopic'
    if r.pcabs > 20: return 'C mass error >20 ppm'
    if r.pcabs > 10: return 'C mass error 10-20 ppm'
    if r.pcabs > 5: return 'C mass error 5-10 ppm'
    if r.win5 > 40000: return 'D? window >40k'
    return 'E in window: cut by fp prefilter (to confirm)' if not r.in_pool else 'found'
o['cause'] = o.apply(cause, axis=1)
print(pd.crosstab([o.sim_class, o.source, o.in_pool], o.cause).T.to_string())
print(o.groupby(['sim_class', 'source'])[['win5', 'win10', 'win20']].describe(percentiles=[.5, .9]).round(0).T.to_string())
print('found-in-pool molecules whose answer came from PubChem tier vs not in pc:', o[o.in_pool].groupby('source').in_pc.mean())
