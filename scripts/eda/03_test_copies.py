"""Verify the visible test.parquet consists of copies of training spectra and score an exact-lookup submission.

Matching tiers per test spectrum:
  1) exact hash (m/z 4dp + intensity 4dp)
  2) m/z-only hash (3dp)
  3) same precursor (+-0.002) & cosine >= 0.99 (peaks matched within 0.005 Da)
"""
import sys, warnings
import numpy as np, pandas as pd, pyarrow.parquet as pq

sys.stdout.reconfigure(encoding='utf-8')
warnings.filterwarnings('ignore')
ROOT = 'D:/Enveda CASMI 2026'
C = f'{ROOT}/research/eda_cache'
sys.path.insert(0, f'{ROOT}/scripts')
import casmi_metric as cm

tr = pd.read_parquet(f'{C}/spec_feats.parquet', columns=['rid', 'ingest_lib', 'inchikey14', 'precursor_mz', 'adduct', 'h_exact', 'h_mz',
                                                          'n_pk', 'collision_energy_orig', 'instrument_type'])
te = pd.read_parquet(f'{C}/test_feats.parquet')
structs = pd.read_parquet(f'{C}/structs.parquet')
smi = dict(zip(structs.inchikey14, structs.smiles))

ex = te[['spectrum_id', 'molecule_id', 'h_exact']].merge(tr[['rid', 'h_exact', 'ingest_lib', 'inchikey14', 'precursor_mz', 'adduct', 'collision_energy_orig']], on='h_exact')
ex = ex.merge(te[['spectrum_id', 'precursor_mz', 'adduct', 'collision_energy_orig']], on='spectrum_id', suffixes=('', '_te'))
ex = ex[(ex.precursor_mz - ex.precursor_mz_te).abs() < 0.01]
print('test spectra', len(te), 'molecules', te.molecule_id.nunique())
print('tier1 exact-hash matched spectra:', ex.spectrum_id.nunique())
print('libs of exact matches:\n', ex.groupby('ingest_lib').spectrum_id.nunique().to_string())
print('same adduct', (ex.adduct == ex.adduct_te).mean(), 'same CE string', (ex.collision_energy_orig == ex.collision_energy_orig_te).mean())
print('train copies per matched test spectrum:', ex.groupby('spectrum_id').size().describe().to_string())
print('distinct ik14 per matched test spectrum >1:', (ex.groupby('spectrum_id').inchikey14.nunique() > 1).sum())

un = te[~te.spectrum_id.isin(ex.spectrum_id)]
mz = un[['spectrum_id', 'molecule_id', 'h_mz', 'precursor_mz']].merge(tr[['h_mz', 'ingest_lib', 'inchikey14', 'precursor_mz']], on='h_mz', suffixes=('_te', ''))
mz = mz[(mz.precursor_mz - mz.precursor_mz_te).abs() < 0.01]
print('tier2 mz-hash matched among unmatched:', mz.spectrum_id.nunique(), 'of', len(un))

# tier 3: cosine against same-precursor train spectra for the rest
un2 = un[~un.spectrum_id.isin(mz.spectrum_id)]
tier3 = []
if len(un2):
    tet = pd.read_parquet(f'{ROOT}/data/test.parquet').set_index('spectrum_id')
    cand = []
    trs = tr.sort_values('precursor_mz')
    pm = trs.precursor_mz.to_numpy()
    for sid, p in zip(un2.spectrum_id, un2.precursor_mz):
        lo, hi = np.searchsorted(pm, [p - 0.002, p + 0.002])
        c = trs.iloc[lo:hi]
        cand.append(c.assign(spectrum_id=sid))
    cand = pd.concat(cand)
    print('tier3 candidates', len(cand))
    pf = pq.ParquetFile(f'{ROOT}/data/train.parquet')
    rg_off = np.cumsum([0] + [pf.metadata.row_group(i).num_rows for i in range(pf.metadata.num_row_groups)])
    cand['rg'] = np.searchsorted(rg_off, cand.rid, side='right') - 1
    spec = {}
    for g, d in cand.groupby('rg'):
        t = pf.read_row_group(g, columns=['ms2_mzs', 'ms2_normalized_intensities'])
        loc = (d.rid - rg_off[g]).to_numpy()
        sub = t.take(loc).to_pydict()
        for r, a, b in zip(d.rid, sub['ms2_mzs'], sub['ms2_normalized_intensities']):
            spec[r] = (np.array(a), np.array(b))

    def cos(a, b, tol=0.005):
        (ma, ia), (mb, ib) = a, b
        i = j = 0; s = 0.0
        while i < len(ma) and j < len(mb):
            if abs(ma[i] - mb[j]) <= tol:
                s += ia[i] * ib[j]; i += 1; j += 1
            elif ma[i] < mb[j]:
                i += 1
            else:
                j += 1
        return s / (np.linalg.norm(ia) * np.linalg.norm(ib) + 1e-12)

    for sid, d in cand.groupby('spectrum_id'):
        q = (np.array(tet.at[sid, 'ms2_mzs']), np.array(tet.at[sid, 'ms2_normalized_intensities']))
        best = max(((cos(q, spec[r]), r, lib, ik) for r, lib, ik in zip(d.rid, d.ingest_lib, d.inchikey14)), default=None)
        if best:
            tier3.append(dict(spectrum_id=sid, cos=best[0], ingest_lib=best[2], inchikey14=best[3]))
    tier3 = pd.DataFrame(tier3)
    print('tier3 best cosine distribution:\n', tier3.cos.describe().to_string() if len(tier3) else 'none')

# molecule-level consensus
allm = pd.concat([ex[['spectrum_id', 'inchikey14', 'ingest_lib']], mz[['spectrum_id', 'inchikey14', 'ingest_lib']],
                  (tier3[tier3.cos >= 0.99][['spectrum_id', 'inchikey14', 'ingest_lib']] if len(tier3) else None)])
allm = allm.merge(te[['spectrum_id', 'molecule_id']], on='spectrum_id')
print('total matched test spectra', allm.spectrum_id.nunique(), '/', len(te))
votes = allm.drop_duplicates(['spectrum_id', 'inchikey14']).groupby(['molecule_id', 'inchikey14']).size().rename('v').reset_index()
nik = votes.groupby('molecule_id').inchikey14.nunique()
print('molecules with any match', len(nik), '; with a single consensus ik14', (nik == 1).sum())
cons = votes.sort_values('v', ascending=False).drop_duplicates('molecule_id')
spec_per_mol = te.groupby('molecule_id').size()
cons['n_spec'] = cons.molecule_id.map(spec_per_mol)
print('molecules whose consensus covers all spectra:', (cons.v == cons.n_spec).sum())
lib_of_mol = allm.groupby('molecule_id').ingest_lib.agg(lambda s: '|'.join(sorted(set(s))))
print('libs per molecule:\n', lib_of_mol.value_counts().head(10).to_string())

# pseudo-solution = consensus ik14 (visible test has no labels; this is the only available truth)
sol = pd.DataFrame({'molecule_id': cons.molecule_id, 'smiles': cons.inchikey14.map(smi), 'Usage': 'Public'})
ranked = votes.sort_values(['molecule_id', 'v'], ascending=[True, False]).groupby('molecule_id').inchikey14.apply(lambda s: ';'.join(smi[k] for k in list(s)[:25]))
sub = pd.DataFrame({'molecule_id': te.molecule_id.unique()})
sub['smiles'] = sub.molecule_id.map(ranked).fillna('C')
s1 = cm.score(sol, sub[sub.molecule_id.isin(sol.molecule_id)].reset_index(drop=True), 'molecule_id')
print(f'EXACT-LOOKUP MRR@25 vs consensus pseudo-labels: {s1:.4f}')
# lookup restricted to libraries other than enveda-180 (the copy source)
v2 = allm[allm.ingest_lib != 'enveda-180'].drop_duplicates(['spectrum_id', 'inchikey14']).groupby(['molecule_id', 'inchikey14']).size().rename('v').reset_index()
r2 = v2.sort_values(['molecule_id', 'v'], ascending=[True, False]).groupby('molecule_id').inchikey14.apply(lambda s: ';'.join(smi[k] for k in list(s)[:25]))
sub2 = sub[['molecule_id']].copy(); sub2['smiles'] = sub2.molecule_id.map(r2).fillna('C')
s2 = cm.score(sol, sub2[sub2.molecule_id.isin(sol.molecule_id)].reset_index(drop=True), 'molecule_id')
print(f'exact lookup excluding enveda-180 copies: {s2:.4f}')
# how many of the 400 visible-test structures exist in other libraries
o = tr[tr.inchikey14.isin(cons.inchikey14)].groupby('inchikey14').ingest_lib.agg(lambda s: set(s))
print('visible-test structures also present in a non-enveda-180 lib:', sum(len(x - {'enveda-180'}) > 0 for x in o), '/', len(cons))
cons.to_parquet(f'{C}/test_consensus.parquet')
te.groupby('molecule_id').agg(n=('spectrum_id', 'size'), ad=('adduct', lambda s: '|'.join(sorted(set(s)))),
                              ce=('collision_energy_orig', lambda s: '|'.join(sorted(set(s))))).to_parquet(f'{C}/test_mol_groups.parquet')
