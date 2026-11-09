"""Label noise (identical spectra / adduct-precursor consistency) and mass ambiguity."""
import sys, warnings
import numpy as np, pandas as pd

sys.stdout.reconfigure(encoding='utf-8')
warnings.filterwarnings('ignore')
ROOT = 'D:/Enveda CASMI 2026'
C = f'{ROOT}/research/eda_cache'
sys.path.insert(0, f'{ROOT}/scripts/eda'); sys.path.insert(0, f'{ROOT}/scripts')
from chemutil import formula_mass, adduct_mz, parse_adduct, ALT_ADDUCTS
import casmi_metric as cm

cm.install_dependencies()
df = pd.read_parquet(f'{C}/spec_feats.parquet', columns=['rid', 'ingest_lib', 'inchikey14', 'molecular_formula', 'adduct', 'ionization_mode',
                                                          'precursor_mz', 'precursor_error_ppm', 'instrument_type', 'n_pk', 'h_exact', 'h_mz', 'collision_energy_orig'])
structs = pd.read_parquet(f'{C}/structs.parquet')
out = {}

# ---------- adduct / precursor consistency ----------
fm = {f: formula_mass(f) for f in df.molecular_formula.unique()}
df['M'] = df.molecular_formula.map(fm)
am = {}
for a in df.adduct.unique():
    am[a] = parse_adduct(a)
print('unparseable adducts:', [a for a, v in am.items() if v is None][:20])
n_ = df.adduct.map(lambda a: am[a][0] if am[a] else np.nan); d_ = df.adduct.map(lambda a: am[a][1] if am[a] else np.nan)
z_ = df.adduct.map(lambda a: am[a][2] if am[a] else np.nan)
theo = (n_ * df.M + d_ - z_ * 0.00054857990946) / z_.abs()
df['ppm_re'] = (df.precursor_mz - theo) / theo * 1e6
print('recomputed vs given ppm |diff| quantiles:', (df.ppm_re - df.precursor_error_ppm).abs().quantile([.5, .99, .999]).round(3).to_dict())
p = df.precursor_error_ppm.abs()
# ---------- electron-mass offset check ----------
df['dDa'] = df.precursor_mz - theo
ok = df.precursor_error_ppm.abs() < 20
eo = df[ok].groupby(['ingest_lib', 'ionization_mode']).agg(n=('rid', 'size'), dDa_med_mDa=('dDa', lambda s: s.median() * 1e3),
                                                          ppm_med=('ppm_re', 'median'), mz_med=('precursor_mz', 'median'))
# slope test: is the offset constant in Da (electron) or proportional to m/z (calibration)?
def slope(d):
    x = d.precursor_mz.to_numpy(); y = d.dDa.to_numpy() * 1e3
    if len(x) < 50: return pd.Series({'icpt_mDa': np.nan, 'slope_mDa_per_100': np.nan})
    b, a = np.polyfit(x, y, 1)
    # robust: median in mass bins
    return pd.Series({'icpt_mDa': a, 'slope_mDa_per_100': b * 100})
eo = eo.join(df[ok].groupby(['ingest_lib', 'ionization_mode']).apply(slope))
print('precursor - theoretical (|ppm|<20 rows); electron = 0.549 mDa', eo.round(3).to_string())
eo = eo.join(df[ok].groupby(['ingest_lib', 'ionization_mode']).agg(given_ppm_med=('precursor_error_ppm', 'median'),
          given_minus_recomp_ppm=('precursor_error_ppm', lambda s: (s - df.loc[s.index, 'ppm_re']).median())))
print(eo[['given_ppm_med', 'given_minus_recomp_ppm']].round(3).to_string())
eo.to_csv(f'{C}/electron_offset.csv')
ti = df[ok & (df.ionization_mode == 'positive')].groupby('instrument_type').agg(n=('rid', 'size'), dDa_med_mDa=('dDa', lambda s: s.median() * 1e3)).query('n>2000')
print(ti.round(3).to_string())
e18 = df[ok & (df.ingest_lib == 'enveda-180')]
print('enveda-180 dDa median by adduct (mDa):', e18.groupby('adduct').dDa.median().mul(1e3).round(3).to_dict())
mzb = pd.cut(e18.precursor_mz, [0, 200, 300, 400, 500, 700, 2000])
print('enveda-180 positive dDa(mDa)/ppm by m/z bin:', e18[e18.ionization_mode == 'positive'].groupby(mzb).agg(dDa=('dDa', lambda s: s.median() * 1e3), ppm=('ppm_re', 'median')).round(3).to_string())
print('enveda-180 negative dDa(mDa)/ppm by m/z bin:', e18[e18.ionization_mode == 'negative'].groupby(mzb).agg(dDa=('dDa', lambda s: s.median() * 1e3), ppm=('ppm_re', 'median')).round(3).to_string())
npd = df[ok & (df.ingest_lib == 'enveda-np-examples')]
print('np-examples dDa(mDa)/ppm by polarity:', npd.groupby('ionization_mode').agg(dDa=('dDa', lambda s: s.median() * 1e3), ppm=('ppm_re', 'median')).round(3).to_dict())
bins = pd.cut(p, [-1, 5, 10, 20, 50, 500, np.inf], labels=['<=5', '5-10', '10-20', '20-50', '50-500', '>500'])
tab = pd.crosstab(df.ingest_lib, bins, normalize='index').mul(100).round(2)
tab['n'] = df.ingest_lib.value_counts()
print('\n|ppm| bins per lib (% rows)\n', tab.to_string())
tab.to_csv(f'{C}/ppm_bins_by_lib.csv')
# outliers: best alternative adduct
bad = df[p > 20].copy()
alts = []
for pol in ('+', '-'):
    sub = bad[bad.ionization_mode == ('positive' if pol == '+' else 'negative')]
    best = np.full(len(sub), np.inf); besta = np.array([''] * len(sub), dtype=object)
    for a in ALT_ADDUCTS[pol]:
        pp = np.abs((sub.precursor_mz.to_numpy() - adduct_mz(1, a) * 0 - np.array([adduct_mz(m, a) for m in sub.M])) / sub.precursor_mz.to_numpy() * 1e6)
        better = pp < best
        best[better] = pp[better]; besta[better] = a
    alts.append(pd.DataFrame({'rid': sub.rid, 'alt_adduct': besta, 'alt_ppm': best}))
alts = pd.concat(alts)
bad = bad.merge(alts, on='rid', how='left')
bad['explained'] = bad.alt_ppm < 10
print(f'\nrows |ppm|>20: {len(bad)} ({len(bad) / len(df) * 100:.2f}%), explained by another adduct within 10 ppm: {bad.explained.sum()}')
print(bad[bad.explained].groupby(['adduct', 'alt_adduct']).size().sort_values(ascending=False).head(15).to_string())
print('\nby lib: n |ppm|>20 and explained')
print(bad.groupby('ingest_lib').agg(n=('rid', 'size'), explained=('explained', 'sum')).to_string())
bad[['rid', 'ingest_lib', 'inchikey14', 'molecular_formula', 'adduct', 'precursor_mz', 'precursor_error_ppm', 'alt_adduct', 'alt_ppm']].to_parquet(f'{C}/ppm_outliers.parquet')

# ---------- identical spectra with different ik14 ----------
d5 = df[df.n_pk >= 5]
g = d5.groupby('h_exact').agg(n=('rid', 'size'), nik=('inchikey14', 'nunique'), nlib=('ingest_lib', 'nunique'),
                             nform=('molecular_formula', 'nunique'), libs=('ingest_lib', lambda s: '|'.join(sorted(set(s)))))
dup = g[g.n > 1]
print(f'\nexact-duplicate spectrum groups (>=5 peaks): {len(dup)} groups covering {dup.n.sum()} rows; rows that are redundant copies: {(dup.n - 1).sum()}')
conf = dup[dup.nik > 1]
print(f'groups with >1 ik14: {len(conf)} ({conf.n.sum()} rows); of these same formula: {(conf.nform == 1).sum()}; cross-lib: {(conf.nlib > 1).sum()}')
print('top libs in conflicting groups:\n', conf.libs.value_counts().head(10).to_string())
print('duplicate groups by lib combo:\n', dup.libs.value_counts().head(10).to_string())
# tautomer collapse inside conflicting groups
cg = d5[d5.h_exact.isin(conf.index)][['h_exact', 'inchikey14']].drop_duplicates()
smi = dict(zip(structs.inchikey14, structs.smiles))
samp_groups = conf.sample(min(1500, len(conf)), random_state=0).index
cg = cg[cg.h_exact.isin(samp_groups)]
cg['canon'] = cg.inchikey14.map(lambda k: cm.canonicalize_smiles_to_ik14(smi[k]))
col = cg.groupby('h_exact').canon.nunique()
print(f'conflicting groups (sample {len(col)}) that collapse to 1 tautomer-canonical ik14: {(col == 1).mean():.3f}')
out['conf_taut_collapse'] = (col == 1).mean()

# tautomer/stereo collapse of the whole structure set (sample)
ss = structs.sample(6000, random_state=1)
ss['canon'] = [cm.canonicalize_smiles_to_ik14(s) for s in ss.smiles]
print(f'sample 6000 structures: canonical ik14 != stored ik14 in {(ss.canon != ss.inchikey14).mean():.4f} (parse fail {ss.canon.isna().mean():.4f})')
ss['libs1'] = ss.libs.str.split('|').str[0]
print('by first lib:', ss.assign(d=ss.canon != ss.inchikey14).groupby('libs1').d.agg(['mean', 'size']).round(4).to_dict('index'))
cmap = dict(zip(ss.inchikey14, ss.canon))
print('canonical collisions within sample (distinct stored ik14 -> same canonical):', len(ss) - ss.canon.nunique())
npxs = structs[structs.libs.str.contains('enveda-np-examples')]
npc = [cm.canonicalize_smiles_to_ik14(s) for s in npxs.smiles]
print(f'enveda-np-examples: canonical != stored in {(np.array(npc) != npxs.inchikey14.to_numpy()).mean():.4f} of {len(npxs)}')
allc = structs.copy()
# m/z-only duplicates
g2 = d5.groupby('h_mz').agg(n=('rid', 'size'), nik=('inchikey14', 'nunique'))
print(f'm/z-identical groups with >1 ik14: {(g2[g2.n > 1].nik > 1).sum()}')

# ---------- mass ambiguity ----------
structs['M'] = structs.formula.map(formula_mass)
st = structs.dropna(subset=['M']).sort_values('M')
Ms = st.M.to_numpy()
forms = st.groupby('formula').M.first().sort_values()
Mf = forms.to_numpy()
iso = st.groupby('formula').size()
print('\nisomers (ik14) per formula: quantiles', iso.quantile([.5, .75, .9, .99]).to_dict(), 'max', iso.max(), 'formulas', len(iso))
print('fraction of structures whose formula has >1 isomer in train:', (st.formula.map(iso) > 1).mean().round(3))
npx = df[df.ingest_lib == 'enveda-np-examples'].drop_duplicates('inchikey14')[['inchikey14', 'molecular_formula', 'M']]


def window(arr, q, ppm):
    lo = np.searchsorted(arr, q * (1 - ppm * 1e-6)); hi = np.searchsorted(arr, q * (1 + ppm * 1e-6), side='right')
    return hi - lo


res = {}
for ppm in (2, 5, 10):
    res[f'struct_{ppm}ppm'] = window(Ms, npx.M.to_numpy(), ppm)
    res[f'formula_{ppm}ppm'] = window(Mf, npx.M.to_numpy(), ppm)
amb = pd.DataFrame(res, index=npx.inchikey14)
amb['isomers_same_formula'] = npx.molecular_formula.map(iso).fillna(0).to_numpy()
amb['M'] = npx.M.to_numpy()
print('\nNP-examples (250 molecules): train candidates within window (median / q25 / q75 / frac==0)')
print(pd.DataFrame({c: [amb[c].median(), amb[c].quantile(.25), amb[c].quantile(.75), (amb[c] == 0).mean()] for c in amb.columns if c != 'M'},
                   index=['median', 'q25', 'q75', 'frac0']).round(2).to_string())
amb.to_parquet(f'{C}/mass_ambiguity_np.parquet')
# exact (neutral mass) excluding the molecule itself: is the right formula unique within 5 ppm?
others = structs[~structs.libs.eq('enveda-np-examples')]
of = set(others.formula)
print('NP-examples formulas present among other-lib structures:', npx.molecular_formula.isin(of).mean().round(3))
print('NP-examples ik14 present in other libs:', npx.inchikey14.isin(others.inchikey14).mean().round(3))
# typical mass grid
grid = np.array([200, 300, 348, 400, 500, 600, 800, 1000.])
gtab = pd.DataFrame({'M': grid, 'struct_5ppm': [window(Ms, np.array([m]), 5)[0] for m in grid]})
# average density: structures per 10 ppm window around grid point using +-0.5 Da smoothing
gtab['struct_per_10ppm_avg(+-1Da)'] = [((Ms > m - 1) & (Ms < m + 1)).sum() * (m * 20e-6) / 2 for m in grid]
gtab['formula_per_10ppm_avg(+-1Da)'] = [((Mf > m - 1) & (Mf < m + 1)).sum() * (m * 20e-6) / 2 for m in grid]
print(gtab.round(2).to_string())
gtab.to_csv(f'{C}/mass_density_grid.csv', index=False)
iso.to_frame('n').to_parquet(f'{C}/isomers_per_formula.parquet')
