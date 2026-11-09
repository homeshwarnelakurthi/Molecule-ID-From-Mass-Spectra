"""Per-library tables, domain-shift comparison, NP-example grouping, preprocessing stats, and figures."""
import sys, warnings
import numpy as np, pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

sys.stdout.reconfigure(encoding='utf-8')
warnings.filterwarnings('ignore')
pd.set_option('display.width', 250)
ROOT = 'D:/Enveda CASMI 2026'
C = f'{ROOT}/research/eda_cache'
F = f'{ROOT}/research/figures'
sys.path.insert(0, f'{ROOT}/scripts/eda')
from chemutil import TEST_ADDUCTS

plt.rcParams.update({'figure.dpi': 110, 'savefig.bbox': 'tight', 'font.size': 9})
df = pd.read_parquet(f'{C}/spec_feats.parquet')
te = pd.read_parquet(f'{C}/test_feats.parquet')
te['ingest_lib'] = 'TEST(visible)'
NPX, E180 = 'enveda-np-examples', 'enveda-180'
libs = df.ingest_lib.value_counts().index.tolist()


def md(t, f=None):
    def fv(v):
        if isinstance(v, (float, np.floating)):
            if v != v: return ''
            return f'{v:,.0f}' if abs(v) >= 1000 else f'{v:.3g}' if abs(v) < 1 else f'{v:.2f}'.rstrip('0').rstrip('.')
        return str(v)
    cols = [str(c) for c in t.columns]
    lines = ['| | ' + ' | '.join(cols) + ' |', '|' + '---|' * (len(cols) + 1)]
    for i, r in t.iterrows():
        lines.append(f'| {i} | ' + ' | '.join(fv(v) for v in r.values) + ' |')
    s = chr(10).join(lines)
    print(s); print()
    return s


# ---------------- 1. per-library table ----------------
def lib_stats(d):
    p = d.precursor_error_ppm
    return pd.Series({
        'spectra': len(d), 'structures': d.inchikey14.nunique() if 'inchikey14' in d else np.nan,
        'spec/struct': len(d) / d.inchikey14.nunique() if 'inchikey14' in d else np.nan,
        '%pos': (d.ionization_mode == 'positive').mean() * 100,
        '%test-adducts': d.adduct.isin(TEST_ADDUCTS).mean() * 100,
        '%CE known': (d.n_ce > 0).mean() * 100, 'CE med (eV)': d.ce_mean.median(),
        '%multi-CE': (d.n_ce > 1).mean() * 100,
        'peaks med': d.n_pk.median(), 'peaks q90': d.n_pk.quantile(.9),
        'peaks>=1% med': d['n_ge_0.01'].median(),
        'min int med': d.int_min.median(),
        'mz dp mode': d.mz_dec.mode().iloc[0] if len(d) else np.nan,
        'ppm med': p.median() if p is not None else np.nan,
        'ppm IQR': (p.quantile(.75) - p.quantile(.25)) if p is not None else np.nan,
        '%|ppm|>10': (p.abs() > 10).mean() * 100 if p is not None else np.nan,
        '%BPI known': d.base_peak_intensity.notna().mean() * 100,
        'BPI med': d.base_peak_intensity.median(),
        'prec mz med': d.precursor_mz.median(),
    })


te['precursor_error_ppm'] = np.nan
t1 = pd.concat({l: lib_stats(df[df.ingest_lib == l]) for l in libs} | {'ALL train': lib_stats(df), 'TEST(visible)': lib_stats(te)}, axis=1).T
fmt = {'spectra': 0, 'structures': 0}
print('## per-lib'); T1 = md(t1)
inst = df.groupby('ingest_lib').instrument_type.agg(lambda s: ', '.join(f'{k}:{v * 100:.0f}%' for k, v in s.value_counts(normalize=True, dropna=False).head(3).items()))
print('## instrument'); md(inst.to_frame())
units = pd.crosstab(df.ingest_lib, df.collision_energy_orig_units.fillna('NA'), normalize='index').mul(100).round(1)
print('## CE units'); md(units)

# adduct mix
top_ad = TEST_ADDUCTS + ['[M]+', '[M+2H]2+', '[M-H2O-H]-']
ad = pd.crosstab(df.ingest_lib, df.adduct.where(df.adduct.isin(top_ad), 'other'), normalize='index').mul(100)
ad.loc['TEST(visible)'] = te.adduct.value_counts(normalize=True).mul(100)
ad = ad.fillna(0)[[c for c in top_ad if c in ad.columns] + ['other']]
ad = ad.loc[:, ~ad.columns.duplicated()]
print('## adduct %'); md(ad.round(1))
fig, ax = plt.subplots(figsize=(10, 5))
im = ax.imshow(ad.values, cmap='viridis', aspect='auto', vmax=80)
ax.set_xticks(range(ad.shape[1]), ad.columns, rotation=60, ha='right'); ax.set_yticks(range(ad.shape[0]), ad.index)
for i in range(ad.shape[0]):
    for j in range(ad.shape[1]):
        v = ad.values[i, j]
        if v >= 0.5: ax.text(j, i, f'{v:.0f}', ha='center', va='center', color='w' if v < 50 else 'k', fontsize=7)
plt.colorbar(im, label='% of spectra'); ax.set_title('Adduct mix per library (%)')
plt.savefig(f'{F}/adduct_mix_by_lib.png'); plt.close()

# counts figure
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
c = df.groupby('ingest_lib').agg(spec=('rid', 'size'), st=('inchikey14', 'nunique')).loc[libs]
ax[0].barh(c.index, c.spec); ax[0].set_xscale('log'); ax[0].set_title('spectra per library (log)')
ax[1].barh(c.index, c.st, color='C1'); ax[1].set_xscale('log'); ax[1].set_title('unique ik14 per library (log)')
for a in ax: a.invert_yaxis()
plt.savefig(f'{F}/lib_counts.png'); plt.close()

# CE distribution
fig, axs = plt.subplots(3, 4, figsize=(14, 8), sharex=True); axs = axs.ravel()
for a, l in zip(axs, libs + ['TEST(visible)']):
    d = te if l == 'TEST(visible)' else df[df.ingest_lib == l]
    x = d.ce_mean.dropna()
    a.hist(x.clip(0, 120), bins=60, color='C0')
    a.set_title(f'{l}\nCE known {len(x) / len(d) * 100:.0f}%, multi {((d.n_ce > 1).mean() * 100):.0f}%', fontsize=8)
axs[-1].set_xlabel('mean CE (eV, clipped 120)')
plt.tight_layout(); plt.savefig(f'{F}/ce_by_lib.png'); plt.close()
print('## CE string top values for NPX / E180 / test')
for l, d in [(NPX, df[df.ingest_lib == NPX]), (E180, df[df.ingest_lib == E180]), ('test', te)]:
    print(l, d.collision_energy_orig.value_counts(normalize=True).head(8).round(3).to_dict())

# peaks
fig, ax = plt.subplots(figsize=(11, 4.5))
data = [df.loc[df.ingest_lib == l, 'n_pk'].clip(1, 5000) for l in libs] + [te.n_pk]
ax.boxplot(data, showfliers=False); ax.set_yscale('log'); ax.set_xticks(range(1, len(libs) + 2), libs + ['TEST'], rotation=40, ha='right')
ax.set_ylabel('peaks per spectrum'); ax.set_title('Peak counts per spectrum (raw)')
plt.savefig(f'{F}/peaks_by_lib.png'); plt.close()

# noise floor: peak-level intensity histograms
h = np.load(f'{C}/peak_int_hist.npz')
bins = h['bins']; ctr = (bins[:-1] + bins[1:]) / 2
fig, ax = plt.subplots(figsize=(9, 5))
for k in h.files:
    if k == 'bins': continue
    v = h[k] / h[k].sum()
    ax.plot(ctr, v, label=k, lw=2.5 if k in (NPX, 'TEST(visible)', E180) else 1)
ax.set_xlabel('log10 normalized intensity (peak level)'); ax.set_ylabel('fraction of peaks'); ax.legend(fontsize=7)
ax.set_title('Peak intensity distribution per library (noise floor)')
plt.savefig(f'{F}/peak_intensity_hist.png'); plt.close()
fl = {}
for k in h.files:
    if k == 'bins': continue
    v = h[k]; cs = np.cumsum(v) / v.sum()
    fl[k] = {'%peaks<1e-3': cs[np.searchsorted(bins, -3) - 1] * 100, '%peaks<1e-2': cs[np.searchsorted(bins, -2) - 1] * 100,
             'p01 log10I': ctr[np.searchsorted(cs, 0.01)], 'p50 log10I': ctr[np.searchsorted(cs, 0.5)]}
print('## peak-intensity floor'); md(pd.DataFrame(fl).T.round(2))

# ppm per lib
fig, ax = plt.subplots(figsize=(11, 4.5))
data = [df.loc[df.ingest_lib == l, 'precursor_error_ppm'].dropna().clip(-20, 20) for l in libs]
ax.violinplot(data, showmedians=True); ax.set_xticks(range(1, len(libs) + 1), libs, rotation=40, ha='right')
ax.axhline(0, color='k', lw=.5); ax.set_ylabel('precursor error ppm (clipped +-20)'); ax.set_title('Precursor m/z error vs formula+adduct')
plt.savefig(f'{F}/ppm_by_lib.png'); plt.close()

# ---------------- 2. domain comparison ----------------
grp = np.where(df.ingest_lib == NPX, NPX, np.where(df.ingest_lib == E180, E180, 'other libs'))
df['grp'] = grp
allg = pd.concat([df[['grp', 'precursor_mz', 'n_pk', 'n_ge_0.01', 'ce_mean', 'n_ce', 'adduct', 'precursor_error_ppm', 'mz_dec', 'int_min',
                      'top10_share', 'top20_share', 'int_iso', 'int_sum', 'prec_int', 'int_above_prec_noniso', 'mz_max']],
                  te.assign(grp='TEST(visible)')[['grp', 'precursor_mz', 'n_pk', 'n_ge_0.01', 'ce_mean', 'n_ce', 'adduct', 'precursor_error_ppm',
                                                  'mz_dec', 'int_min', 'top10_share', 'top20_share', 'int_iso', 'int_sum', 'prec_int',
                                                  'int_above_prec_noniso', 'mz_max']]])
allg['iso_share'] = allg.int_iso / allg.int_sum
allg['prec_share'] = allg.prec_int / allg.int_sum
allg['abovep_share'] = allg.int_above_prec_noniso / allg.int_sum
cmp = allg.groupby('grp').agg(n=('n_pk', 'size'), prec_mz_med=('precursor_mz', 'median'), prec_mz_q10=('precursor_mz', lambda s: s.quantile(.1)),
                              prec_mz_q90=('precursor_mz', lambda s: s.quantile(.9)), peaks_med=('n_pk', 'median'),
                              peaks_ge1pct=('n_ge_0.01', 'median'), ce_med=('ce_mean', 'median'), multiCE=('n_ce', lambda s: (s > 1).mean()),
                              ppm_med=('precursor_error_ppm', 'median'), ppm_iqr=('precursor_error_ppm', lambda s: s.quantile(.75) - s.quantile(.25)),
                              top10=('top10_share', 'median'), iso_share=('iso_share', 'median'), prec_share=('prec_share', 'median'),
                              pct_with_prec_peak=('prec_share', lambda s: (s > 0).mean()), abovep_share=('abovep_share', 'mean'),
                              pct_test_adducts=('adduct', lambda s: s.isin(TEST_ADDUCTS).mean()))
print('## domain comparison'); md(cmp.round(3))
fig, axs = plt.subplots(1, 3, figsize=(14, 4))
for g, d in allg.groupby('grp'):
    axs[0].hist(d.precursor_mz.clip(0, 1500), bins=75, density=True, histtype='step', lw=1.5, label=g)
    axs[1].hist(np.log10(d.n_pk.clip(1)), bins=60, density=True, histtype='step', lw=1.5, label=g)
    axs[2].hist(d.precursor_error_ppm.dropna().clip(-10, 10), bins=80, density=True, histtype='step', lw=1.5, label=g)
axs[0].set_xlabel('precursor m/z'); axs[1].set_xlabel('log10 peaks'); axs[2].set_xlabel('precursor ppm error'); axs[0].legend(fontsize=7)
plt.tight_layout(); plt.savefig(f'{F}/domain_spectra.png'); plt.close()

# chemistry
cd = pd.read_parquet(f'{C}/chem_desc.parquet')
cd['grp2'] = np.where(cd.group == NPX, NPX, np.where(cd.group == E180, E180, 'other libs'))
chem = cd.groupby('grp2').agg(n=('mw', 'size'), mw_med=('mw', 'median'), np_score_med=('np_score', 'median'), np_gt0=('np_score', lambda s: (s > 0).mean()),
                              rings=('rings', 'median'), arom=('arom_rings', 'median'), fsp3=('fsp3', 'median'), stereo=('n_stereo', 'median'),
                              O_C=('O_C', 'median'), N_C=('N_C', 'median'), hasN=('nN', lambda s: (s > 0).mean()), hasS=('nS', lambda s: (s > 0).mean()),
                              hasHal=('nHal', lambda s: (s > 0).mean()), hasP=('nP', lambda s: (s > 0).mean()), CHO_only=('nN', 'size'))
cho = cd.assign(cho=(cd.nN + cd.nS + cd.nP + cd.nHal + cd.other_el) == 0).groupby('grp2').cho.mean()
chem['CHO_only'] = cho
print('## chemistry by group'); md(chem.round(3))
chem_lib = cd.groupby('group').agg(n=('mw', 'size'), mw=('mw', 'median'), np_score=('np_score', 'median'), np_gt0=('np_score', lambda s: (s > 0).mean()),
                                   fsp3=('fsp3', 'median'), stereo=('n_stereo', 'median'), hasHal=('nHal', lambda s: (s > 0).mean()))
print('## chemistry by lib (sample)'); md(chem_lib.round(3))
fig, axs = plt.subplots(2, 3, figsize=(14, 7))
for (col, lim), a in zip([('np_score', (-4, 4)), ('mw', (100, 1200)), ('fsp3', (0, 1)), ('n_stereo', (0, 15)), ('O_C', (0, 1.2)), ('arom_rings', (0, 7))], axs.ravel()):
    for g, d in cd.groupby('grp2'):
        a.hist(d[col].clip(*lim), bins=40 if col not in ('n_stereo', 'arom_rings') else np.arange(lim[0], lim[1] + 2) - .5,
               density=True, histtype='step', lw=1.8, label=g)
    a.set_title(col)
axs[0, 0].legend(fontsize=7); plt.tight_layout(); plt.savefig(f'{F}/domain_chemistry.png'); plt.close()

# PCA on Morgan FP
from sklearn.decomposition import PCA
fp = np.unpackbits(np.load(f'{C}/chem_fp.npy'), axis=1)[:, :2048].astype(np.float32)
pca = PCA(2, random_state=0).fit(fp)
xy = pca.transform(fp)
fig, ax = plt.subplots(figsize=(7, 6))
order = ['other libs', E180, NPX]
for g, col, s in zip(order, ['lightgray', 'C0', 'C3'], [3, 3, 14]):
    m = cd.grp2.to_numpy() == g
    ax.scatter(xy[m, 0], xy[m, 1], s=s, c=col, alpha=.5 if g != NPX else .9, label=f'{g} (n={m.sum()})')
ax.legend(); ax.set_title(f'Morgan r2 FP PCA (var expl {pca.explained_variance_ratio_.sum() * 100:.1f}%)')
plt.savefig(f'{F}/chem_pca.png'); plt.close()
# nearest-neighbour Tanimoto from each NP example to e180 / other-lib sample (excluding identical ik14)
fpb = fp.astype(bool)
npm = (cd.grp2 == NPX).to_numpy()


def nn_tani(qm, rm):
    Q = fp[qm]; R = fp[rm]
    inter = Q @ R.T
    un = Q.sum(1)[:, None] + R.sum(1)[None, :] - inter
    t = inter / np.maximum(un, 1)
    same = cd.inchikey14.to_numpy()[qm][:, None] == cd.inchikey14.to_numpy()[rm][None, :]
    t[same] = 0
    return t.max(1)


nn = {'NPX->e180 sample': nn_tani(npm, (cd.grp2 == E180).to_numpy()), 'NPX->other sample': nn_tani(npm, (cd.grp2 == 'other libs').to_numpy()),
      'e180->other sample (500)': nn_tani(np.isin(np.arange(len(cd)), np.nonzero((cd.grp2 == E180).to_numpy())[0][:500]), (cd.grp2 == 'other libs').to_numpy())}
print('## NN Tanimoto (sampled refs, 3000/lib)'); md(pd.DataFrame({k: pd.Series(v).describe() for k, v in nn.items()}).T.round(3))

# ---------------- 4. NP examples grouping ----------------
d = df[df.ingest_lib == NPX]
gm = d.groupby('inchikey14').agg(n=('rid', 'size'), n_ad=('adduct', 'nunique'), n_ce=('collision_energy_orig', 'nunique'),
                                 ad=('adduct', lambda s: '|'.join(sorted(set(s)))), pol=('ionization_mode', lambda s: '|'.join(sorted(set(s)))))
print('## NP examples: spectra per molecule'); print(gm.n.describe().round(2).to_dict()); print(gm.n.value_counts().sort_index().to_dict())
print('adducts per molecule', gm.n_ad.value_counts().sort_index().to_dict(), 'CE settings per molecule', gm.n_ce.value_counts().sort_index().to_dict())
print('polarity per molecule', gm.pol.value_counts().to_dict())
print('adduct sets top:', gm.ad.value_counts().head(10).to_dict())
print('CE strings', d.collision_energy_orig.value_counts().to_dict())
print('combos adduct x CE per molecule', d.groupby('inchikey14').apply(lambda x: len(set(zip(x.adduct, x.collision_energy_orig)))).value_counts().sort_index().to_dict())
tg = pd.read_parquet(f'{C}/test_mol_groups.parquet') if __import__('os').path.exists(f'{C}/test_mol_groups.parquet') else None
if tg is not None:
    print('visible test spectra/molecule', tg.n.describe().round(2).to_dict(), tg.n.value_counts().sort_index().to_dict())
    print('visible test adduct sets', tg.ad.value_counts().head(6).to_dict())
e = df[df.ingest_lib == E180]
ge = e.groupby('inchikey14').size()
print('enveda-180 spectra/molecule', ge.describe().round(2).to_dict())
print('enveda-180 CE strings', e.collision_energy_orig.value_counts(normalize=True).head(8).round(3).to_dict())
print('enveda-180 adducts', e.adduct.value_counts(normalize=True).head(10).round(3).to_dict())
fig, ax = plt.subplots(1, 2, figsize=(10, 3.5))
ax[0].bar(*np.unique(gm.n, return_counts=True)); ax[0].set_title('enveda-np-examples: spectra per molecule')
if tg is not None: ax[1].bar(*np.unique(tg.n, return_counts=True), color='C1'); ax[1].set_title('visible test: spectra per molecule')
plt.savefig(f'{F}/spectra_per_molecule.png'); plt.close()

# ---------------- 7. preprocessing stats ----------------
pp = allg.groupby('grp').agg(peaks_med=('n_pk', 'median'), top10=('top10_share', 'median'), top20=('top20_share', 'median'),
                             iso_share=('iso_share', 'median'), prec_present=('prec_share', lambda s: (s > 0).mean()),
                             prec_share_med_if_present=('prec_share', lambda s: s[s > 0].median()),
                             abovep_present=('abovep_share', lambda s: (s > 0).mean()), abovep_share_mean=('abovep_share', 'mean'))
print('## preprocessing'); md(pp.round(3))
x = df[df.ingest_lib == NPX]
for t in ['n_ge_0.001', 'n_ge_0.005', 'n_ge_0.01', 'n_ge_0.05']:
    print(t, 'NPX median', x[t].median(), 'q90', x[t].quantile(.9), '| e180 median', df.loc[df.ingest_lib == E180, t].median(), '| test', te[t].median())
fig, ax = plt.subplots(figsize=(7, 4))
ks = [5, 10, 20, 50, 100]
tk = pd.concat([df[['grp'] + [f'top{k}_share' for k in ks]], te.assign(grp='TEST(visible)')[['grp'] + [f'top{k}_share' for k in ks]]])
for g, d in tk.groupby('grp'):
    ax.plot(ks, [d[f'top{k}_share'].median() for k in ks], marker='o', label=g)
ax.set_xscale('log'); ax.set_xlabel('top-N peaks kept'); ax.set_ylabel('median share of total intensity'); ax.legend(); ax.grid(alpha=.3)
plt.savefig(f'{F}/topN_intensity_share.png'); plt.close()
# min gap (centroiding/profile)
print('min peak gap (Da) quantiles by group:')
mg = pd.concat([df[['grp', 'min_gap']], te.assign(grp='TEST(visible)')[['grp', 'min_gap']]])
print(mg.replace(np.inf, np.nan).groupby('grp').min_gap.quantile([.1, .5, .9]).unstack().round(4).to_string())
open(f'{C}/table_perlib.md', 'w', encoding='utf-8').write(T1)
