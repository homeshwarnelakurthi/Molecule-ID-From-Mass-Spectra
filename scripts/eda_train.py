import sys, pandas as pd, numpy as np, pyarrow.parquet as pq
sys.stdout.reconfigure(encoding='utf-8')
cols = ['ingest_lib','inchikey14','molecular_formula','ionization_mode','instrument_type','adduct','precursor_mz','precursor_error_ppm','num_peaks','base_peak_intensity','collision_energy_orig_units']
df = pd.read_parquet('data/train.parquet', columns=cols)
print('rows', len(df), 'unique ik14', df.inchikey14.nunique(), 'unique formulas', df.molecular_formula.nunique())
g = df.groupby('ingest_lib').agg(n=('inchikey14','size'), uniq=('inchikey14','nunique'), pos=('ionization_mode', lambda s:(s=='positive').mean()), med_peaks=('num_peaks','median'), med_ppm_abs=('precursor_error_ppm', lambda s: s.abs().median()))
print(g.sort_values('n', ascending=False).round(3).to_string())
print('\nadduct top 20'); print(df.adduct.value_counts().head(20).to_string())
print('\nCE units'); print(df.collision_energy_orig_units.value_counts(dropna=False).to_string())
print('\nnum_peaks quantiles', df.num_peaks.quantile([.05,.25,.5,.75,.95,.99]).to_dict())
print('|ppm| quantiles', df.precursor_error_ppm.abs().quantile([.5,.9,.95,.99,.999]).to_dict())
print('instrument top 15'); print(df.instrument_type.value_counts(dropna=False).head(15).to_string())
# overlap of structures between libs
s = df.groupby('inchikey14').ingest_lib.nunique(); print('\nstructures in >1 lib:', (s>1).mean().round(3))
e180 = set(df.loc[df.ingest_lib=='enveda-180','inchikey14']); npx = set(df.loc[df.ingest_lib=='enveda-np-examples','inchikey14']); others=set(df.loc[~df.ingest_lib.isin(['enveda-180','enveda-np-examples']),'inchikey14'])
print('enveda-180 structs', len(e180), 'also in other libs', len(e180&others))
print('np-examples structs', len(npx), 'also in other libs', len(npx&others), 'in e180', len(npx&e180))
d = df[df.ingest_lib=='enveda-np-examples']; print('\nnp-examples adducts'); print(d.adduct.value_counts().to_string()); print('np-examples ppm median/q05/q95', d.precursor_error_ppm.median(), d.precursor_error_ppm.quantile(.05), d.precursor_error_ppm.quantile(.95))
