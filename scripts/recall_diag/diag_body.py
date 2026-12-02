
# ---------------------------------------------------------------------------------------------------------------
# diagnostic loop: same code path as fp_features.py (imported from the artifacts dataset), but per molecule we keep
# the whole +-20 ppm PubChem window and record where the answer sits.
sys.path.insert(0, S)
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow as pa  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402
import features as fe  # noqa: E402
import fp_features as ff  # noqa: E402
from fp_model2 import load_model2, predict_spectra  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402

fe.HOLDOUT_FIX = True
OUT = '/kaggle/working'
sol = pd.read_csv(f'{DATA}/holdout/solution_meta.csv').set_index('molecule_id')
q = fe.prepare_queries(pd.read_parquet(f'{DATA}/holdout/test.parquet'))
F = pd.read_parquet(f'{WORK}/feats_holdout.parquet', columns=['molecule_id', 'ik14'])
models = [load_model2(f'{WORK}/{m}') for m in MODEL_FILE.split(',')]
pcf = ff.PubChemFull()
COLS = ['smiles', 'ik14', 'mass', 'multi', 'isotopic', 'charged']


def window(lo, hi):
    tabs = [pq.read_table(f, columns=COLS, filters=[('mass', '>=', lo), ('mass', '<=', hi)])
            for f, a, b in pcf.parts if b >= lo and a <= hi]
    return pa.concat_tables(tabs).to_pandas() if tabs else pd.DataFrame(columns=COLS)


def ik14_chunk(smiles):
    from rdkit import Chem, RDLogger
    RDLogger.DisableLog('rdApp.*')
    out = []
    for s in smiles:
        try:
            m = Chem.MolFromSmiles(s)
            out.append(Chem.MolToInchiKey(m)[:14] if m is not None else '')
        except Exception:
            out.append('')
    return out


ff._POOL = ProcessPoolExecutor(FP_WORKERS)
rows = []
for n, mid in enumerate(MISSED + FOUND_SAMPLE):
    g = q[q.molecule_id == mid]
    s = sol.loc[mid]
    ans, mt = s.ik14, float(s.mass)
    M = float(np.median(g.M))
    r = dict(molecule_id=mid, sim_class=int(s.sim_class), source=s.source, missed=mid in MISSED_SET, mass_true=mt, M=M,
             q_ppm=(M - mt) / mt * 1e6, n_spec=len(g), adducts='|'.join(sorted(set(g.adduct))))
    have = set(F.loc[F.molecule_id == mid, 'ik14'])
    r['n_tier1'] = len(have)
    r['ans_in_tier1'] = ans in have
    P = None
    if (g.mz.map(len) >= 3).any():
        items = [(x.mz, x.it, x.M, x.prec, x.adduct, x.mode, x.ce) for x in g.itertuples() if len(x.mz) >= 3]
        P = np.mean([np.asarray(predict_spectra(m, items)).mean(0) for m in models], axis=0)
        P = np.asarray(P).clip(1e-4, 1 - 1e-4)
    r['has_P'] = P is not None
    lo = min(M * (1 - 20e-6), mt * (1 - 3e-6))
    hi = max(M * (1 + 20e-6), mt * (1 + 3e-6))
    w = window(lo, hi)
    hit = w[w.ik14 == ans]
    r['in_pubchem'] = len(hit) > 0
    if len(hit):
        h = hit.iloc[0]
        r.update(pc_mass=float(h.mass), pc_multi=bool(h.multi), pc_isotopic=bool(h.isotopic), pc_charged=bool(h.charged),
                 pc_ppm_vs_M=(float(h.mass) - M) / M * 1e6)
    else:
        # is the structure in PubChem under a different PubChem key? (RDKit InChIKey of the PubChem SMILES, +-3 ppm of truth)
        near = w[(w.mass - mt).abs() <= mt * 3e-6]
        sm = near.smiles.tolist()
        keys = [k for part in ff._POOL.map(ik14_chunk, [sm[i:i + 500] for i in range(0, len(sm), 500)]) for k in part]
        alt = near[np.asarray(keys, dtype=object) == ans] if len(near) else near
        r['n_near_true'] = len(near)
        r['alt_key_match'] = len(alt) > 0
        if len(alt):
            a0 = alt.iloc[0]
            r.update(alt_pc_ik14=a0.ik14, alt_multi=bool(a0.multi), alt_isotopic=bool(a0.isotopic), alt_charged=bool(a0.charged),
                     alt_ppm_vs_M=(float(a0.mass) - M) / M * 1e6, alt_in_tier1=a0.ik14 in have)
    # pipeline-equivalent candidate set at each ppm: drop multi/isotopic, cap MAX_WINDOW by mass, dedupe vs tier 1
    clean = w[~w.multi.astype(bool) & ~w.isotopic.astype(bool)]
    clean = clean[(clean.mass - M).abs() <= M * 20e-6].reset_index(drop=True)
    if len(clean):
        pfp, ok = ff.fp_parallel(clean.smiles.tolist())
        ll = ff.fp_loglik(pfp, P) if P is not None else np.zeros(len(clean), np.float32)
        ll = np.where(ok, ll, -np.inf)
    else:
        ok = np.zeros(0, bool)
        ll = np.zeros(0)
    clean['ll'] = ll
    clean['ok'] = ok
    clean['dm'] = (clean.mass - M).abs()
    for p in (5, 10, 20):
        c = clean[clean.dm <= M * p * 1e-6]
        r[f'win{p}'] = len(c)
        c = c.iloc[np.argsort(c.dm.to_numpy(), kind='stable')[:MAX_WINDOW]]
        r[f'ans_after_cap{p}'] = bool((c.ik14 == ans).any())
        c = c[~c.ik14.isin(have)].drop_duplicates('ik14')
        c = c[c.ok]
        r[f'n_pc{p}'] = len(c)
        a_ = c[c.ik14 == ans]
        if len(a_) and P is not None:
            r[f'fp_rank{p}'] = int((c.ll > a_.ll.iloc[0]).sum()) + 1
            r[f'mass_rank{p}'] = int((c.dm < a_.dm.iloc[0]).sum()) + 1
    rows.append(r)
    if (n + 1) % 10 == 0:
        log(f'{n + 1}/{len(MISSED) + len(FOUND_SAMPLE)} molecules')
        pd.DataFrame(rows).to_csv(f'{OUT}/recall_diag.csv', index=False)
D = pd.DataFrame(rows)
for c_ in ['alt_key_match', 'pc_multi', 'pc_isotopic', 'pc_ppm_vs_M', 'fp_rank5', 'fp_rank10', 'fp_rank20']:
    if c_ not in D:
        D[c_] = np.nan


def cause(r):
    if r.ans_in_tier1:
        return '0 answer in tier 1 (train/COCONUT/LOTUS)'
    if not r.in_pubchem:
        if r.alt_key_match == True:
            return 'A2 in PubChem under a different PubChem InChIKey (RDKit key matches)'
        return 'A1 not in PubChem table'
    if r.pc_multi == True or r.pc_isotopic == True:
        return 'B flagged multi/isotopic (dropped)'
    e = abs(r.pc_ppm_vs_M)
    if e > 5:
        return 'C1 mass error 5-10 ppm' if e <= 10 else ('C2 mass error 10-20 ppm' if e <= 20 else 'C3 mass error >20 ppm')
    if not r.ans_after_cap5:
        return 'D window truncated at MAX_WINDOW'
    if not r.has_P:
        return 'F no usable spectrum (no fp model output)'
    if pd.isna(r.fp_rank5):
        return 'G SMILES not parseable / other'
    if r.fp_rank5 > MAX_PUBCHEM:
        return 'E fp prefilter: rank > MAX_PUBCHEM'
    return 'H kept by PubChem tier (rank <= MAX_PUBCHEM)'


D['cause'] = D.apply(cause, axis=1)
D.to_csv(f'{OUT}/recall_diag.csv', index=False)
pd.set_option('display.width', 250)
pd.set_option('display.max_rows', 300)
pd.set_option('display.max_columns', 60)
print(pd.crosstab(D.cause, [D.missed, D.sim_class, D.source]).to_string(), flush=True)
cols = ['molecule_id', 'sim_class', 'source', 'missed', 'q_ppm', 'pc_ppm_vs_M', 'win5', 'win10', 'win20', 'n_pc5', 'fp_rank5',
        'fp_rank10', 'fp_rank20', 'mass_rank5', 'alt_key_match', 'cause']
print(D[[c for c in cols if c in D]].to_string(), flush=True)
Dm = D[D.missed]
summary = {'params': PARAMS, 'n_missed': len(MISSED), 'n_found_sample': len(FOUND_SAMPLE),
           'cause_counts_missed': {f'{c}/{s}': gg.cause.value_counts().to_dict() for (c, s), gg in Dm.groupby(['sim_class', 'source'])},
           'cause_counts_found_sample': D[~D.missed].cause.value_counts().to_dict(),
           'fp_rank5_quantiles_found_sample': D[~D.missed].fp_rank5.describe(percentiles=[.5, .9, .95, .99]).round(1).to_dict(),
           'fp_rank5_missed_E': sorted(D[D.cause.str.startswith('E')].fp_rank5.dropna().astype(int).tolist()),
           'stage_seconds': TIMES, 'runtime_min': round((time.time() - T0) / 60, 1)}
json.dump(summary, open(f'{OUT}/recall_diag_summary.json', 'w'), indent=2, default=str)
print(json.dumps(summary, indent=2, default=str), flush=True)
shutil.rmtree(PROJ, ignore_errors=True)
log('done')
