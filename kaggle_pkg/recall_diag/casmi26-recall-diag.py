# CASMI 2026: why are class-1/2 holdout answers missing from the candidate pool?  Kaggle CPU, internet OFF, private.
# Same inputs and the same first steps (build_library, build_candidates, features) as casmi26-holdout-eval-pf2; then,
# only for the molecules listed below (all 75 class-1/2 answers missed by that run + 80 found class-2
# molecules as a control), the full +-20 ppm PubChem window is fingerprinted and every missed answer is attributed to
# exactly one cause (not in PubChem / flagged / mass error / window cap / fp prefilter rank).
MODEL_FILE = 'fpnet2.pt,fpnet2_s1.pt'
MODEL_TYPE = '2,2'
MAX_PUBCHEM = 4000
MAX_WINDOW = 40000
FP_WORKERS = 4
MISSED = ['h_d0a491', 'h_fe9842', 'h_27fdc6', 'h_fa4ce3', 'h_c2e57c', 'h_3f6a40', 'h_5eb605', 'h_748a74', 'h_09c293', 'h_89a5e2', 'h_a1116e', 'h_c57249', 'h_e838a9', 'h_f0fdc0', 'h_576691', 'h_9481c0', 'h_018147', 'h_d87198', 'h_23f655', 'h_ea3ffc', 'h_04673e', 'h_fcf23b', 'h_0cf2f7', 'h_4702ce', 'h_75b121', 'h_91089f', 'h_c363fc', 'h_dd2b56', 'h_8a8d75', 'h_5b551c', 'h_4f5f8c', 'h_231bc2', 'h_312670', 'h_2a6bc2', 'h_277695', 'h_54c205', 'h_aa422c', 'h_889a7c', 'h_bf70bd', 'h_c7c815', 'h_2faf6b', 'h_803954', 'h_d92412', 'h_ed0529', 'h_06611d', 'h_f45baf', 'h_4ba913', 'h_a041db', 'h_4dcc2a', 'h_4ac3e0', 'h_e489b6', 'h_93ea51', 'h_c2cbe9', 'h_b7a3af', 'h_0900fd', 'h_4046b8', 'h_eaa5fc', 'h_d9de28', 'h_a2056b', 'h_65aea5', 'h_44fbaf', 'h_69e4a8', 'h_9ff80f', 'h_39dcf7', 'h_427d30', 'h_bdc268', 'h_7b3ad9', 'h_1a3761', 'h_acff38', 'h_9bfc1d', 'h_63d5c8', 'h_539a0f', 'h_721dd2', 'h_adb41f', 'h_2a12e2']
FOUND_SAMPLE = ['h_34a468', 'h_f2ce31', 'h_8738a4', 'h_688008', 'h_91b636', 'h_864ddd', 'h_f3e5a0', 'h_44f13e', 'h_5e6c3d', 'h_b0995c', 'h_69120e', 'h_8806a0', 'h_3d41f6', 'h_010dd0', 'h_70cc53', 'h_aa0377', 'h_448f35', 'h_bf9ece', 'h_74db3a', 'h_51717a', 'h_c84353', 'h_6e2db1', 'h_b4e31a', 'h_36dbbd', 'h_98c829', 'h_613186', 'h_17b6c7', 'h_2ea1db', 'h_5d9207', 'h_6bde17', 'h_a7d392', 'h_c51181', 'h_978a03', 'h_d16b05', 'h_30ad7a', 'h_271f80', 'h_825e65', 'h_dc78e3', 'h_7002b9', 'h_69f517', 'h_b4d6cc', 'h_e0e61e', 'h_c5a74a', 'h_008c99', 'h_5f795e', 'h_52a4fd', 'h_952ca9', 'h_ef3848', 'h_37ae27', 'h_fb0806', 'h_00917f', 'h_85f4fd', 'h_6bf01f', 'h_b4abee', 'h_14ab35', 'h_4455ec', 'h_c0b011', 'h_2f5812', 'h_43b342', 'h_61a52d', 'h_38a606', 'h_fd0d0f', 'h_38953e', 'h_65b795', 'h_5b8209', 'h_cd598b', 'h_80c756', 'h_1d1257', 'h_031e2c', 'h_c7150d', 'h_188088', 'h_1b562b', 'h_ae83ec', 'h_192865', 'h_3a3f44', 'h_4b20a0', 'h_7cdd82', 'h_aff3bb', 'h_b7f2de', 'h_83a485']
MISSED_SET = set(MISSED)
import glob
import json
import os
import shutil
import subprocess
import sys
import time

T0 = time.time()
TIMES = {}


def log(msg):
    print(f'[{time.time() - T0:7.0f}s] {msg}', flush=True)


def find(pattern):
    hits = sorted(glob.glob(f'/kaggle/input/**/{pattern}', recursive=True), key=len)
    if not hits:
        raise FileNotFoundError(pattern)
    return hits[0]


try:
    import rdkit  # noqa: F401
except ImportError:
    tag = f'cp{sys.version_info.major}{sys.version_info.minor}'
    subprocess.run([sys.executable, '-m', 'pip', 'install', '--no-deps', '--no-index',
                    find(f'rdkit-2026.3.3-{tag}-*.whl')], check=True)
import importlib.metadata as _md  # noqa: E402


def _ver(p):
    try:
        return _md.version(p)
    except _md.PackageNotFoundError:
        return 'n/a'


VERSIONS = {p: _ver(p) for p in ['numpy', 'pandas', 'pyarrow', 'scipy', 'scikit-learn', 'torch', 'lightgbm', 'rdkit']}
print('versions: python ' + sys.version.split()[0] + ' ' + ' '.join(f'{k}={v}' for k, v in VERSIONS.items()), flush=True)
PARAMS = dict(MODEL_FILE=MODEL_FILE, MODEL_TYPE=MODEL_TYPE, MAX_PUBCHEM=MAX_PUBCHEM, MAX_WINDOW=MAX_WINDOW)
print('params:', PARAMS, f'cpus {os.cpu_count()}', flush=True)

# --- project layout ---------------------------------------------------------------------------------------------
PROJ = '/kaggle/temp/proj' if os.path.isdir('/kaggle/temp') else '/tmp/proj'
DATA = f'{PROJ}/data'
WORK = f'{DATA}/work/holdout'
for d in ['scripts/baseline', 'scripts/validation', 'scripts/data', 'data/holdout', 'data/work/holdout']:
    os.makedirs(f'{PROJ}/{d}', exist_ok=True)
code = os.path.dirname(find('code/run_pipeline.py'))
for f in glob.glob(f'{code}/*.py'):
    shutil.copy(f, f'{PROJ}/scripts/baseline/')
shutil.copy(f'{code}/score.py', f'{PROJ}/scripts/validation/')
shutil.copy(f'{code}/casmi_metric.py', f'{PROJ}/scripts/')
comp = os.path.dirname(next(p for p in sorted(glob.glob('/kaggle/input/**/train.parquet', recursive=True), key=len)
                            if 'mass-spectra' in p.lower()))
os.symlink(f'{comp}/train.parquet', f'{DATA}/train.parquet')
os.symlink(f'{comp}/test.parquet', f'{DATA}/test.parquet')
hold = os.path.dirname(find('solution_meta.csv'))
for f in glob.glob(f'{hold}/*'):
    os.symlink(f, f'{DATA}/holdout/{os.path.basename(f)}')
rebuilt = os.path.dirname(os.path.dirname(find('external_rebuilt/pubchem_full/index.json')))
os.symlink(rebuilt, f'{DATA}/external_rebuilt')
for f in ['coconut/coconut.parquet', 'lotus/lotus.parquet', 'pubchem_full/index.json']:
    assert os.path.exists(f'{DATA}/external_rebuilt/{f}'), f
for _m in MODEL_FILE.split(','):
    shutil.copy(find(_m), f'{WORK}/{_m}')
log(f'inputs linked: comp={comp} code={code} holdout={hold} rebuilt={rebuilt} model(s)={[find(m) for m in MODEL_FILE.split(",")]}')

os.environ['CASMI_ROOT'] = PROJ
S = f'{PROJ}/scripts/baseline'
NCPU = str(os.cpu_count() or 4)


def run(name, *args, tee=None):
    t = time.time()
    log(f'>> [{name}] ' + ' '.join(args))
    p = subprocess.run([sys.executable, '-I', *args], env=os.environ.copy(), text=True,
                       stdout=subprocess.PIPE if tee else None, stderr=subprocess.STDOUT if tee else None)
    if tee:
        print(p.stdout, flush=True)
        open(tee, 'w').write(p.stdout)
    TIMES[name] = round(time.time() - t)
    log(f'[{name}] exit {p.returncode} in {TIMES[name]} s')
    if p.returncode:
        raise SystemExit(f'{name} failed')


run('build_library', f'{S}/build_library.py', '--tag', 'holdout', '--exclude', f'{DATA}/holdout/train_exclude_rows.npy',
    '--workers', NCPU)
run('build_candidates', f'{S}/build_candidates.py', '--tag', 'holdout', '--sources', 'rebuilt', '--workers', NCPU)
run('features', f'{S}/features.py', '--tag', 'holdout', '--holdout')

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
