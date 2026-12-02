# CASMI 2026 holdout evaluation on Kaggle CPU (internet OFF).
# Inputs: competition data, homeshwarrao/casmi26-baseline-artifacts (code + fpnet.pt), homeshwarrao/casmi26-holdout
# (pseudo-test + solution files), the output of homeshwarrao/casmi26-data-build (rebuilt COCONUT / LOTUS / full
# PubChem), metric/rdkit-2026-3-3-wheel. Optionally a kernel output that contains MODEL_FILE (e.g. fpnet2.pt).
# Pipeline (all on the holdout split; holdout rows excluded from the library and from FP-model training):
#   build_library --tag holdout --exclude  ->  build_candidates --sources rebuilt  ->  features --holdout
#   -> fp_features --pubchem --pubchem-src full (fp prefilter)  ->  ranker cv (OOF)  ->  rank.py diag + OOF submission
#   -> score.py (official metric functions)
#   -> stage2.py cv (top-K re-ranker: frag / frag+analog / analog features, OOF by the same folds) -> score.py with
#      --baseline (paired vs first stage) -> stage2.py fit (all holdout molecules)  ->  /kaggle/working/holdout_summary.json
# ---- parameters ------------------------------------------------------------------------------------------------
MODEL_FILE = 'fpnet2.pt,fpnet2_s1.pt'   # 'fpnet.pt' (type 1) / 'fpnet2.pt' (type 2), both in the artifacts dataset;
                             # comma-separated list = ensemble (per-bit probabilities averaged with MODEL_WEIGHTS)
MODEL_TYPE = '2,2'           # 1 = EmbeddingBag MLP (fp_model), 2 = PeakFormer (fp_model2); comma-separated per model
MODEL_WEIGHTS = ''           # '' = equal weights
MAX_PUBCHEM = 8000           # PubChem candidates kept per molecule after the prefilter
PPM = 5.0                    # PubChem mass window (+-ppm); 90 % of true answers are within +-2.3 ppm
PREFILTER = 'fp'             # 'fp' = keep top MAX_PUBCHEM by model log-likelihood; 'mass' = closest in mass
MAX_WINDOW = 40000           # hard cap on the PubChem window before the fp prefilter
FP_WORKERS = 4               # process pool for candidate fingerprinting
SAVE_FEATS = True            # also write the OOF feature table (no SMILES) for local analysis
STAGE2_K = 300               # stage-2 re-ranks the top-K first-stage candidates per molecule
STAGE2_VARIANTS = ['frag', 'frag_analog', 'analog']   # stage-2 feature sets evaluated (and fitted) here
# ----------------------------------------------------------------------------------------------------------------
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
PARAMS = dict(MODEL_FILE=MODEL_FILE, MODEL_TYPE=MODEL_TYPE, MODEL_WEIGHTS=MODEL_WEIGHTS, MAX_PUBCHEM=MAX_PUBCHEM, PPM=PPM, PREFILTER=PREFILTER,
              MAX_WINDOW=MAX_WINDOW, FP_WORKERS=FP_WORKERS, STAGE2_K=STAGE2_K, STAGE2_VARIANTS=STAGE2_VARIANTS)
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
run('fp_features', f'{S}/fp_features.py', '--tag', 'holdout', '--feats', 'feats_holdout.parquet', '--holdout',
    '--pubchem', '--pubchem-src', 'full', '--ppm', str(PPM), '--prefilter', PREFILTER,
    '--max-pubchem', str(MAX_PUBCHEM), '--max-window', str(MAX_WINDOW), '--fp-workers', str(FP_WORKERS),
    '--model', MODEL_FILE, '--model-type', str(MODEL_TYPE), '--model-weights', MODEL_WEIGHTS)
run('ranker_cv', f'{S}/ranker.py', 'cv', '--tag', 'holdout', '--feats', 'feats_holdout_pc_fp.parquet')
OUT = '/kaggle/working'
# ranker fitted on ALL holdout molecules with these exact features -> candidate ranker.txt for the submission notebook
run('ranker_fit', f'{S}/ranker.py', 'fit', '--tag', 'holdout', '--feats', 'feats_holdout_pc_fp.parquet',
    '--model-out', 'ranker.txt')
shutil.copy(f'{WORK}/ranker.txt', f'{OUT}/ranker.txt')
run('rank_diag', f'{S}/rank.py', '--tag', 'holdout', '--feats', 'feats_holdout_pc_fp_oof.parquet', '--rule', 'model',
    '--diag', '--out', f'{OUT}/oof_submission.csv', tee=f'{OUT}/rank_diag.txt')
run('score', f'{PROJ}/scripts/validation/score.py', f'{OUT}/oof_submission.csv', '--holdout', f'{DATA}/holdout',
    '--skip-official-check', '--boot', '1000', '--per-molecule', f'{OUT}/per_molecule.csv', tee=f'{OUT}/score.txt')

# --- stage 2: re-rank the first-stage top-K with fragment-explanation (frag.py) and analog (class3/analog.py)
# features. Analog search uses the same strict holdout library as the first stage; no generated candidates.
V = ','.join(STAGE2_VARIANTS)
run('stage2_cv', f'{S}/stage2.py', 'cv', '--tag', 'holdout', '--feats', 'feats_holdout_pc_fp_oof.parquet',
    '--holdout-fix', '--k', str(STAGE2_K), '--workers', NCPU, '--variants', V, '--sub-prefix', f'{OUT}/oof_stage2',
    tee=f'{OUT}/stage2_cv.txt')
for v in STAGE2_VARIANTS:
    run(f'score_stage2_{v}', f'{PROJ}/scripts/validation/score.py', f'{OUT}/oof_stage2_{v}.csv', '--holdout',
        f'{DATA}/holdout', '--skip-official-check', '--boot', '1000', '--per-molecule', f'{OUT}/per_molecule_stage2_{v}.csv',
        '--baseline', f'{OUT}/oof_submission.csv', tee=f'{OUT}/score_stage2_{v}.txt')
if {'frag', 'frag_analog'} <= set(STAGE2_VARIANTS):     # does analog add to frag? (paired)
    run('score_fa_vs_f', f'{PROJ}/scripts/validation/score.py', f'{OUT}/oof_stage2_frag_analog.csv', '--holdout',
        f'{DATA}/holdout', '--skip-official-check', '--boot', '1000', '--baseline', f'{OUT}/oof_stage2_frag.csv',
        tee=f'{OUT}/score_stage2_frag_analog_vs_frag.txt')
run('stage2_fit', f'{S}/stage2.py', 'fit', '--tag', 'holdout', '--feats', 'feats_holdout_pc_fp_oof.parquet',
    '--holdout-fix', '--k', str(STAGE2_K), '--workers', NCPU, '--variants', V)
for v in STAGE2_VARIANTS:
    shutil.copy(f'{WORK}/stage2_{v}.txt', f'{OUT}/stage2_{v}.txt')
shutil.copy(f'{WORK}/stage2_frag.txt', f'{OUT}/frag_ranker.txt')       # name used in the task description
shutil.copy(f'{WORK}/stage2_feats_top{STAGE2_K}.parquet', f'{OUT}/stage2_feats_top{STAGE2_K}.parquet')

# --- summary ------------------------------------------------------------------------------------------------------
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

SHARES = {1: 0.28, 2: 0.20, 3: 0.52}
pm = pd.read_csv(f'{OUT}/per_molecule.csv')
F = pd.read_parquet(f'{WORK}/feats_holdout_pc_fp_oof.parquet')
sol = pd.read_csv(f'{DATA}/holdout/solution_meta.csv')[['molecule_id', 'ik14']]
pool = F.merge(sol, on=['molecule_id', 'ik14'])
pm['in_pool'] = pm.molecule_id.isin(pool.molecule_id)
pm['in_pool_pubchem'] = pm.molecule_id.isin(pool.loc[pool.in_pubchem.astype(bool), 'molecule_id'])
per_class = pm.groupby('sim_class').rr.mean()
summary = {
    'params': PARAMS, 'versions': VERSIONS,
    'n_molecules': int(len(pm)),
    'weighted_mrr': round(float(sum(per_class.get(c, 0) * w for c, w in SHARES.items())), 4),
    'unweighted_mrr': round(float(pm.rr.mean()), 4),
    'per_class_mrr': {int(c): round(float(v), 4) for c, v in per_class.items()},
    'per_class_source': [{'sim_class': int(c), 'source': s, 'n': int(len(g)), 'mrr': round(float(g.rr.mean()), 4),
                          'top1': round(float((g.rr == 1).mean()), 4), 'recall_in_pool': round(float(g.in_pool.mean()), 4),
                          'answer_from_pubchem_tier': round(float(g.in_pool_pubchem.mean()), 4)}
                         for (c, s), g in pm.groupby(['sim_class', 'source'])],
    'recall_in_pool_by_class': {int(c): round(float(v), 4) for c, v in pm.groupby('sim_class').in_pool.mean().items()},
    'median_candidates_per_molecule': float(F.groupby('molecule_id').size().median()),
    'stage_seconds': TIMES, 'runtime_min': round((time.time() - T0) / 60, 1),
}


def _paired(path):
    import re
    txt = open(path).read()
    m = re.search(r'delta weighted = ([+-][0-9.]+)\s+95% CI \[([+-][0-9.]+), ([+-][0-9.]+)\]', txt)
    return {'delta_weighted': float(m.group(1)), 'ci95': [float(m.group(2)), float(m.group(3))]} if m else None


def _stats(p):
    d = pd.read_csv(p)
    pc = d.groupby('sim_class').rr.mean()
    return {'weighted_mrr': round(float(sum(pc.get(c, 0) * w for c, w in SHARES.items())), 4),
            'per_class_mrr': {int(c): round(float(v), 4) for c, v in pc.items()},
            'per_class_source': {f'{c}_{s}': round(float(g.rr.mean()), 4) for (c, s), g in d.groupby(['sim_class', 'source'])}}


summary['first_stage'] = _stats(f'{OUT}/per_molecule.csv')
summary['stage2'] = {v: {**_stats(f'{OUT}/per_molecule_stage2_{v}.csv'),
                         'paired_vs_first_stage': _paired(f'{OUT}/score_stage2_{v}.txt')} for v in STAGE2_VARIANTS}
if os.path.exists(f'{OUT}/score_stage2_frag_analog_vs_frag.txt'):
    summary['stage2']['frag_analog']['paired_vs_frag'] = _paired(f'{OUT}/score_stage2_frag_analog_vs_frag.txt')
json.dump(summary, open(f'{OUT}/holdout_summary.json', 'w'), indent=2)
print(json.dumps(summary, indent=2), flush=True)
if SAVE_FEATS:
    F.drop(columns=[c for c in ['smiles'] if c in F]).to_parquet(f'{OUT}/feats_holdout_pc_fp_oof.parquet', index=False)
shutil.rmtree(PROJ, ignore_errors=True)
log('done')
