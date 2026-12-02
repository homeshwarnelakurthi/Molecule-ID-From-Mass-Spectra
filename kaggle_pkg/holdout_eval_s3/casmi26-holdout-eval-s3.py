# ===== s3 variant: THREE-seed first stage (fpnet2 + _s1 + _s2) + forward-model features at top-150 + popularity =====
# Extra inputs vs pf2: kernel homeshwarrao/casmi26-fwd-holdout-150 (fwd_holdout_top60.parquet, fwd_gl_holdout_top60.parquet; built
# on the 2-SEED pf2 first-stage OOF scores -> REUSED here, rows of the 3-seed top-150 that are missing stay NaN; fwd rows whose 3-seed
# first-stage rank is > FWD_TOPK are masked to NaN so holdout coverage follows the test-time rule), kernel
# homeshwarrao/casmi26-pubchem-pop (pubchem_pop.parquet, the same table the submission notebook uses). See research/s3_runbook.md.
# Outputs: ranker.txt (3-seed), stage2_frag_analog.txt, stage2_frag_analog_fwd_s3.txt, stage2_frag_analog_fwd_pop_s3.txt (+ OOF
# submissions / paired scores vs the 3-seed first stage and vs 3-seed frag_analog).
# --------------------------------------------------------------------------------------------------------------------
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
MODEL_FILE = 'fpnet2.pt,fpnet2_s1.pt,fpnet2_s2.pt'   # all three in the artifacts dataset (fpnet2_s2.pt must be added first: the
                             # seed-2 training kernel names its output fpnet2.pt, rename it before versioning the dataset)
MODEL_TYPE = '2,2,2'         # 1 = EmbeddingBag MLP (fp_model), 2 = PeakFormer (fp_model2); comma-separated per model
MODEL_WEIGHTS = ''           # '' = equal weights
MAX_PUBCHEM = 4000           # PubChem candidates kept per molecule after the prefilter
PPM = 5.0                    # PubChem mass window (+-ppm); 90 % of true answers are within +-2.3 ppm
PREFILTER = 'fp'             # 'fp' = keep top MAX_PUBCHEM by model log-likelihood; 'mass' = closest in mass
MAX_WINDOW = 40000           # hard cap on the PubChem window before the fp prefilter
FP_WORKERS = 4               # process pool for candidate fingerprinting
SAVE_FEATS = True            # also write the OOF feature table (no SMILES) for local analysis
STAGE2_K = 300               # stage-2 re-ranks the top-K first-stage candidates per molecule
STAGE2_VARIANTS = ['frag_analog']   # CLI stage-2 variants (cv + fit): the 3-seed frag_analog baseline + the frag/analog cache
FWD_TOPK = 60                # test-time --fwd-topk; holdout fwd features are masked to first-stage (3-seed) rank <= FWD_TOPK
S3_VARIANTS = ['frag_analog_fwd', 'frag_analog_fwd_pop']   # fitted in-kernel (the CLI cannot pass fwd / pop to build_table)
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
              MAX_WINDOW=MAX_WINDOW, FP_WORKERS=FP_WORKERS, STAGE2_K=STAGE2_K, STAGE2_VARIANTS=STAGE2_VARIANTS,
              FWD_TOPK=FWD_TOPK, S3_VARIANTS=S3_VARIANTS)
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
shutil.copy(f'{WORK}/stage2_feats_top{STAGE2_K}.parquet', f'{OUT}/stage2_feats_top{STAGE2_K}.parquet')

# --- stage 2 with forward-model (top-150, reused from the 2-seed run) + popularity features ---------------------------
S3_SCRIPT = f'''
import sys, time, json
import numpy as np, pandas as pd
sys.path.insert(0, {S!r})
import stage2, rank
from common import WORK, DATA
tag, K, OUT, NCPU = 'holdout', {STAGE2_K}, {OUT!r}, {int(NCPU)}
FWD_PATHS = {[find('fwd_holdout_top60.parquet'), find('fwd_gl_holdout_top60.parquet')]!r}
POP = {find('pubchem_pop.parquet')!r}
VARS = {S3_VARIANTS!r}
FWD_TOPK = {FWD_TOPK}
stage2.PARAMS['num_threads'] = NCPU
stage2.ensure_smiles = lambda T, tag: T            # raw frag / analog columns come from the cache written by stage2 cv
F = pd.read_parquet(WORK / tag / 'feats_holdout_pc_fp_oof.parquet')
cache = WORK / tag / f'stage2_feats_top{{K}}.parquet'
assert cache.exists(), cache
T = stage2.build_table(F, None, K, True, NCPU, tag, str(cache), want_frag=True, want_analog=True, fwd=FWD_PATHS, pop=POP)
# the fwd table was built on the 2-seed first stage: (a) keep forward features only for 3-seed first-stage rank <= FWD_TOPK,
# as at test time; (b) rows of the 3-seed top-FWD_TOPK that the 2-seed table lacks stay NaN. Log how big (b) is.
far = (T.orig_rank > FWD_TOPK).to_numpy()
for c in stage2.FWD:
    if c != 'fwd_ens_z':
        T.loc[far, c] = np.nan
T['fwd_ens_z'] = T[['fwd_cos_z', 'gl_cos_z']].mean(1)
T = stage2._labels(T)
near = ~far
print(f'[s3] 3-seed top-{{FWD_TOPK}} rows {{int(near.sum())}}: ICEBERG covered {{float(T.fwd_cos_mean[near].notna().mean()):.3f}}, '
      f'GLACIER covered {{float(T.gl_cos_mean[near].notna().mean()):.3f}}; answer rows in top-{{FWD_TOPK}}: '
      f'{{int(T.y[near].sum())}}, of which ICEBERG covered {{int(T.y[near & T.fwd_cos_mean.notna().to_numpy()].sum())}}', flush=True)
mids = pd.read_parquet(DATA / 'holdout/test.parquet', columns=['molecule_id']).molecule_id.drop_duplicates().tolist()
rank.ARGS = type('A', (), {{'tag': tag}})()
for v in VARS:
    cols = stage2.VARIANTS[v]
    t0 = time.time()
    s2 = np.full(len(T), np.nan)
    for f in sorted(T.fold.dropna().unique()):
        m = stage2.fit_model(T[T.fold != f], cols)
        te = (T.fold == f).to_numpy()
        s2[te] = m.predict(T.loc[te, cols])
    imp = pd.Series(m.feature_importance('gain'), cols)
    print(f'[s3:{{v}}] cv {{time.time() - t0:.0f}}s; top gains (last fold):\\n' + (imp / imp.sum()).sort_values(ascending=False).round(3).head(12).to_string(), flush=True)
    Fv = stage2.final_order(F, T, s2)
    rank.write_submission(Fv, Fv.final_score, f'{{OUT}}/oof_stage2_{{v}}_s3.csv', mids)
    m = stage2.fit_model(T, cols)
    m.save_model(f'{{OUT}}/stage2_{{v}}_s3.txt')
    print(f'[s3:{{v}}] saved {{OUT}}/stage2_{{v}}_s3.txt', flush=True)
'''
open(f'{S}/s3_fwdpop.py', 'w').write(S3_SCRIPT)
run('stage2_fwd_pop', f'{S}/s3_fwdpop.py', tee=f'{OUT}/stage2_fwd_pop.txt')
for v in S3_VARIANTS:
    run(f'score_{v}_s3', f'{PROJ}/scripts/validation/score.py', f'{OUT}/oof_stage2_{v}_s3.csv', '--holdout', f'{DATA}/holdout',
        '--skip-official-check', '--boot', '1000', '--per-molecule', f'{OUT}/per_molecule_stage2_{v}_s3.csv',
        '--baseline', f'{OUT}/oof_stage2_frag_analog.csv', tee=f'{OUT}/score_stage2_{v}_s3_vs_frag_analog.txt')   # paired vs 3-seed stage 2
run('score_fwd_pop_vs_fwd', f'{PROJ}/scripts/validation/score.py', f'{OUT}/oof_stage2_frag_analog_fwd_pop_s3.csv', '--holdout',
    f'{DATA}/holdout', '--skip-official-check', '--boot', '1000', '--baseline', f'{OUT}/oof_stage2_frag_analog_fwd_s3.csv',
    tee=f'{OUT}/score_stage2_fwd_pop_vs_fwd_s3.txt')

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
for v in S3_VARIANTS:
    summary['stage2'][v + '_s3'] = {**_stats(f'{OUT}/per_molecule_stage2_{v}_s3.csv'),
                                    'paired_vs_stage2_frag_analog': _paired(f'{OUT}/score_stage2_{v}_s3_vs_frag_analog.txt')}
summary['stage2']['frag_analog_fwd_pop_s3']['paired_vs_fwd_s3'] = _paired(f'{OUT}/score_stage2_fwd_pop_vs_fwd_s3.txt')
json.dump(summary, open(f'{OUT}/holdout_summary.json', 'w'), indent=2)
print(json.dumps(summary, indent=2), flush=True)
if SAVE_FEATS:
    F.drop(columns=[c for c in ['smiles'] if c in F]).to_parquet(f'{OUT}/feats_holdout_pc_fp_oof.parquet', index=False)
shutil.rmtree(PROJ, ignore_errors=True)
log('done')
