# v12 configuration with the full-data fpnet2 seeds 0/1 (kaggle_pkg/train_full_s0, train_full_s1) in place of the
# holdout-excluded fpnet2 / fpnet2_s1. Rankers and stage 2 are unchanged (fitted on held-out fpnet2 features).
# CASMI 2026 baseline + stage-2 re-ranker — library search + rebuilt PubChem(full)/COCONUT/LOTUS candidates + spectrum->fingerprint model + LambdaRank.
# All learned artefacts come from code in the attached dataset (homeshwarrao/casmi26-baseline-artifacts/code).
# ---- parameters (must match the holdout-eval run the ranker.txt was fitted on) ----
MODEL_FILE = 'fpnet2.pt,fpnet2_s1.pt'     # 'fpnet.pt' (type 1) / 'fpnet2.pt' (type 2, PeakFormer), both in the artifacts dataset;
                             # comma-separated list = ensemble (per-bit probabilities averaged with MODEL_WEIGHTS)
MODEL_TYPE = '2,2'             # per model, comma-separated
MODEL_WEIGHTS = ''           # '' = equal weights
RANKER_FILE = 'ranker_pf2.txt'   # first-stage LambdaRank fitted in casmi26-holdout-eval v3 on fpnet2 features ('ranker.txt' = v5)
MAX_PUBCHEM = 4000
PPM = 5.0
PREFILTER = 'fp'
MAX_WINDOW = 40000
FP_WORKERS = 4
# stage-2 re-ranker (stage2.py): fragment-explanation (+ analog) features on the first-stage top-K, scored by a second
# LambdaRank fitted in homeshwarrao/casmi26-holdout-eval on the same first-stage features. None = first stage only.
STAGE2_MODEL = 'stage2_frag_analog_fwd_pop_pf2.txt'   # artifacts dataset; fitted on fpnet2 first-stage OOF ('stage2_frag_analog.txt' = v5)
STAGE2_K = 300
STAGE2_WORKERS = 4
GEN_TIER = True               # v12: evidence-gated class-3 insertion (gen_tier2.py SAFE: lib-seed mcos >= 0.8, 1 step)
EXT_LIB = False              # v9: external MassBank/GNPS rank-1 rule (ext_lib.py; homeshwarrao/casmi26-ext-library output)
POP = True                   # v11: PubChem popularity prior feature in stage 2 (homeshwarrao/casmi26-pubchem-pop output)
FWD = True                   # v10: ICEBERG + GLACIER (MassSpecGym ckpts) forward-model stage-2 features (GPU)
FWD_TOPK = 60
GEN_MODEL = 'fpnet.pt'       # type-1 FP model the generated-candidate score weights were fitted on
# -----------------------------------------------------------------------------------
import glob
import os
import shutil
import subprocess
import sys
import time

T0 = time.time()


def log(msg):
    print(f'[{time.time() - T0:7.0f}s] {msg}', flush=True)


def find(pattern):
    hits = sorted(glob.glob(f'/kaggle/input/**/{pattern}', recursive=True), key=len)
    if not hits:
        raise FileNotFoundError(pattern)
    return hits[0]


# --- RDKit (not in the Kaggle image): install the pinned wheel offline ---
try:
    import rdkit  # noqa: F401
except ImportError:
    tag = f'cp{sys.version_info.major}{sys.version_info.minor}'
    whl = find(f'rdkit-2026.3.3-{tag}-*.whl')
    subprocess.run([sys.executable, '-m', 'pip', 'install', '--no-deps', '--no-index', whl], check=True)
log('rdkit ready')

# --- record the runtime versions (Kaggle image != requirements.txt; needed for the reproducibility record) ---
import importlib.metadata as _md  # noqa: E402


def _ver(p):
    try:
        return _md.version(p)
    except _md.PackageNotFoundError:
        return 'n/a'


print('versions: python ' + sys.version.split()[0] + ' ' + ' '.join(
    f'{p}={_ver(p)}' for p in ['numpy', 'pandas', 'pyarrow', 'scipy', 'scikit-learn', 'torch', 'lightgbm', 'rdkit']),
    flush=True)

# --- project layout under /kaggle/working/proj ---
PROJ = '/kaggle/working/proj'
DATA = f'{PROJ}/data'
for d in ['scripts/baseline', 'data/work/full']:
    os.makedirs(f'{PROJ}/{d}', exist_ok=True)
code_dir = os.path.dirname(find('code/run_pipeline.py'))     # artifacts dataset: code/*.py
for f in glob.glob(f'{code_dir}/*.py'):
    shutil.copy(f, f'{PROJ}/scripts/baseline/')
MODEL_SRC = {'fpnet2.pt': 'casmi26-train-fpnet2-full-s0/fpnet2.pt',      # full-data fpnet2 (holdout rows included), seed 0
             'fpnet2_s1.pt': 'casmi26-train-fpnet2-full-s1/fpnet2.pt'}   # full-data fpnet2, seed 1
for _m in MODEL_FILE.split(','):
    _src = find(MODEL_SRC.get(_m, _m))
    log(f'model {_m} <- {_src}')
    shutil.copy(_src, f'{DATA}/work/full/{_m}')
shutil.copy(find(RANKER_FILE), f'{DATA}/work/full/ranker.txt')
if STAGE2_MODEL:
    shutil.copy(find(STAGE2_MODEL), f'{DATA}/work/full/{STAGE2_MODEL}')
if GEN_TIER and not os.path.exists(f'{DATA}/work/full/{GEN_MODEL}'):
    shutil.copy(find(GEN_MODEL), f'{DATA}/work/full/{GEN_MODEL}')

comp = os.path.dirname(next(p for p in sorted(glob.glob('/kaggle/input/**/train.parquet', recursive=True), key=len)
                            if 'casmi26' in p.lower() and 'mass-spectra' in p.lower()))
os.symlink(f'{comp}/train.parquet', f'{DATA}/train.parquet')
os.symlink(f'{comp}/test.parquet', f'{DATA}/test.parquet')
# rebuilt candidate tables = output of the homeshwarrao/casmi26-data-build notebook (kernel_sources):
#   external_rebuilt/{coconut/coconut.parquet, lotus/lotus.parquet, pubchem_full/{index.json, part_*.parquet}}
rebuilt = os.path.dirname(os.path.dirname(find('external_rebuilt/pubchem_full/index.json')))
os.symlink(rebuilt, f'{DATA}/external_rebuilt')
for f in ['coconut/coconut.parquet', 'lotus/lotus.parquet', 'pubchem_full/index.json']:
    assert os.path.exists(f'{DATA}/external_rebuilt/{f}'), f
log(f'inputs linked: comp={comp} code={code_dir} rebuilt={rebuilt}')

os.environ['CASMI_ROOT'] = PROJ
S = f'{PROJ}/scripts/baseline'


def run(*args):
    log('>> ' + ' '.join(args))
    subprocess.run([sys.executable, '-I', *args], check=True, env=os.environ.copy())


ncpu = str(os.cpu_count() or 4)
run(f'{S}/build_library.py', '--tag', 'full', '--workers', ncpu)
run(f'{S}/build_candidates.py', '--tag', 'full', '--sources', 'rebuilt', '--workers', ncpu)
run(f'{S}/run_pipeline.py', '--tag', 'full', '--queries', f'{DATA}/test.parquet', '--ranker-tag', 'full',
    '--out', '/kaggle/working/submission.csv', '--pubchem-src', 'full', '--ppm', str(PPM), '--prefilter', PREFILTER,
    '--max-pubchem', str(MAX_PUBCHEM), '--max-window', str(MAX_WINDOW), '--fp-workers', str(FP_WORKERS),
    '--model', MODEL_FILE, '--model-type', str(MODEL_TYPE), '--model-weights', MODEL_WEIGHTS,
    *(['--stage2', STAGE2_MODEL, '--stage2-k', str(STAGE2_K), '--stage2-workers', str(STAGE2_WORKERS)]
      if STAGE2_MODEL else []),
    *(['--gen-tier', '--gen-tier-module', 'gen_tier2', '--gen-model', GEN_MODEL] if GEN_TIER else []),
    *(['--ext-lib', os.path.dirname(find('extlib/ext_meta.parquet'))] if EXT_LIB else []),
    *(['--fwd-pkg', os.path.dirname(find('fwd_predict.py')), '--fwd-topk', str(FWD_TOPK),
       '--fwd-site', '/kaggle/temp/fwd_site' if os.path.isdir('/kaggle/temp') else '/tmp/fwd_site',
       '--fwd-src', f'{DATA}/train.parquet', f'{DATA}/external_rebuilt/coconut/coconut.parquet',
       f'{DATA}/external_rebuilt/lotus/lotus.parquet', f'{DATA}/external_rebuilt/pubchem_full'] if FWD else []),
    *(['--pop-table', find('pubchem_pop.parquet')] if POP else []))      # real test: no --stage2-holdout-fix (spectra already electron-corrected)

import pandas as pd  # noqa: E402

sub = pd.read_csv('/kaggle/working/submission.csv')
test_ids = pd.read_parquet(f'{DATA}/test.parquet', columns=['molecule_id']).molecule_id.unique()
assert set(sub.molecule_id) == set(test_ids) and sub.molecule_id.is_unique and sub.smiles.notna().all()
assert (sub.smiles.str.count(';') + 1).max() <= 25
shutil.rmtree(PROJ, ignore_errors=True)          # keep only submission.csv in the output
log(f'submission ok: {len(sub)} molecules')
