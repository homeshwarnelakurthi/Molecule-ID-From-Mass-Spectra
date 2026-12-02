# CASMI 2026 PROBE: library-match-only ranking (class-1 share probe). Same pipeline as baseline v2, ranking rule 'lib'.
# All learned artefacts come from code in the attached dataset (homeshwarrao/casmi26-baseline-artifacts/code).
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

# --- project layout under /kaggle/working/proj ---
PROJ = '/kaggle/working/proj'
DATA = f'{PROJ}/data'
for d in ['scripts/baseline', 'data/external/coconut', 'data/external/lotus', 'data/external/pubchem', 'data/work/full']:
    os.makedirs(f'{PROJ}/{d}', exist_ok=True)
code_dir = os.path.dirname(find('run_pipeline.py'))          # artifacts dataset: code/*.py
for f in glob.glob(f'{code_dir}/*.py'):
    shutil.copy(f, f'{PROJ}/scripts/baseline/')
shutil.copy(find('fpnet.pt'), f'{DATA}/work/full/fpnet.pt')
shutil.copy(find('ranker.txt'), f'{DATA}/work/full/ranker.txt')

comp = os.path.dirname(next(p for p in sorted(glob.glob('/kaggle/input/**/train.parquet', recursive=True), key=len)
                            if 'casmi26' in p.lower() and 'mass-spectra' in p.lower()))
os.symlink(f'{comp}/train.parquet', f'{DATA}/train.parquet')
os.symlink(f'{comp}/test.parquet', f'{DATA}/test.parquet')
os.symlink(find('coconut/coconut_pure_shard_01.parquet'), f'{DATA}/external/coconut/coconut_pure_shard_01.parquet')
os.symlink(find('candidates_lotus.parquet'), f'{DATA}/external/lotus/candidates_lotus.parquet')
for f in sorted(glob.glob('/kaggle/input/**/pubchem/pubchem_pure_shard_*.parquet', recursive=True)):
    os.symlink(f, f'{DATA}/external/pubchem/{os.path.basename(f)}')
log(f'inputs linked: comp={comp} code={code_dir}')

os.environ['CASMI_ROOT'] = PROJ
S = f'{PROJ}/scripts/baseline'


def run(*args):
    log('>> ' + ' '.join(args))
    subprocess.run([sys.executable, '-I', *args], check=True, env=os.environ.copy())


ncpu = str(os.cpu_count() or 4)
run(f'{S}/build_library.py', '--tag', 'full', '--workers', ncpu)
run(f'{S}/build_candidates.py', '--tag', 'full', '--workers', ncpu)
run(f'{S}/build_pubchem_ext.py')
run(f'{S}/run_pipeline.py', '--tag', 'full', '--queries', f'{DATA}/test.parquet', '--ranker-tag', 'full',
    '--out', '/kaggle/working/submission.csv', '--rule', 'lib')

import pandas as pd  # noqa: E402

sub = pd.read_csv('/kaggle/working/submission.csv')
test_ids = pd.read_parquet(f'{DATA}/test.parquet', columns=['molecule_id']).molecule_id.unique()
assert set(sub.molecule_id) == set(test_ids) and sub.molecule_id.is_unique and sub.smiles.notna().all()
assert (sub.smiles.str.count(';') + 1).max() <= 25
shutil.rmtree(PROJ, ignore_errors=True)          # keep only submission.csv in the output
log(f'submission ok: {len(sub)} molecules')
