# CASMI 2026: MetFrag-lite fragment-explanation features for the holdout top-K candidates (Kaggle CPU, internet OFF).
# Inputs: homeshwarrao/casmi26-frag-code (frag.py + holdout_top300.parquet = top-300 candidates per holdout molecule by
#         OOF model_score: molecule_id, cand_id, ik14, smiles, model_score, orig_rank),
#         homeshwarrao/casmi26-holdout (test.parquet pseudo-test spectra), metric/rdkit-2026-3-3-wheel.
# Output: /kaggle/working/frag_holdout_top300.parquet  (input columns minus smiles + frag.FEATURE_NAMES)
TOPK = 300
WORKERS = 4
import glob
import os
import shutil
import subprocess
import sys
import time

T0 = time.time()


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

# copy frag.py next to us so spawned workers can import it
work = '/kaggle/working/code'
os.makedirs(work, exist_ok=True)
shutil.copy(find('frag.py'), work)
sys.path.insert(0, work)
import pandas as pd  # noqa: E402
import frag  # noqa: E402

if __name__ == '__main__':
    print('cpus', os.cpu_count(), flush=True)
    C = pd.read_parquet(find('holdout_top300.parquet'))
    C = C[C.orig_rank <= TOPK].reset_index(drop=True)
    T = pd.read_parquet(find('test.parquet'))
    spec = frag.build_spec(T, True, C.molecule_id.unique())   # holdout rows still carry the enveda electron offset
    print(f'{len(C)} candidates, {C.molecule_id.nunique()} molecules', flush=True)
    F = frag.compute(C, spec, WORKERS)
    out = pd.concat([C.drop(columns=['smiles']), F], axis=1)
    out.to_parquet(f'/kaggle/working/frag_holdout_top{TOPK}.parquet', index=False)
    shutil.rmtree(work, ignore_errors=True)
    print(f'done {out.shape} in {time.time() - T0:.0f}s', flush=True)
