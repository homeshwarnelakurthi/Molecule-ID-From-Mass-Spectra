# E2ENS runtime probe (Kaggle CPU): the Engine-2 ensemble runner on all visible test molecules (format example, 400).
import glob, os, subprocess, sys, time
def find(p):
    h = sorted(glob.glob(f'/kaggle/input/**/{p}', recursive=True), key=len)
    if not h: raise FileNotFoundError(p)
    return h[0]
try:
    import rdkit  # noqa
except ImportError:
    tag = f'cp{sys.version_info.major}{sys.version_info.minor}'
    subprocess.run([sys.executable, '-m', 'pip', 'install', '--no-deps', '--no-index', find(f'rdkit-2026.3.3-{tag}-*.whl')], check=True)
comp = os.path.dirname(next(p for p in sorted(glob.glob('/kaggle/input/**/train.parquet', recursive=True), key=len) if 'mass-spectra' in p.lower()))
os.makedirs('/kaggle/working/eng', exist_ok=True)
t0 = time.time()
r = subprocess.run([sys.executable, os.path.join(E2CODE, 'e2_ens_runner.py'), f'{comp}/test.parquet', f'{comp}/train.parquet',
                    f'{comp}/sample_submission.csv', '/kaggle/working/eng/eng_lists.json'],
                   env={**os.environ, 'PYTHONHASHSEED': '0'}, cwd=E2CODE)
print('exit', r.returncode, f'wall {time.time()-t0:.0f}s', flush=True)
