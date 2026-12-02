# Engine-2 pool build (Kaggle CPU, internet ON). Code: scripts/engine2/build_pool.py (embedded above).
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
train = next(p for p in sorted(glob.glob('/kaggle/input/**/train.parquet', recursive=True), key=len) if 'mass-spectra' in p.lower())
raw = '/kaggle/temp/raw' if os.path.isdir('/kaggle/temp') else '/tmp/raw'
r = subprocess.run([sys.executable, '-I', os.path.join(E2CODE, 'build_pool.py'), '--coconut', find('coconut/coconut.parquet'),
                    '--lotus', find('lotus/lotus.parquet'), '--train', train, '--raw', raw, '--out', '/kaggle/working/e2pool',
                    '--workers', str(os.cpu_count() or 4)])
print('exit', r.returncode)
for p in sorted(glob.glob('/kaggle/working/e2pool/*')): print(p, os.path.getsize(p))
