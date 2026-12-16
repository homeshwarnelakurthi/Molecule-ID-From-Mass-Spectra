# Train the PeakFormer spectrum->fingerprint model on GPU on ALL training rows (holdout rows included; final-submission model, cannot be validated on the local holdout).
# ---- mode switches -------------------------------------------------------------------------------------------
DRY_RUN = False          # True: build data, time ~200 steps for a few configs, print projections, exit (no weights)
RESUME = True           # True: continue only from a ckpt.pt inside an attached 'fpnet2-full-s1' dataset (never the holdout run)
TRAIN_ARGS = ['--seed', '1', '--epochs', '28', '--dim', '384', '--layers', '6', '--bs', '512', '--cap', '8']   # full-run config
TRAIN_HOURS = 7.3       # training budget (fp_model2 time guard; capped by what is left of the session)
SESSION_HOURS = 8.6     # Kaggle GPU session limit is 9 h; keep margin for output upload
DRY_CONFIGS = [         # (dim, layers, bs) timed in DRY_RUN mode; first = current default
    (384, 6, 512),
    (384, 6, 1024),
    (256, 4, 512),
]
DRY_STEPS = 200
# ---------------------------------------------------------------------------------------------------------------
import glob, os, shutil, subprocess, sys, time
T0 = time.time()
def log(m): print(f'[{time.time()-T0:7.0f}s] {m}', flush=True)
def find(p):
    h = sorted(glob.glob(f'/kaggle/input/**/{p}', recursive=True), key=len)
    if not h: raise FileNotFoundError(p)
    return h[0]
try:
    import rdkit  # noqa
except ImportError:
    tag = f'cp{sys.version_info.major}{sys.version_info.minor}'
    subprocess.run([sys.executable, '-m', 'pip', 'install', '--no-deps', '--no-index', find(f'rdkit-2026.3.3-{tag}-*.whl')], check=True)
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
print(f'mode: DRY_RUN={DRY_RUN} RESUME={RESUME} TRAIN_ARGS={TRAIN_ARGS}', flush=True)
subprocess.run(['nvidia-smi'], check=False)
PROJ = '/kaggle/temp/proj' if os.path.isdir('/kaggle/temp') else '/tmp/proj'
os.makedirs(f'{PROJ}/scripts/baseline', exist_ok=True); os.makedirs(f'{PROJ}/data/work', exist_ok=True)
code = os.path.dirname(find('code/fp_model2.py'))
for f in glob.glob(f'{code}/*.py'): shutil.copy(f, f'{PROJ}/scripts/baseline/')
comp = os.path.dirname(next(p for p in sorted(glob.glob('/kaggle/input/**/train.parquet', recursive=True), key=len) if 'mass-spectra' in p.lower()))
os.symlink(f'{comp}/train.parquet', f'{PROJ}/data/train.parquet')
os.environ['CASMI_ROOT'] = PROJ
S = f'{PROJ}/scripts/baseline'
OUT = '/kaggle/working'
def run(*a, check=True):
    log('>> ' + ' '.join(a))
    r = subprocess.run([sys.executable, '-I', *a], check=check, env=os.environ.copy())
    if r.returncode: log(f'!! exit code {r.returncode}')
    return r.returncode
import torch; log(f'cuda {torch.cuda.is_available()} {torch.cuda.get_device_name(0) if torch.cuda.is_available() else ""}')
run(f'{S}/build_library.py', '--tag', 'full', '--workers', str(os.cpu_count() or 4))
log('library built')

if DRY_RUN:
    for d, L, bs in DRY_CONFIGS:
        run(f'{S}/fp_model2.py', 'train', '--tag', 'full', *TRAIN_ARGS, '--dim', str(d), '--layers', str(L),
            '--bs', str(bs), '--dry-run', str(DRY_STEPS), '--log-every', '50', '--max-hours', str(TRAIN_HOURS),
            '--out', f'/tmp/dry_{d}_{L}_{bs}', check=False)
    log('dry run done (no weights written)')
else:
    extra = []
    if RESUME:
        ck = sorted((p for p in glob.glob('/kaggle/input/**/ckpt.pt', recursive=True) if 'fpnet2-full-s1' in p), key=len)
        if ck:
            shutil.copy(ck[0], f'{OUT}/ckpt.pt')          # keep it in the output even if we die before the next save
            log(f'resuming from {ck[0]} (copied to {OUT}/ckpt.pt)')
            extra = ['--resume', f'{OUT}/ckpt.pt']
        else:
            log('RESUME: no ckpt.pt under /kaggle/input -> fresh start')
    hours = min(TRAIN_HOURS, SESSION_HOURS - (time.time() - T0) / 3600)
    run(f'{S}/fp_model2.py', 'train', '--tag', 'full', *TRAIN_ARGS, *extra, '--max-hours', f'{hours:.2f}',
        '--ckpt-minutes', '20', '--out', OUT)
log('done'); print(os.listdir(OUT))
