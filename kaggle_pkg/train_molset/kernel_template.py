# M2 MolSet-FP: one fingerprint from all spectra of a molecule (fpnet2 encoder + cross-spectrum attention).
# Holdout structures excluded exactly as for fpnet2; encoder initialised from fpnet2.pt (seed 0).
# ---- mode switches -------------------------------------------------------------------------------------------
DRY_RUN = __DRY_RUN__          # True: build data, step-0 baseline, ~300 timed steps, projections; no weights
RESUME = True                  # continue from ckpt.pt of a previous casmi26-train-molset run attached as input
TRAIN_ARGS = ['--epochs', '30', '--bs', '128', '--lr', '1e-4']
TRAIN_HOURS = 7.3
SESSION_HOURS = 8.6
DRY_STEPS = 300
# ---------------------------------------------------------------------------------------------------------------
import base64, glob, os, shutil, subprocess, sys, time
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
print(f'mode: DRY_RUN={DRY_RUN} RESUME={RESUME} TRAIN_ARGS={TRAIN_ARGS}', flush=True)
subprocess.run(['nvidia-smi'], check=False)
PROJ = '/kaggle/temp/proj' if os.path.isdir('/kaggle/temp') else '/tmp/proj'
os.makedirs(f'{PROJ}/scripts/baseline', exist_ok=True); os.makedirs(f'{PROJ}/data/work', exist_ok=True)
code = os.path.dirname(find('code/fp_model2.py'))
for f in glob.glob(f'{code}/*.py'): shutil.copy(f, f'{PROJ}/scripts/baseline/')
open(f'{PROJ}/scripts/baseline/fp_molset.py', 'wb').write(base64.b64decode('__MOLSET_B64__'))
comp = os.path.dirname(next(p for p in sorted(glob.glob('/kaggle/input/**/train.parquet', recursive=True), key=len) if 'mass-spectra' in p.lower()))
os.symlink(f'{comp}/train.parquet', f'{PROJ}/data/train.parquet')
os.environ['CASMI_ROOT'] = PROJ
S = f'{PROJ}/scripts/baseline'
OUT = '/kaggle/working'
INIT = sorted(glob.glob('/kaggle/input/**/casmi26-train-fpnet2/**/fpnet2.pt', recursive=True)
              + glob.glob('/kaggle/input/**/casmi26-train-fpnet2/fpnet2.pt', recursive=True), key=len)
assert INIT, 'fpnet2.pt (kernel casmi26-train-fpnet2) not attached'
INIT = INIT[0]; log(f'init weights {INIT}')
def run(*a, check=True):
    log('>> ' + ' '.join(a))
    r = subprocess.run([sys.executable, '-I', *a], check=check, env=os.environ.copy())
    if r.returncode: log(f'!! exit code {r.returncode}')
    return r.returncode
import torch; log(f'cuda {torch.cuda.is_available()} {torch.cuda.get_device_name(0) if torch.cuda.is_available() else ""}')
run(f'{S}/build_library.py', '--tag', 'holdout', '--exclude', find('train_exclude_rows.npy'), '--workers', str(os.cpu_count() or 4))
log('library built')
if DRY_RUN:
    run(f'{S}/fp_molset.py', 'train', '--tag', 'holdout', '--init', INIT, *TRAIN_ARGS, '--dry-run', str(DRY_STEPS),
        '--log-every', '50', '--max-hours', str(TRAIN_HOURS), '--out', '/tmp/dry', check=False)
    log('dry run done (no weights written)')
else:
    extra = []
    if RESUME:
        ck = sorted((p for p in glob.glob('/kaggle/input/**/ckpt.pt', recursive=True) if 'molset' in p), key=len)
        if ck:
            shutil.copy(ck[0], f'{OUT}/ckpt.pt')
            log(f'resuming from {ck[0]}'); extra = ['--resume', f'{OUT}/ckpt.pt']
        else:
            log('RESUME: no molset ckpt.pt attached -> fresh start from fpnet2 init')
    hours = min(TRAIN_HOURS, SESSION_HOURS - (time.time() - T0) / 3600)
    run(f'{S}/fp_molset.py', 'train', '--tag', 'holdout', '--init', INIT, *TRAIN_ARGS, *extra, '--max-hours', f'{hours:.2f}',
        '--ckpt-minutes', '20', '--out', OUT)
log('done'); print(os.listdir(OUT))
