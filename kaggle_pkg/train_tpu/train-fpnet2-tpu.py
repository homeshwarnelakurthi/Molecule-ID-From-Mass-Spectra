# Train the PeakFormer spectrum->fingerprint model on a Kaggle TPU (v5e-8) with PyTorch/XLA.
# Same data / architecture / output format as casmi26-train-fpnet2 (GPU); different seed (1) -> second ensemble member.
# Weights: /kaggle/working/fpnet2_tpu.pt = {'cfg','sd'} with PeakFormer keys -> fp_model2.load_model2 works on CPU.
# ---- mode switches -------------------------------------------------------------------------------------------
DRY_RUN = True           # True: build data, time ~200 steps for a few configs, print projections, exit
RESUME = True            # True: if a ckpt_tpu.pt is attached under /kaggle/input (previous run's output), continue it
TRAIN_ARGS = ['--epochs', '30', '--dim', '384', '--layers', '6', '--bs', '512', '--cap', '8', '--seed', '1',
              '--spmd', '0']                                  # full-run config (set from the dry run results)
TRAIN_HOURS = 7.3        # training budget (time guard; capped by what is left of the session)
SESSION_HOURS = 8.6      # Kaggle TPU session limit is 9 h; keep margin for output upload
DRY_CONFIGS = [          # (spmd, bs, lr) timed in DRY_RUN mode, each in its own process
    (0, 512, 5e-4),      # one chip, same batch as the GPU run
    (1, 512, 5e-4),      # 8 chips data parallel, same global batch (64/chip)
    (1, 2048, 1e-3),     # 8 chips, 256/chip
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
import importlib.metadata as _md  # noqa: E402


def _ver(p):
    try:
        return _md.version(p)
    except _md.PackageNotFoundError:
        return 'n/a'


print('versions: python ' + sys.version.split()[0] + ' ' + ' '.join(
    f'{p}={_ver(p)}' for p in ['numpy', 'pandas', 'pyarrow', 'scipy', 'torch', 'torch_xla', 'jax', 'jaxlib', 'flax',
                               'libtpu', 'libtpu-nightly', 'rdkit']), flush=True)
print(f'mode: DRY_RUN={DRY_RUN} RESUME={RESUME} TRAIN_ARGS={TRAIN_ARGS}', flush=True)
print(f'cpus {os.cpu_count()}; PJRT_DEVICE={os.environ.get("PJRT_DEVICE")} TPU_ACCELERATOR_TYPE='
      f'{os.environ.get("TPU_ACCELERATOR_TYPE")}', flush=True)
subprocess.run('free -g; ls /dev | grep -i -E "accel|vfio" | head', shell=True, check=False)
PROJ = '/kaggle/temp/proj' if os.path.isdir('/kaggle/temp') else '/tmp/proj'
os.makedirs(f'{PROJ}/scripts/baseline', exist_ok=True); os.makedirs(f'{PROJ}/data/work', exist_ok=True)
code = os.path.dirname(find('code/fp_model2_tpu.py'))
for f in glob.glob(f'{code}/*.py'): shutil.copy(f, f'{PROJ}/scripts/baseline/')
comp = os.path.dirname(next(p for p in sorted(glob.glob('/kaggle/input/**/train.parquet', recursive=True), key=len) if 'mass-spectra' in p.lower()))
os.symlink(f'{comp}/train.parquet', f'{PROJ}/data/train.parquet')
os.environ['CASMI_ROOT'] = PROJ
os.environ.setdefault('PJRT_DEVICE', 'TPU')
S = f'{PROJ}/scripts/baseline'
OUT = '/kaggle/working'
def run(*a, check=True):
    log('>> ' + ' '.join(a))
    r = subprocess.run([sys.executable, '-I', *a], check=check, env=os.environ.copy())
    if r.returncode: log(f'!! exit code {r.returncode}')
    return r.returncode
run(f'{S}/build_library.py', '--tag', 'holdout', '--exclude', find('train_exclude_rows.npy'), '--workers', str(min(os.cpu_count() or 4, 32)))
log('library built')

if DRY_RUN:
    for spmd, bs, lr in DRY_CONFIGS:
        run(f'{S}/fp_model2_tpu.py', 'train', '--tag', 'holdout', *TRAIN_ARGS, '--spmd', str(spmd), '--bs', str(bs),
            '--lr', str(lr), '--dry-run', str(DRY_STEPS), '--log-every', '50', '--max-hours', str(TRAIN_HOURS),
            '--out', f'/tmp/dry_{spmd}_{bs}', check=False)
    log('dry run done (no weights written to /kaggle/working)')
else:
    extra = []
    if RESUME:
        ck = sorted((p for p in glob.glob('/kaggle/input/**/ckpt_tpu.pt', recursive=True)), key=len)
        if ck:
            shutil.copy(ck[0], f'{OUT}/ckpt_tpu.pt')
            log(f'resuming from {ck[0]} (copied to {OUT}/ckpt_tpu.pt)')
            extra = ['--resume', f'{OUT}/ckpt_tpu.pt']
        else:
            log('RESUME: no ckpt_tpu.pt under /kaggle/input -> fresh start')
    hours = min(TRAIN_HOURS, SESSION_HOURS - (time.time() - T0) / 3600)
    run(f'{S}/fp_model2_tpu.py', 'train', '--tag', 'holdout', *TRAIN_ARGS, *extra, '--max-hours', f'{hours:.2f}',
        '--ckpt-minutes', '20', '--out', OUT)
log('done'); print(os.listdir(OUT))
