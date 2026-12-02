# Ablation B: PeakFormer trained with BCE + candidate-contrastive retrieval CE (fp_model3.py) -- identical architecture, data,
# split, seed, schedule and steps as train_gpu (seed 0, 30 epochs, dim 384, 6 layers, bs 512, cap 8).  After training the
# new weights and the BCE-only baseline (fpnet2.pt) are evaluated on the honest holdout by the same ret_eval.py code path.
SMOKE = False            # True: tiny end-to-end check (few steps, 60 molecules)
TRAIN_ARGS = ['--seed', '0', '--epochs', '30', '--dim', '384', '--layers', '6', '--bs', '512', '--cap', '8']
TRAIN_HOURS = 7.2
SESSION_HOURS = 8.6
if SMOKE:
    TRAIN_ARGS = ['--seed', '0', '--epochs', '2', '--epoch-steps', '30', '--dim', '384', '--layers', '6', '--bs', '512',
                  '--cap', '8', '--limit', '40000', '--log-every', '10']
    TRAIN_HOURS = 0.3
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
import importlib.metadata as _md
def _ver(p):
    try: return _md.version(p)
    except _md.PackageNotFoundError: return 'n/a'
print('versions: python ' + sys.version.split()[0] + ' ' + ' '.join(
    f'{p}={_ver(p)}' for p in ['numpy', 'pandas', 'pyarrow', 'scipy', 'scikit-learn', 'torch', 'rdkit']), flush=True)
print(f'mode: SMOKE={SMOKE} TRAIN_ARGS={TRAIN_ARGS}', flush=True)
subprocess.run(['nvidia-smi'], check=False)
PROJ = '/kaggle/temp/proj' if os.path.isdir('/kaggle/temp') else '/tmp/proj'
S = f'{PROJ}/scripts/baseline'; DATA = f'{PROJ}/data'; OUT = '/kaggle/working'
os.makedirs(S, exist_ok=True); os.makedirs(f'{DATA}/holdout', exist_ok=True); os.makedirs(f'{DATA}/work', exist_ok=True)
for f in glob.glob(os.path.dirname(find('code/fp_model2.py')) + '/*.py'): shutil.copy(f, S)
shutil.copy(find('fp_model3.py'), S); shutil.copy(find('ret_eval.py'), S)
comp = os.path.dirname(next(p for p in sorted(glob.glob('/kaggle/input/**/train.parquet', recursive=True), key=len) if 'mass-spectra' in p.lower()))
os.symlink(f'{comp}/train.parquet', f'{DATA}/train.parquet')
hold = os.path.dirname(find('solution_meta.csv'))
for f in glob.glob(f'{hold}/*'): os.symlink(f, f'{DATA}/holdout/{os.path.basename(f)}')
os.symlink(os.path.dirname(os.path.dirname(find('external_rebuilt/pubchem_full/index.json'))), f'{DATA}/external_rebuilt')
os.environ['CASMI_ROOT'] = PROJ
def run(*a):
    log('>> ' + ' '.join(a))
    r = subprocess.run([sys.executable, '-I', *a], env=os.environ.copy())
    log(f'exit {r.returncode}')
    return r.returncode
import torch; log(f'cuda {torch.cuda.is_available()} {torch.cuda.get_device_name(0) if torch.cuda.is_available() else ""}')
assert run(f'{S}/build_library.py', '--tag', 'holdout', '--exclude', f'{DATA}/holdout/train_exclude_rows.npy',
           '--workers', str(os.cpu_count() or 4)) == 0
hours = min(TRAIN_HOURS, SESSION_HOURS - 0.6 - (time.time() - T0) / 3600)   # keep ~35 min for the holdout evaluation
rc = run(f'{S}/fp_model3.py', 'train', '--tag', 'holdout', *TRAIN_ARGS, '--max-hours', f'{hours:.2f}', '--ckpt-minutes', '20', '--out', OUT)
t_train = time.time() - T0
log(f'training exit {rc}, wall {t_train / 3600:.2f} h; files {os.listdir(OUT)}')
models = f"base={find('fpnet2.pt')},ret={OUT}/fpnet3_ret.pt,ret_last={OUT}/fpnet3_ret_last.pt,ret_tani={OUT}/fpnet3_ret_tani.pt"
ev = f'{OUT}/eval'
run(f'{S}/ret_eval.py', '--models', models.replace('base=', 'fpnet2=').replace('ret=', 'fpnet3_ret=').replace('ret_last=', 'fpnet3_last=').replace('ret_tani=', 'fpnet3_tani='),
    '--ref', 'fpnet2', '--out', ev, '--workers', str(os.cpu_count() or 4), *(['--limit-mols', '60'] if SMOKE else []))
open(f'{OUT}/wall_time.txt', 'w').write(f'training wall {t_train / 3600:.3f} h (incl. ~3 min data build); total {(time.time() - T0) / 3600:.3f} h\n')
log('done'); print(os.listdir(OUT))
