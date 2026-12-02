# Holdout retrieval evaluation of the BASELINE (BCE-only) models, CPU kernel, internet off.  Same code path (ret_eval.py)
# as the end of the retrieval-loss training kernel.  SMOKE=True: 60 molecules only.
SMOKE = False
MODELS = 'fpnet2=fpnet2.pt,fpnet2_s1=fpnet2_s1.pt,fpnet2_s2=fpnet2_s2.pt'
ENS = 'base3=fpnet2+fpnet2_s1+fpnet2_s2'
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
PROJ = '/kaggle/temp/proj' if os.path.isdir('/kaggle/temp') else '/tmp/proj'
S = f'{PROJ}/scripts/baseline'; DATA = f'{PROJ}/data'
os.makedirs(S, exist_ok=True); os.makedirs(f'{DATA}/holdout', exist_ok=True); os.makedirs(f'{DATA}/work', exist_ok=True)
for f in glob.glob(os.path.dirname(find('code/fp_model2.py')) + '/*.py'): shutil.copy(f, S)
shutil.copy(find('fp_model3.py'), S); shutil.copy(find('ret_eval.py'), S)
hold = os.path.dirname(find('solution_meta.csv'))
for f in glob.glob(f'{hold}/*'): os.symlink(f, f'{DATA}/holdout/{os.path.basename(f)}')
os.symlink(os.path.dirname(os.path.dirname(find('external_rebuilt/pubchem_full/index.json'))), f'{DATA}/external_rebuilt')
mods = ','.join(f"{s.split('=')[0]}={find(s.split('=')[1])}" for s in MODELS.split(','))
os.environ['CASMI_ROOT'] = PROJ
cmd = [sys.executable, '-I', f'{S}/ret_eval.py', '--models', mods, '--ens', ENS, '--ref', 'fpnet2', '--out', '/kaggle/working',
       '--workers', str(os.cpu_count() or 4)] + (['--limit-mols', '60'] if SMOKE else [])
log(' '.join(cmd)); r = subprocess.run(cmd); log(f'exit {r.returncode}')
