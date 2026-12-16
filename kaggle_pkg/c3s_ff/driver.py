# M5 class-3 promotion scorer: FragFormer + MetFrag-lite evidence for holdout DB top-25 and generated-pool candidates (Kaggle CPU).
# Code: scripts/class3/c3_ffscore.py + scripts/features/frag.py + fragformer_data.py (embedded above). Built by kaggle_pkg/c3s_ff/make_kernel.py.
import glob, os, subprocess, sys
def find(p):
    h = sorted(glob.glob(f'/kaggle/input/**/{p}', recursive=True), key=len)
    if not h: raise FileNotFoundError(p)
    return h[0]
try:
    import rdkit  # noqa
except ImportError:
    tag = f'cp{sys.version_info.major}{sys.version_info.minor}'
    subprocess.run([sys.executable, '-m', 'pip', 'install', '--no-deps', '--no-index', find(f'rdkit-2026.3.3-{tag}-*.whl')], check=True)
cmd = [sys.executable, os.path.join(E2CODE, 'c3_ffscore.py'), '--test', find('casmi26-holdout/test.parquet'),
       '--cands', find('c3s_cands.parquet'), '--ff', find('fragformer.pt'), '--out', '/kaggle/working/c3s_ff.parquet',
       '--workers', str(os.cpu_count() or 4), '--holdout-fix', '--max-spec', '6']
print(' '.join(cmd), flush=True)
r = subprocess.run(cmd, env={**os.environ, 'PYTHONHASHSEED': '0'}, cwd=E2CODE)
print('exit', r.returncode)
print('C3S FF DONE' if r.returncode == 0 and os.path.exists('/kaggle/working/c3s_ff.parquet') else 'C3S FF FAILED', flush=True)
