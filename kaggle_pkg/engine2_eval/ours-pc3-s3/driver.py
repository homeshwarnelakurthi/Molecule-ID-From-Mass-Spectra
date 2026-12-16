# Engine-2 holdout comparison (Kaggle CPU). Code: scripts/engine2/eval_holdout.py (+ e2_engine.py; orig = public casmi_engine.py).
MODE, LIMIT = 'ours', 0
EXTRA = ['--dump-top', '25', '--shard', '3/4', '--classes', '1,2,3']   # opt-in eval_holdout.py args (E2_DUMP / E2_SHARD in make_kernels.py)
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
comp = os.path.dirname(next(p for p in sorted(glob.glob('/kaggle/input/**/train.parquet', recursive=True), key=len) if 'mass-spectra' in p.lower()))
hold = os.path.dirname(find('casmi26-holdout/solution_meta.csv'))
cmd = [sys.executable, os.path.join(E2CODE, 'eval_holdout.py'), '--mode', MODE, '--holdout', hold, '--train', f'{comp}/train.parquet',
       '--sample', f'{comp}/sample_submission.csv', '--limit', str(LIMIT), '--out', '/kaggle/working/eval', *EXTRA]
if MODE == 'ours':
    rows, seen = [], set()
    for p in sorted(glob.glob('/kaggle/input/**/rows/rows_*.npz', recursive=True), key=len):
        if os.path.basename(p) not in seen: seen.add(os.path.basename(p)); rows.append(p)
    cmd += ['--pool', os.path.dirname(find('e2pool/pool.parquet')), '--rows', *rows,
            '--fp', *([find('molset.pt')] if 'fpnet2' == 'molset' else [find('fpnet2.pt'), find('fpnet2_s1.pt'), find('fpnet2_s2.pt')]), '--code', os.path.dirname(find('code/fp_model2.py'))]
else:
    fps = sorted(p for p in glob.glob('/kaggle/input/**/fp_*.pt', recursive=True) if 'casmi26-fp-models-v2' in p)
    cmd += ['--fp', *fps, '--orig-pv-rows', find('rank_train.npz'), '--orig-ours-rows', find('sim_rank_rows_nofp.npz')]
print(' '.join(cmd), flush=True)
r = subprocess.run(cmd, env={**os.environ, 'PYTHONHASHSEED': '0', **({'E2_FF': find('fragformer.pt')} if '0' == '1' else {}),
                                    **({'E2_PC': os.path.dirname(find('external_rebuilt/pubchem_full/index.json')), 'E2_PC_K': '100', 'E2_PC_DUMP': '0'} if '100' != '0' else {})}, cwd=E2CODE)
print('exit', r.returncode)
