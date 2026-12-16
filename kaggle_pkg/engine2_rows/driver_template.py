# Engine-2 training rows (Kaggle CPU). Code: scripts/engine2/build_rank_rows.py + e2_engine.py (embedded above).
SHARD, NSHARDS, N_QUERIES, BATCH, HOURS, TAG = __SHARD__, __NSHARDS__, __NQ__, __BATCH__, __HOURS__, '__TAG__'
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
train = next(p for p in sorted(glob.glob('/kaggle/input/**/train.parquet', recursive=True), key=len) if 'mass-spectra' in p.lower())
fps = [find('molset.pt')] if '__FP__' == 'molset' else [find('fpnet2.pt'), find('fpnet2_s1.pt'), find('fpnet2_s2.pt')]
os.makedirs('/kaggle/working/rows', exist_ok=True)
cmd = [sys.executable, os.path.join(E2CODE, 'build_rank_rows.py'), '--train', train, '--pool', os.path.dirname(find('e2pool/pool.parquet')),
       '--fp', *fps, '--code', os.path.dirname(find('code/fp_model2.py')), '--exclude-rows', find('casmi26-holdout/train_exclude_rows.npy'),
       '--holdout-structs', find('casmi26-holdout/holdout_structures.csv'), '--drop-holdout', '--n-queries', str(N_QUERIES), '--seed', '__SEED__',
       '--shard', str(SHARD), '--nshards', str(NSHARDS), '--batch', str(BATCH), '--cap', '__CAP__', '--hours', str(HOURS),
       '--out', f'/kaggle/working/rows/rows_{TAG}_s{SHARD}of{NSHARDS}.npz']
print(' '.join(cmd), flush=True)
r = subprocess.run(cmd, env={**os.environ, 'PYTHONHASHSEED': '0', **({'E2_FF': find('fragformer.pt')} if '__FF__' == '1' else {}),
                                    **({'E2_PC': os.path.dirname(find('external_rebuilt/pubchem_full/index.json')), 'E2_PC_K': '__PCK__'} if '__PCK__' != '0' else {})})
print('exit', r.returncode)
