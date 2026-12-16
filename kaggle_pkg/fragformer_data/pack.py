"""Pack the M1 FragFormer data kernels (Kaggle CPU, private): shards s0..s2 (training groups) and ho (holdout groups).
Code (scripts/features/frag.py + fragformer_data.py) is embedded base64 so each kernel is self-contained.
Usage: python pack.py [--tiny]   (tiny = 200 groups per shard / 20 holdout molecules, to verify the pipeline first)
"""
import base64, json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))
TINY = '--tiny' in sys.argv
MODS = {n: base64.b64encode(open(os.path.join(ROOT, 'scripts', 'features', n), 'rb').read()).decode()
        for n in ('frag.py', 'fragformer_data.py')}

BODY = r'''
import base64 as _b64, glob, json, os, subprocess, sys, time
T0 = time.time()
def log(m): print(f'[{time.time()-T0:7.0f}s] {m}', flush=True)
CODE = '/kaggle/working/ffcode'; os.makedirs(CODE, exist_ok=True)
for _n, _s in _MODS.items():
    open(os.path.join(CODE, _n), 'wb').write(_b64.b64decode(_s))
sys.path.insert(0, CODE)


def find(pat, must=None):
    h = sorted((p for p in glob.glob('/kaggle/input/**/' + pat, recursive=True) if (must is None or must in p)), key=len)
    if not h:
        raise FileNotFoundError(pat + ' ' + str(must))
    return h[0]


try:
    import rdkit  # noqa
except ImportError:
    tag = f'cp{sys.version_info.major}{sys.version_info.minor}'
    subprocess.run([sys.executable, '-m', 'pip', 'install', '--no-deps', '--no-index',
                    find(f'rdkit-2026.3.3-{tag}-*.whl')], check=True)

if __name__ == '__main__':
    import fragformer_data as D
    OUT = '/kaggle/working/out'
    workers = os.cpu_count() or 4
    deadline = T0 + DEADLINE_H * 3600
    log(f'mode {MODE} shard {SHARD}/{N_SHARDS} groups/shard {GROUPS} workers {workers} tiny {TINY}')
    if MODE == 'train':
        st = D.run_train(find('train.parquet', 'mass-spectra'), find('train_exclude_rows.npy'),
                         find('exclude_ik14_full.txt'), find('coconut.parquet', 'data-build'),
                         find('lotus.parquet', 'data-build'), os.path.dirname(find('part_000.parquet', 'data-build')),
                         OUT, SHARD, N_SHARDS, GROUPS, workers, deadline, log, chunk=1000 if not TINY else 50)
    else:
        test = find('test.parquet', 'casmi26-holdout')
        top = find('holdout_top300.parquet')
        if TINY:
            import pandas as pd
            T = pd.read_parquet(test); keep = T.molecule_id.drop_duplicates().head(20)
            T[T.molecule_id.isin(keep)].to_parquet('/kaggle/working/ho_test_tiny.parquet'); test = '/kaggle/working/ho_test_tiny.parquet'
        st = D.run_holdout(test, top, find('solution_meta.csv', 'casmi26-holdout'), find('solution.csv', 'casmi26-holdout'),
                           OUT, 100, workers, deadline, log)
    st['elapsed_h'] = (time.time() - T0) / 3600
    st['format'] = {'match_names': D.MATCH_NAMES, 'adducts': D.ADDUCT_LIST, 'src': D.SRC}
    json.dump(st, open('/kaggle/working/summary.json', 'w'), indent=1)
    log('summary ' + json.dumps({k: v for k, v in st.items() if k != 'format'}))
    import shutil; shutil.rmtree(CODE, ignore_errors=True)
'''

KERNELS = [('s0', 'train', 0), ('s1', 'train', 1), ('s2', 'train', 2), ('ho', 'holdout', 0)]
for tag, mode, shard in KERNELS:
    d = os.path.join(HERE, tag); os.makedirs(d, exist_ok=True)
    name = f'casmi26-fragformer-data-{tag}'
    head = (f'# M1 FragFormer data ({mode}, shard {shard}): per-peak fragment annotations of (spectrum, candidate) pairs.\n'
            f'# Built by kaggle_pkg/fragformer_data/pack.py from scripts/features/frag.py + fragformer_data.py.\n'
            f"MODE = '{mode}'\nSHARD = {shard}\nN_SHARDS = 3\nGROUPS = {200 if TINY else 33000}\nTINY = {TINY}\n"
            f'DEADLINE_H = 10.5\n_MODS = {json.dumps(MODS)}\n')
    open(os.path.join(d, name + '.py'), 'w', encoding='utf-8').write(head + BODY)
    ds = ['homeshwarrao/casmi26-holdout', 'metric/rdkit-2026-3-3-wheel']
    if mode == 'holdout':
        ds.append('homeshwarrao/casmi26-frag-code')
    meta = dict(id=f'homeshwarrao/{name}', title=name, code_file=name + '.py', language='python', kernel_type='script',
                is_private=True, enable_gpu=False, enable_internet=False, dataset_sources=ds,
                competition_sources=['enveda-CASMI26-molecule-id-mass-spectra'] if mode == 'train' else [],
                kernel_sources=['homeshwarrao/casmi26-data-build'] if mode == 'train' else [], model_sources=[])
    json.dump(meta, open(os.path.join(d, 'kernel-metadata.json'), 'w'), indent=1)
    print('wrote', d, mode, shard, 'tiny' if TINY else 'full')
