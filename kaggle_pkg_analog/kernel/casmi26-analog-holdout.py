# CASMI 2026: class-3 analog search + candidate generation on the full holdout (Kaggle CPU, internet OFF).
# Inputs: competition data, homeshwarrao/casmi26-baseline-artifacts (baseline code + fpnet.pt = fpnet_e3),
# homeshwarrao/casmi26-holdout (pseudo-test + solution), homeshwarrao/casmi26-analog-code (scripts/class3 + lenient
# exclusion rows + holdout2 candidate pool with Morgan FPs), metric/rdkit-2026-3-3-wheel.
# Steps: build_library (lenient exclusions) -> analog.py search (all molecules)
#        -> generate.py (all molecules, N_SHARDS processes) -> /kaggle/working/{analog_hits_all,gen_all}.parquet
# Evaluation (eval_gen.py / policy_sim.py) runs locally on the outputs.
N_SHARDS = 4
import glob
import json
import os
import shutil
import subprocess
import sys
import time

T0 = time.time()
TIMES = {}


def log(msg):
    print(f'[{time.time() - T0:7.0f}s] {msg}', flush=True)


def find(pattern):
    hits = sorted(glob.glob(f'/kaggle/input/**/{pattern}', recursive=True), key=len)
    if not hits:
        raise FileNotFoundError(pattern)
    return hits[0]


try:
    import rdkit  # noqa: F401
except ImportError:
    tag = f'cp{sys.version_info.major}{sys.version_info.minor}'
    subprocess.run([sys.executable, '-m', 'pip', 'install', '--no-deps', '--no-index',
                    find(f'rdkit-2026.3.3-{tag}-*.whl')], check=True)

PROJ = '/kaggle/temp/proj' if os.path.isdir('/kaggle/temp') else '/tmp/proj'
DATA = f'{PROJ}/data'
TAG = 'holdout_lenient'
WORK = f'{DATA}/work/{TAG}'
for d in ['scripts/baseline', 'scripts/class3', 'data/holdout', 'data/holdout_lenient', f'data/work/{TAG}',
          'data/work/holdout']:
    os.makedirs(f'{PROJ}/{d}', exist_ok=True)
code = os.path.dirname(find('code/run_pipeline.py'))
for f in glob.glob(f'{code}/*.py'):
    shutil.copy(f, f'{PROJ}/scripts/baseline/')
acode = os.path.dirname(find('reactions.py'))
for f in glob.glob(f'{acode}/*.py'):
    shutil.copy(f, f'{PROJ}/scripts/class3/')
shutil.copy(f'{acode}/train_exclude_rows_lenient.npy', f'{DATA}/holdout_lenient/')
comp = os.path.dirname(next(p for p in sorted(glob.glob('/kaggle/input/**/train.parquet', recursive=True), key=len)
                            if 'mass-spectra' in p.lower()))
os.symlink(f'{comp}/train.parquet', f'{DATA}/train.parquet')
hold = os.path.dirname(find('solution_meta.csv'))
for f in glob.glob(f'{hold}/*'):
    os.symlink(f, f'{DATA}/holdout/{os.path.basename(f)}')
os.makedirs(f'{DATA}/work/holdout2', exist_ok=True)
for f in ['cands.parquet', 'cand_fp.npy']:          # seed pool = holdout2 candidates (train + COCONUT + LOTUS)
    os.symlink(f'{acode}/{f}', f'{DATA}/work/holdout2/{f}')
shutil.copy(find('fpnet.pt'), f'{DATA}/work/holdout/fpnet_e3.pt')
log(f'inputs linked: comp={comp} code={code} analog={acode} holdout={hold}')

env = os.environ.copy()
env['CASMI_ROOT'] = PROJ
env['CAND_TAG'] = 'holdout2'
env['OMP_NUM_THREADS'] = '1'
NCPU = str(os.cpu_count() or 4)


def run(name, *args):
    t = time.time()
    log(f'>> [{name}] ' + ' '.join(args))
    p = subprocess.run([sys.executable, '-I', *args], env=env)
    TIMES[name] = round(time.time() - t)
    log(f'[{name}] exit {p.returncode} in {TIMES[name]} s')
    if p.returncode:
        raise SystemExit(f'{name} failed')


S, C = f'{PROJ}/scripts/baseline', f'{PROJ}/scripts/class3'
OUT = '/kaggle/working'
run('build_library', f'{S}/build_library.py', '--tag', TAG, '--exclude',
    f'{DATA}/holdout_lenient/train_exclude_rows_lenient.npy', '--workers', NCPU)
run('analog_search', f'{C}/analog.py', 'search', '--tag', TAG, '--holdout', '--out', f'{OUT}/analog_hits_all.parquet')

t = time.time()
procs = [subprocess.Popen([sys.executable, '-I', f'{C}/generate.py', '--hits', f'{OUT}/analog_hits_all.parquet',
                           '--out', f'{OUT}/gen_s{i}.parquet', '--shard', f'{i}/{N_SHARDS}'],
                          env=env, stdout=open(f'{OUT}/gen_s{i}.log', 'w'), stderr=subprocess.STDOUT)
         for i in range(N_SHARDS)]
while any(p.poll() is None for p in procs):
    time.sleep(60)
    tails = []
    for i in range(N_SHARDS):
        lines = open(f'{OUT}/gen_s{i}.log').read().strip().splitlines()
        tails.append(lines[-1] if lines else '')
    log('generate: ' + ' || '.join(tails))
TIMES['generate'] = round(time.time() - t)
codes = [p.returncode for p in procs]
log(f'generate exit codes {codes} in {TIMES["generate"]} s')

import pandas as pd  # noqa: E402

ok = [i for i in range(N_SHARDS) if os.path.exists(f'{OUT}/gen_s{i}.parquet')]
G = pd.concat([pd.read_parquet(f'{OUT}/gen_s{i}.parquet') for i in ok], ignore_index=True)
st = pd.concat([pd.read_csv(f'{OUT}/gen_s{i}_stats.csv') for i in ok], ignore_index=True)
G.to_parquet(f'{OUT}/gen_all.parquet', index=False)
st.to_csv(f'{OUT}/gen_all_stats.csv', index=False)
for i in ok:
    os.remove(f'{OUT}/gen_s{i}.parquet')
sol = pd.read_csv(f'{DATA}/holdout/solution_meta.csv').set_index('molecule_id')
st['sim_class'] = sol.sim_class.reindex(st.molecule_id).values
summ = {'stage_seconds': TIMES, 'shards_ok': ok, 'exit_codes': codes,
        'molecules': int(len(st)), 'sec_per_mol_mean': round(float(st.sec.mean()), 2),
        'found_any_by_class': {int(k): round(float(v), 4) for k, v in st.groupby('sim_class').found_any.mean().items()},
        'n_gen_median_by_class': {int(k): float(v) for k, v in st.groupby('sim_class').n_gen.median().items()},
        'runtime_min': round((time.time() - T0) / 60, 1)}
json.dump(summ, open(f'{OUT}/analog_summary.json', 'w'), indent=2)
print(json.dumps(summ, indent=2), flush=True)
shutil.rmtree(PROJ, ignore_errors=True)
log('done')
