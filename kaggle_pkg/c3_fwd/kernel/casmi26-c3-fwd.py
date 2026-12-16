# CASMI 2026 M5c: ICEBERG (MassSpecGym msg_all) and GLACIER (MassSpecGym) forward-model cosines for the holdout
# generated class-3 candidates (+ DB top-25 rows missing from the fwd_holdout_150 cache, + a parity sample).
# Same code path as kernel casmi26-fwd-holdout-150 (fwd_features.py, --holdout, CE default 35, proxies). Kaggle GPU T4.
# Inputs: homeshwarrao/casmi26-fwd-models, homeshwarrao/casmi26-baseline-artifacts (features.py / common.py),
#         homeshwarrao/casmi26-holdout (test.parquet), homeshwarrao/casmi26-c3-fwd-cands (candidate table).
# Output (/kaggle/working): c3_fwd_ice.parquet (+ _pairs), c3_fwd_gl.parquet (+ _pairs), runtime.json.
import glob, json, os, shutil, subprocess, sys, time
T0 = time.time()
OUT = '/kaggle/working'


def log(m):
    print(f'[{time.time() - T0:7.0f}s] {m}', flush=True)


def find(p):
    h = sorted(glob.glob(f'/kaggle/input/**/{p}', recursive=True), key=len)
    if not h:
        raise FileNotFoundError(p)
    return h[0]


FWD = os.path.dirname(find('fwd_predict.py'))
PROJ = '/kaggle/temp/proj' if os.path.isdir('/kaggle/temp') else '/tmp/proj'
os.makedirs(f'{PROJ}/scripts/baseline', exist_ok=True); os.makedirs(f'{PROJ}/data', exist_ok=True)
for f in glob.glob(os.path.dirname(find('code/features.py')) + '/*.py'):
    shutil.copy(f, f'{PROJ}/scripts/baseline/')
shutil.copy(f'{FWD}/scripts/fwd_features.py', f'{PROJ}/scripts/baseline/')
env = {**os.environ, 'CASMI_ROOT': PROJ, 'PYTHONUNBUFFERED': '1'}
cands = find('c3_fwd_cands.parquet')
queries = find('casmi26-holdout/test.parquet')
site = '/kaggle/temp/fwd_site' if os.path.isdir('/kaggle/temp') else '/tmp/fwd_site'
times = {}
for model, budget in (('iceberg', 3.5 * 3600), ('glacier', 3.0 * 3600)):
    t = time.time()
    tag = 'ice' if model == 'iceberg' else 'gl'
    cmd = [sys.executable, f'{PROJ}/scripts/baseline/fwd_features.py', '--feats', cands, '--queries', queries, '--holdout',
           '--fwd-pkg', FWD, '--site', site, '--work', f'/kaggle/temp/fwd_work_{tag}' if os.path.isdir('/kaggle/temp') else f'/tmp/fwd_work_{tag}',
           '--out', f'{OUT}/c3_fwd_{tag}.parquet', '--topk', '100000', '--budget', str(budget), '--bs', '64',
           '--chunk', '4000', '--device', 'cuda', '--save-pairs', '--model', model]
    log(' '.join(cmd))
    r = subprocess.run(cmd, env=env)
    times[model] = dict(exit=r.returncode, sec=round(time.time() - t, 1))
    log(f'{model} exit {r.returncode}')
summ = {'stages': times, 'wall_sec': round(time.time() - T0, 1)}
for tag in ('ice', 'gl'):
    j = f'{OUT}/c3_fwd_{tag}.json'
    if os.path.exists(j):
        summ[tag] = json.load(open(j))
json.dump(summ, open(f'{OUT}/runtime.json', 'w'), indent=1)
log(json.dumps(summ, indent=1))
print('C3 FWD DONE' if all(v['exit'] == 0 for v in times.values()) else 'C3 FWD FAILED', flush=True)
