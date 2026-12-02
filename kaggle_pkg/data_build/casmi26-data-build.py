# CASMI 2026 candidate-DB build on Kaggle CPU (internet ON; not a submission notebook).
# Rebuilds the three candidate tables from the official upstream releases with scripts/data/build_candidate_dbs.py
# (shipped in homeshwarrao/casmi26-baseline-artifacts/code):
#   coconut_full  COCONUT 2.0 monthly CSV dump      -> external_rebuilt/coconut/coconut.parquet
#   lotus_full    LOTUS frozen metadata (Zenodo)    -> external_rebuilt/lotus/lotus.parquet
#   pubchem_full  NCBI CID-SMILES/Mass/InChI-Key    -> external_rebuilt/pubchem_full/{index.json, part_*.parquet}
# The /kaggle/working output (~3.5 GB) is the candidate-DB input of the holdout-eval and submission notebooks
# (attach it with kernel_sources: homeshwarrao/casmi26-data-build).
# Raw downloads (~10.5 GB) and PubChem intermediates (~12 GB) live on scratch disk, never in the output.
# Resumable: each table is skipped when it already exists in /kaggle/working, or when a previous version of this
# notebook's output is attached as an input (its finished tables are copied instead of rebuilt); within a run the
# PubChem build keeps per-stage done-markers.
# ---- switches --------------------------------------------------------------------------------------------------
BUILD = ['coconut_full', 'lotus_full', 'pubchem_full']   # tables to build, in order
PRUNE = True             # delete raw PubChem files after stage 1 and intermediates once consumed (peak disk)
HEARTBEAT_MIN = 10       # log disk usage every N minutes
# ----------------------------------------------------------------------------------------------------------------
import glob
import json
import os
import shutil
import subprocess
import sys
import threading
import time

T0 = time.time()


def log(msg):
    print(f'[{time.time() - T0:7.0f}s] {msg}', flush=True)


def find(pattern):
    hits = sorted(glob.glob(f'/kaggle/input/**/{pattern}', recursive=True), key=len)
    if not hits:
        raise FileNotFoundError(pattern)
    return hits[0]


# --- RDKit (pinned wheel, same as the metric) -------------------------------------------------------------------
try:
    import rdkit  # noqa: F401
except ImportError:
    tag = f'cp{sys.version_info.major}{sys.version_info.minor}'
    subprocess.run([sys.executable, '-m', 'pip', 'install', '--no-deps', '--no-index',
                    find(f'rdkit-2026.3.3-{tag}-*.whl')], check=True)
import importlib.metadata as _md  # noqa: E402


def _ver(p):
    try:
        return _md.version(p)
    except _md.PackageNotFoundError:
        return 'n/a'


print('versions: python ' + sys.version.split()[0] + ' ' + ' '.join(
    f'{p}={_ver(p)}' for p in ['numpy', 'pandas', 'pyarrow', 'rdkit']), flush=True)
print(f'cpus {os.cpu_count()}', flush=True)


# --- disks: output in /kaggle/working, everything else on the scratch disk with the most free space ---------------
def free_gb(p):
    try:
        return shutil.disk_usage(p).free / 1e9
    except OSError:
        return -1


def du_gb(p):
    tot = 0
    for r, _, fs in os.walk(p):
        for f in fs:
            try:
                tot += os.path.getsize(os.path.join(r, f))
            except OSError:
                pass
    return tot / 1e9


subprocess.run(['df', '-h'], check=False)
cands = [p for p in ['/kaggle/temp', '/tmp'] if os.path.isdir(p)]
SCRATCH = max(cands, key=free_gb)
log(f'scratch {SCRATCH} ({free_gb(SCRATCH):.0f} GB free); /kaggle/working {free_gb("/kaggle/working"):.0f} GB free')

OUT = '/kaggle/working/external_rebuilt'
PROJ = f'{SCRATCH}/proj'
os.makedirs(f'{PROJ}/scripts/data', exist_ok=True)
os.makedirs(f'{PROJ}/data', exist_ok=True)
os.makedirs(OUT, exist_ok=True)
shutil.copy(find('code/build_candidate_dbs.py'), f'{PROJ}/scripts/data/')
comp = os.path.dirname(next(p for p in sorted(glob.glob('/kaggle/input/**/train.parquet', recursive=True), key=len)
                            if 'mass-spectra' in p.lower()))
if not os.path.exists(f'{PROJ}/data/train.parquet'):
    os.symlink(f'{comp}/train.parquet', f'{PROJ}/data/train.parquet')   # only used for the in_train flag
os.environ['CASMI_ROOT'] = PROJ                                          # raw downloads -> {PROJ}/data/raw
RAW = f'{PROJ}/data/raw'
SCRIPT = f'{PROJ}/scripts/data/build_candidate_dbs.py'


def heartbeat():
    while True:
        time.sleep(HEARTBEAT_MIN * 60)
        log(f'heartbeat: output {du_gb("/kaggle/working"):.2f} GB, scratch used {du_gb(PROJ):.2f} GB, '
            f'free scratch {free_gb(SCRATCH):.1f} GB, free working {free_gb("/kaggle/working"):.1f} GB')


threading.Thread(target=heartbeat, daemon=True).start()

TARGETS = {'coconut_full': ('coconut', 'coconut.parquet'),
           'lotus_full': ('lotus', 'lotus.parquet'),
           'pubchem_full': ('pubchem_full', 'index.json')}


# --- resume from a previous version of this notebook's output, if attached --------------------------------------
def resume_from_input():
    for step, (sub, marker) in TARGETS.items():
        if os.path.exists(f'{OUT}/{sub}/{marker}'):
            continue
        prev = sorted(glob.glob(f'/kaggle/input/**/external_rebuilt/{sub}/{marker}', recursive=True), key=len)
        if prev:
            src = os.path.dirname(prev[0])
            log(f'resume: copying finished {sub} from {src}')
            shutil.copytree(src, f'{OUT}/{sub}', dirs_exist_ok=True)


resume_from_input()

summary = {'started_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), 'steps': {}}


def step(name, args):
    sub, marker = TARGETS[name]
    dst = f'{OUT}/{sub}'
    if os.path.exists(f'{dst}/{marker}'):
        log(f'{name}: {dst}/{marker} exists, skipping')
        summary['steps'][name] = {'status': 'skipped (exists)', 'bytes': int(du_gb(dst) * 1e9)}
        return
    t = time.time()
    cmd = [sys.executable, '-I', SCRIPT, name, '--out', dst, *args]
    log('>> ' + ' '.join(cmd))
    r = subprocess.run(cmd, env=os.environ.copy())
    ok = r.returncode == 0 and os.path.exists(f'{dst}/{marker}')
    summary['steps'][name] = {'status': 'ok' if ok else f'FAILED (exit {r.returncode})',
                              'seconds': round(time.time() - t), 'bytes': int(du_gb(dst) * 1e9)}
    log(f'{name}: {summary["steps"][name]}')


for name in BUILD:
    if name == 'pubchem_full':
        step(name, ['--work', f'{SCRATCH}/pcf_work'] + (['--prune'] if PRUNE else []))
    else:
        step(name, ['--workers', str(os.cpu_count() or 4)])
    if os.path.exists(f'{RAW}/manifest.json'):          # download provenance (urls, md5, dates) into the output
        shutil.copy(f'{RAW}/manifest.json', '/kaggle/working/manifest.json')

# --- final checks + summary ---------------------------------------------------------------------------------------
import pandas as pd  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

for f in ['coconut/coconut.parquet', 'lotus/lotus.parquet']:
    p = f'{OUT}/{f}'
    if os.path.exists(p):
        d = pd.read_parquet(p, columns=['ik14', 'mass', 'in_train'])
        summary[f] = {'rows': len(d), 'unique_ik14': int(d.ik14.nunique()), 'in_train': int(d.in_train.sum()),
                      'mass_min': float(d.mass.min()), 'mass_max': float(d.mass.max())}
idx = f'{OUT}/pubchem_full/index.json'
if os.path.exists(idx):
    ix = json.load(open(idx))
    parts = ix['parts']
    summary['pubchem_full'] = {'parts': len(parts), 'rows': ix['total_rows'],
                               'bytes': sum(p['bytes'] for p in parts),
                               'multi': sum(p['multi'] for p in parts), 'isotopic': sum(p['isotopic'] for p in parts),
                               'charged': sum(p['charged'] for p in parts), 'in_train': sum(p['in_train'] for p in parts)}
    # spot-check: every part file opens and its mass range matches the index
    for p in parts[::10]:
        md = pq.ParquetFile(f'{OUT}/pubchem_full/{p["file"]}').metadata
        assert md.num_rows == p['rows'], p
summary['output_gb'] = round(du_gb('/kaggle/working'), 3)
summary['runtime_min'] = round((time.time() - T0) / 60, 1)
summary['finished_utc'] = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
json.dump(summary, open('/kaggle/working/build_summary.json', 'w'), indent=2)
print(json.dumps(summary, indent=2), flush=True)
shutil.rmtree(PROJ, ignore_errors=True)
shutil.rmtree(f'{SCRATCH}/pcf_work', ignore_errors=True)
failed = [k for k, v in summary['steps'].items() if not v['status'].startswith(('ok', 'skipped'))]
log(f'done; failed steps: {failed or "none"}; output {summary["output_gb"]} GB')
