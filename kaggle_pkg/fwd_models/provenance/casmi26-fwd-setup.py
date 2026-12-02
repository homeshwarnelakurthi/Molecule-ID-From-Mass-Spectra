# CASMI 2026 forward-model setup on Kaggle (GPU T4, internet ON; not a submission notebook). Team homi.
# Inputs: homeshwarrao/casmi26-fwd-models (our runner + vendored ms-pred + official checkpoints), competition data.
# 1. env report; 2. re-download the official MassSpecGym ICEBERG / GLACIER checkpoints from the ms-pred README links
#    and verify they are byte-identical to the packaged ones; 3. pip-download the wheels the offline runner needs for
#    THIS image (RDKit 2025.03.6 + whatever is missing) -> /kaggle/working/wheels/*.whl.fwd;
# 4. MassSpecGym 1.5 structure list -> /kaggle/working/msg_ik14.txt; 5. offline smoke test (pip --no-index from
#    the downloaded wheels only, GPU) and a T4 throughput benchmark on 1,000 train-structure jobs.
# Outputs (small) are copied into the casmi26-fwd-models dataset by hand (next version).
import glob
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
import urllib.request
import zipfile

T0 = time.time()
OUT = '/kaggle/working'
TMP = '/kaggle/temp' if os.path.isdir('/kaggle/temp') else '/tmp'
REPORT = {}


def log(msg):
    print(f'[{time.time() - T0:7.0f}s] {msg}', flush=True)


def find(pattern):
    hits = sorted(glob.glob(f'/kaggle/input/**/{pattern}', recursive=True), key=len)
    if not hits:
        raise FileNotFoundError(pattern)
    return hits[0]


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def save():
    REPORT['elapsed_sec'] = round(time.time() - T0, 1)
    with open(f'{OUT}/setup_report.json', 'w') as f:
        json.dump(REPORT, f, indent=1)


# ---- 1. environment --------------------------------------------------------------------------------------------
import importlib.metadata as md  # noqa: E402


def ver(p):
    try:
        return md.version(p)
    except md.PackageNotFoundError:
        return None


PKGS = ['numpy', 'pandas', 'pyarrow', 'scipy', 'torch', 'rdkit', 'pytorch-lightning', 'lightning',
        'lightning-utilities', 'torchmetrics', 'einops', 'matplotlib', 'seaborn', 'h5py', 'platformdirs', 'tqdm',
        'packaging', 'pyyaml', 'fsspec', 'typing-extensions', 'multiprocess', 'pathos', 'dgl', 'torch-scatter']
REPORT['python'] = sys.version.split()[0]
REPORT['versions'] = {p: ver(p) for p in PKGS}
import torch  # noqa: E402
REPORT['cuda'] = torch.cuda.is_available()
REPORT['gpu'] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
log(f'python {REPORT["python"]}, gpu {REPORT["gpu"]}, versions {REPORT["versions"]}')
PKG_IN = os.path.dirname(find('fwd_predict.py'))
log(f'package: {PKG_IN}: {sorted(os.listdir(PKG_IN))}')
save()

# ---- 2. checkpoint provenance ----------------------------------------------------------------------------------
man = json.load(open(f'{PKG_IN}/MANIFEST.json'))
REPORT['ckpt_check'] = {}
for name, c in man['checkpoints'].items():
    dst = f'{TMP}/{name}.zip'
    try:
        t = time.time()
        req = urllib.request.Request(c['url'], headers={'User-Agent': 'Mozilla/5.0'})
        with urllib.request.urlopen(req, timeout=600) as r, open(dst, 'wb') as f:
            shutil.copyfileobj(r, f)
        rec = {'archive_sha256': sha(dst), 'archive_expected': c['archive_sha256'], 'files': {},
               'download_sec': round(time.time() - t, 1), 'downloaded_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}
        with zipfile.ZipFile(dst) as z:
            members = {i.filename.lstrip('/'): i for i in z.infolist() if not i.is_dir()}
            for rel, want in c['files'].items():
                tail = rel.split('/', 2)[2]          # ckpt/<name>/<tail>
                m = members.get(tail)
                got = hashlib.sha256(z.read(m)).hexdigest() if m else None
                pkg = sha(f'{PKG_IN}/{rel}')
                rec['files'][rel] = {'dropbox_sha256': got, 'package_sha256': pkg, 'expected': want,
                                     'identical': got == pkg == want}
        rec['ok'] = all(v['identical'] for v in rec['files'].values())
        os.remove(dst)
    except Exception as e:  # noqa: BLE001
        rec = {'error': repr(e)}
    REPORT['ckpt_check'][name] = rec
    log(f'checkpoint {name}: {rec}')
save()

# ---- 3. wheels for the offline runner ----------------------------------------------------------------------------
WHL = f'{OUT}/wheels'
os.makedirs(WHL, exist_ok=True)
want = ['rdkit==2025.3.6', 'linsatnet']            # always: pinned featurisation; LinSATNet (official) for GLACIER
for dist, pin in [('pytorch-lightning', 'pytorch_lightning==2.6.6'), ('lightning-utilities', 'lightning_utilities==0.15.3'),
                  ('torchmetrics', 'torchmetrics==1.9.0'), ('einops', 'einops==0.8.2'), ('pyyaml', 'PyYAML'),
                  ('fsspec', 'fsspec'), ('typing-extensions', 'typing_extensions'), ('tqdm', 'tqdm'),
                  ('packaging', 'packaging'), ('matplotlib', None)]:
    if REPORT['versions'].get(dist) is None:
        if pin is None:
            log(f'WARNING: {dist} missing and not downloaded')
            continue
        want.append(pin)
REPORT['wheels_requested'] = want
r = subprocess.run([sys.executable, '-m', 'pip', 'download', '--no-deps', '--only-binary=:all:', '-d', WHL] + want,
                   capture_output=True, text=True)
log(r.stdout[-2000:] + r.stderr[-2000:])
for f in glob.glob(f'{WHL}/*.whl'):
    os.rename(f, f + '.fwd')
REPORT['wheels'] = {}
for f in sorted(glob.glob(f'{WHL}/*.fwd')):
    lic = None
    try:
        with zipfile.ZipFile(f) as z:
            meta = [n for n in z.namelist() if n.endswith('.dist-info/METADATA')]
            if meta:
                lines = z.read(meta[0]).decode('utf-8', 'replace').splitlines()
                lic = [ln for ln in lines if ln.startswith(('License:', 'License-Expression:', 'Classifier: License'))][:3]
    except Exception:  # noqa: BLE001
        pass
    REPORT['wheels'][os.path.basename(f)] = {'bytes': os.path.getsize(f), 'sha256': sha(f), 'license': lic}
log(f'wheels: {list(REPORT["wheels"])}')
save()

# ---- 4. MassSpecGym structure list -----------------------------------------------------------------------------
MSG_URLS = ['https://huggingface.co/datasets/roman-bushuiev/MassSpecGym/resolve/main/data/MassSpecGym1.5.tsv',
            'https://huggingface.co/datasets/roman-bushuiev/MassSpecGym/resolve/main/data/MassSpecGym.tsv']
REPORT['msg'] = {}
ik = set()
for url in MSG_URLS:
    dst = f'{TMP}/{os.path.basename(url)}'
    try:
        t = time.time()
        req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'})
        with urllib.request.urlopen(req, timeout=1200) as r, open(dst, 'wb') as f:
            shutil.copyfileobj(r, f)
        import pandas as pd
        cols = pd.read_csv(dst, sep='\t', nrows=2).columns.tolist()
        use = [c for c in ('inchikey', 'smiles', 'fold') if c in cols]
        d = pd.read_csv(dst, sep='\t', usecols=use)
        s = set(d['inchikey'].astype(str).str[:14]) if 'inchikey' in d else set()
        rec = {'url': url, 'sha256': sha(dst), 'bytes': os.path.getsize(dst), 'rows': int(len(d)), 'columns': cols,
               'unique_ik14': len(s), 'folds': d['fold'].value_counts().to_dict() if 'fold' in d else None,
               'sec': round(time.time() - t, 1)}
        ik |= s
        os.remove(dst)
    except Exception as e:  # noqa: BLE001
        rec = {'url': url, 'error': repr(e)}
    REPORT['msg'][os.path.basename(url)] = rec
    log(f'MSG {rec}')
ik = sorted(i for i in ik if len(i) == 14 and i.isalpha())
with open(f'{OUT}/msg_ik14.txt', 'w') as f:
    f.write('\n'.join(ik) + '\n')
REPORT['msg_ik14'] = {'n': len(ik), 'sha256': sha(f'{OUT}/msg_ik14.txt')}
log(f'msg_ik14.txt: {len(ik)} structures')
save()

# ---- 5. offline smoke test + T4 benchmark ----------------------------------------------------------------------
PKG = f'{TMP}/fwd_pkg'
shutil.copytree(PKG_IN, PKG, dirs_exist_ok=True)
os.makedirs(f'{PKG}/wheels', exist_ok=True)
for f in glob.glob(f'{WHL}/*.fwd'):
    shutil.copy(f, f'{PKG}/wheels/')
import pandas as pd  # noqa: E402
tr = pd.read_parquet(find('train.parquet'), columns=['normalized_smiles', 'inchikey14'])
smis = tr.drop_duplicates('inchikey14').sample(1000, random_state=0).normalized_smiles.tolist()
jobs = pd.DataFrame({'job_id': range(1000), 'smiles': smis,
                     'adduct': ['[M+H]+' if i % 4 else '[M+Na]+' for i in range(1000)],
                     'ce': [[20.0, 40.0, 60.0][i % 3] for i in range(1000)], 'instrument': 'QTOF'})
jobs.to_parquet(f'{TMP}/bench_jobs.parquet', index=False)
REPORT['bench'] = {}
for bs in [64, 32]:
    od = f'{TMP}/bench_bs{bs}'
    t = time.time()
    r = subprocess.run([sys.executable, f'{PKG}/fwd_predict.py', '--jobs', f'{TMP}/bench_jobs.parquet', '--out', od,
                        '--device', 'cuda', '--bs', str(bs), '--chunk', '500', '--site', f'{TMP}/fwd_site'],
                       capture_output=True, text=True)
    log(f'bench bs={bs} exit {r.returncode}\n' + r.stdout[-3000:] + r.stderr[-3000:])
    meta = json.load(open(f'{od}/meta.json')) if os.path.exists(f'{od}/meta.json') else {}
    REPORT['bench'][f'bs{bs}'] = {'exit': r.returncode, 'wall_sec': round(time.time() - t, 1),
                                  'sec_per_1k': meta.get('sec_per_1k'), 'parts': meta.get('parts'), 'env': meta.get('env')}
    save()
# CPU vs GPU parity on 16 jobs
try:
    code = f'''
import sys, json, numpy as np, pandas as pd
sys.path.insert(0, "{PKG}")
import fwd_predict as fp
fp.bootstrap("{TMP}/fwd_site")
j = pd.read_parquet("{TMP}/bench_jobs.parquet").head(16)
jj = list(zip(j.smiles, j.adduct, j.ce, j.instrument))
a = fp.predict(jj, device="cuda", batch_size=8); b = fp.predict(jj, device="cpu", batch_size=8)
def v(m, i):
    x = np.zeros(200000); np.add.at(x, np.minimum((m / 0.01).round().astype(int), 199999), np.sqrt(i)); n = np.linalg.norm(x); return x / n if n else x
print("PARITY", json.dumps([float(v(*p) @ v(*q)) for p, q in zip(a, b)]))
'''
    r = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True)
    par = [ln for ln in r.stdout.splitlines() if ln.startswith('PARITY')]
    REPORT['gpu_cpu_parity_cos'] = json.loads(par[0][7:]) if par else r.stderr[-2000:]
    log(f'parity: {REPORT["gpu_cpu_parity_cos"]}')
except Exception as e:  # noqa: BLE001
    REPORT['gpu_cpu_parity_cos'] = repr(e)
save()
shutil.rmtree(PKG, ignore_errors=True)
log('done')
