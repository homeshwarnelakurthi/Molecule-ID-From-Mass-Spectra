"""fwd_predict: offline structure -> MS/MS forward-model runner (ICEBERG 2.1 MassSpecGym `msg_all` weights,
optionally GLACIER MassSpecGym weights) for the CASMI 2026 re-ranker.

Team homi, MIT licence (see LICENSE). The model code is the vendored, unmodified MIT ms-pred source in ./src
(commit in MANIFEST.json); DGL / torch_scatter / pygmtools are replaced by our own pure-PyTorch shims in ./shim.

Use as a module (call bootstrap() BEFORE anything imports rdkit in this process):

    import fwd_predict as fp
    fp.bootstrap(site_dir='/tmp/fwd_site')          # offline-installs ./wheels/*.whl.fwd, sets sys.path
    spectra = fp.predict([('CCO', '[M+H]+', 30.0), ...], device='cuda')   # -> [(mz float32[], inten float32[]), ...]

or as a CLI (what scripts/baseline/fwd_features.py does; a separate process keeps RDKit 2025.03 out of the caller):

    python fwd_predict.py --jobs jobs.parquet --out preds_dir --device cuda --budget 3600

jobs.parquet: job_id (int), smiles (str), adduct (str), ce (float, eV), optional instrument (str).
preds_dir/part_XXXXX.parquet: job_id, ok (bool), mz (list<float32>), it (list<float32>, max-normalised).
Resumable: job_ids already present in preds_dir are skipped. preds_dir/meta.json holds counts and timings.
"""
from __future__ import annotations

import argparse
import glob
import importlib
import importlib.abc
import importlib.machinery
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import types
from pathlib import Path

PKG = Path(__file__).resolve().parent
RDKIT_VERSION = '2025.03.6'            # ICEBERG featurisation (FragmentEngine kekulisation) is RDKit-version sensitive
SUPPORTED_ADDUCTS = {'iceberg': ('[M+H]+', '[M+Na]+'),   # declared in the MassSpecGym checkpoints' metadata
                     'glacier': ('[M+H]+',)}
DEFAULT_INSTRUMENT = 'QTOF'
MAX_NODES = 100                         # ms-pred msg_all predict config (configs/iceberg/msg_all/*predict*.yaml)
THRESHOLD = 0.0
SPARSE_K = 100                          # ms-pred predict_smis.py default: keep the 100 most intense peaks
# modules imported at module level by ms_pred but only used for training / plotting / data building
# (ray is deliberately absent: ms_pred.nn_utils already tolerates a missing ray)
_STUB_ROOTS = ('pubchempy', 'multiprocess', 'pathos', 'cairosvg', 'msbuddy', 'ipdb',
               'seaborn', 'h5py', 'platformdirs', 'joblib', 'omegaconf')

_BOOTED = False
_MODELS = {}


def log(msg):
    print(f'[fwd {time.strftime("%H:%M:%S")}] {msg}', flush=True)


# ---------------------------------------------------------------------------------------------------------------
# environment
# ---------------------------------------------------------------------------------------------------------------
class _StubModule(types.ModuleType):
    def __getattr__(self, name):
        if name.startswith('__'):
            raise AttributeError(name)
        return _stub_callable(f'{self.__name__}.{name}')


def _stub_callable(qual):
    """Placeholder object: attribute access and calls return further placeholders (so module-level set-up calls
    such as multiprocess.context._force_start_method('spawn') are no-ops); never used on the inference path."""
    class _Stub:
        def __call__(self, *a, **k):
            return _stub_callable(f'{qual}()')

        def __getattr__(self, n):
            if n.startswith('__'):
                raise AttributeError(n)
            return _stub_callable(f'{qual}.{n}')

        def __mro_entries__(self, bases):
            return (object,)
    _Stub.__name__ = qual.rsplit('.', 1)[-1]
    return object.__new__(_Stub)


class _StubFinder(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    """Last-resort finder: provides placeholder modules for training-only imports that are not installed."""

    def __init__(self, roots):
        self.roots = set(roots)
        self.stubbed = set()

    def find_spec(self, fullname, path, target=None):
        if fullname.split('.')[0] not in self.roots:
            return None
        return importlib.machinery.ModuleSpec(fullname, self, is_package=True)

    def create_module(self, spec):
        m = _StubModule(spec.name)
        m.__path__ = []
        self.stubbed.add(spec.name.split('.')[0])
        return m

    def exec_module(self, module):
        pass


def _wheel_files():
    return sorted(glob.glob(str(PKG / 'wheels' / '*.whl.fwd')) + glob.glob(str(PKG / 'wheels' / '*.whl')))


def _dist_name(whl):
    return Path(whl).name.split('-')[0].lower().replace('_', '-')


def bootstrap(site_dir=None, any_rdkit=False, quiet=True):
    """Make `import ms_pred` work offline: shims + vendored source + pinned wheels first on sys.path."""
    global _BOOTED
    if _BOOTED:
        return
    if 'rdkit' in sys.modules and not any_rdkit:
        import rdkit
        if not rdkit.__version__.startswith(RDKIT_VERSION[:7]):
            raise RuntimeError(f'rdkit {rdkit.__version__} already imported; ICEBERG needs {RDKIT_VERSION}. '
                               'Use the CLI (separate process) or call bootstrap() first.')
    site_dir = Path(site_dir or os.environ.get('FWD_SITE', Path(tempfile.gettempdir()) / 'fwd_site'))
    wheels = _wheel_files()
    marker = site_dir / '.installed.json'
    if wheels:
        want = sorted(Path(w).name for w in wheels)
        have = json.loads(marker.read_text()) if marker.exists() else None
        if have != want:
            site_dir.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory() as td:
                files = []
                for w in wheels:      # *.whl.fwd -> *.whl (renamed so other notebooks' wheel globs never see them)
                    dst = Path(td) / Path(w).name.replace('.whl.fwd', '.whl')
                    shutil.copy(w, dst)
                    files.append(str(dst))
                cmd = [sys.executable, '-m', 'pip', 'install', '--no-index', '--no-deps', '--upgrade',
                       '--target', str(site_dir)] + files
                if quiet:
                    cmd.insert(4, '-q')
                t0 = time.time()
                subprocess.run(cmd, check=True)
            marker.write_text(json.dumps(want))
            log(f'installed {len(wheels)} wheels into {site_dir} ({time.time() - t0:.0f}s)')
    for p in (str(site_dir), str(PKG / 'shim'), str(PKG / 'src')):
        if p in sys.path:
            sys.path.remove(p)
    # order: vendored ms_pred, our shims, then the pinned wheels, then the image's packages
    sys.path[:0] = [str(PKG / 'src'), str(PKG / 'shim'), str(site_dir)]
    for name in [m for m in list(sys.modules) if m == 'rdkit' or m.startswith('rdkit.')]:
        if not any_rdkit:
            del sys.modules[name]
    finder = _StubFinder([r for r in _STUB_ROOTS if importlib.util.find_spec(r) is None])
    sys.meta_path.append(finder)
    import rdkit
    if not any_rdkit and not rdkit.__version__.startswith(RDKIT_VERSION[:7]):
        raise RuntimeError(f'rdkit {rdkit.__version__} on path, need {RDKIT_VERSION}')
    from rdkit import RDLogger
    RDLogger.DisableLog('rdApp.*')
    _BOOTED = True
    log(f'bootstrap ok: rdkit {rdkit.__version__}, stubs for missing training-only modules: {sorted(finder.roots)}')


def env_info():
    import torch
    import rdkit
    info = {'python': sys.version.split()[0], 'torch': torch.__version__, 'rdkit': rdkit.__version__,
            'cuda': torch.cuda.is_available()}
    if torch.cuda.is_available():
        info['gpu'] = torch.cuda.get_device_name(0)
    try:
        info['manifest'] = json.loads((PKG / 'MANIFEST.json').read_text()).get('ms_pred_commit')
    except Exception:
        pass
    return info


# ---------------------------------------------------------------------------------------------------------------
# models
# ---------------------------------------------------------------------------------------------------------------
def _ckpt(*parts):
    p = PKG / 'ckpt' / Path(*parts)
    if not p.exists():
        raise FileNotFoundError(p)
    return str(p)


def _load_lightning(cls, path):
    """The official checkpoints are full Lightning checkpoints whose hparams pickle pathlib objects, so they need
    weights_only=False (torch >= 2.6 defaults to True). They are trusted files (sha256 in MANIFEST.json)."""
    import pathlib
    restore = None
    if os.name == 'nt':                       # local Windows sanity runs: the pickles contain PosixPath
        restore = pathlib.PosixPath
        pathlib.PosixPath = pathlib.WindowsPath
    try:
        try:
            return cls.load_from_checkpoint(path, map_location='cpu', weights_only=False)
        except TypeError:
            return cls.load_from_checkpoint(path, map_location='cpu')
    finally:
        if restore is not None:
            pathlib.PosixPath = restore


def load_iceberg(device):
    key = ('iceberg', str(device))
    if key not in _MODELS:
        bootstrap()
        import torch
        from ms_pred.iceberg import gen_model, inten_model, joint_model
        t0 = time.time()
        gen = _load_lightning(gen_model.FragGNN, _ckpt('iceberg_msg_all', 'gen', 'best.ckpt'))
        inten = _load_lightning(inten_model.IntenGNN, _ckpt('iceberg_msg_all', 'inten_contr', 'best.ckpt'))
        m = joint_model.JointModel(gen, inten)
        m = m.to(device)
        m.eval()
        m.freeze()
        torch.set_grad_enabled(False)
        _MODELS[key] = m
        log(f'ICEBERG loaded on {device} ({time.time() - t0:.1f}s)')
    return _MODELS[key]


def load_glacier(device):
    key = ('glacier', str(device))
    if key not in _MODELS:
        bootstrap()
        import torch
        from ms_pred.glacier import joint_model as gl_joint
        t0 = time.time()
        m = _load_lightning(gl_joint.JointModel, _ckpt('glacier_msg', 'best.ckpt'))
        m = m.to(device)
        m.eval()
        m.freeze()
        torch.set_grad_enabled(False)
        _MODELS[key] = m
        log(f'GLACIER loaded on {device} ({time.time() - t0:.1f}s)')
    return _MODELS[key]


def _glacier_batch(model, items, device):
    smis = [i[0] for i in items]
    out = model.predict_mol(smis, collision_eng=[float(i[3]) for i in items], adduct=[i[2] for i in items],
                            device=device, instrument=[i[4] for i in items])
    return [_postprocess(s) for s in out['spec']]


def _instrument(name):
    if not isinstance(name, str):
        return DEFAULT_INSTRUMENT
    s = name.lower()
    if 'orbitrap' in s or 'q exactive' in s or 'hcd' in s:
        return 'Orbitrap'
    return 'QTOF'


def _prepare(smiles):
    """RDKit round trip as in ms-pred predict_smis.py; returns (canonical smiles, n heavy atoms) or None."""
    from rdkit import Chem
    from ms_pred import common
    if not isinstance(smiles, str) or not smiles or smiles == '[invalid]':
        return None
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    if any(a.GetSymbol() not in common.VALID_ELEMENTS for a in mol.GetAtoms()):
        return None
    if any(a.GetFormalCharge() != 0 for a in mol.GetAtoms()) and Chem.GetFormalCharge(mol) != 0:
        return None
    smi = Chem.MolToSmiles(mol)
    if '.' in smi:
        return None
    return smi, mol.GetNumAtoms()


def _postprocess(spec_tensor):
    import numpy as np
    s = spec_tensor.detach().float().cpu().numpy()
    if s.size == 0:
        return np.zeros(0, np.float32), np.zeros(0, np.float32)
    order = np.argsort(s[:, 1])[::-1][:SPARSE_K]
    mz, it = s[order, 0], s[order, 1]
    keep = it > 0
    mz, it = mz[keep], it[keep]
    if mz.size == 0:
        return np.zeros(0, np.float32), np.zeros(0, np.float32)
    # merge identical m/z (different fragments / H-shifts landing on the same mass)
    key = np.round(mz, 4)
    u, inv = np.unique(key, return_inverse=True)
    acc = np.zeros(len(u), np.float64)
    np.add.at(acc, inv, it)
    acc /= acc.max()
    return u.astype(np.float32), acc.astype(np.float32)


def _iceberg_batch(model, items, device):
    """items: list of (smi, n_atoms, adduct, ce, instrument). Returns list of (mz, it)."""
    from ms_pred import common
    smis = [i[0] for i in items]
    adducts = [i[2] for i in items]
    ces = [float(i[3]) for i in items]
    insts = [i[4] for i in items]
    precs = [common.mass_from_smi(s) + common.ion2mass[a] for s, a in zip(smis, adducts)]
    out = model.predict_mol(smis, precursor_mz=precs, collision_eng=ces, adduct=adducts, instrument=insts,
                            threshold=THRESHOLD, device=device, max_nodes=MAX_NODES, adduct_shift=False,
                            canonical_root_smi=True, binned_out=False)
    return [_postprocess(s) for s in out['spec']]


def predict(jobs, device=None, batch_size=64, model='iceberg', on_error='skip'):
    """jobs: iterable of (smiles, adduct, collision_energy_eV[, instrument]).
    Returns a list (same order) of (mz float32[], intensity float32[] max-normalised); unsupported / failed jobs
    give empty arrays."""
    import numpy as np
    import torch
    bootstrap()
    if device is None:
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    if model == 'iceberg':
        net, run = load_iceberg(device), _iceberg_batch
    elif model == 'glacier':
        net, run = load_glacier(device), _glacier_batch
    else:
        raise NotImplementedError(model)
    jobs = list(jobs)
    empty = (np.zeros(0, np.float32), np.zeros(0, np.float32))
    res = [empty] * len(jobs)
    prepared = []
    cache = {}
    for k, j in enumerate(jobs):
        smi, add, ce = j[0], j[1], j[2]
        inst = _instrument(j[3] if len(j) > 3 else None)
        if add not in SUPPORTED_ADDUCTS[model] or ce is None or not np.isfinite(ce):
            continue
        if smi not in cache:
            cache[smi] = _prepare(smi)
        p = cache[smi]
        if p is None:
            continue
        prepared.append((k, (p[0], p[1], add, float(ce), inst)))
    prepared.sort(key=lambda x: x[1][1])          # similar sizes together -> less padding
    i = 0
    while i < len(prepared):
        chunk = prepared[i:i + batch_size]
        # large molecules: smaller batches (GPU memory grows with atoms x max_nodes)
        big = max(c[1][1] for c in chunk)
        if big > 60 and len(chunk) > max(1, batch_size // 4):
            chunk = chunk[:max(1, batch_size // 4)]
        try:
            outs = run(net, [c[1] for c in chunk], device)
            for (k, _), o in zip(chunk, outs):
                res[k] = o
        except Exception as e:  # noqa: BLE001
            if len(chunk) == 1:
                if on_error == 'raise':
                    raise
                log(f'job failed ({chunk[0][1][0]}, {chunk[0][1][2]}): {type(e).__name__}: {str(e)[:200]}')
            else:
                if device != 'cpu' and 'out of memory' in str(e).lower():
                    torch.cuda.empty_cache()
                for c in chunk:                        # retry one by one
                    try:
                        res[c[0]] = run(net, [c[1]], device)[0]
                    except Exception as e2:  # noqa: BLE001
                        if on_error == 'raise':
                            raise
                        log(f'job failed ({c[1][0]}, {c[1][2]}): {type(e2).__name__}: {str(e2)[:200]}')
                        if device != 'cpu':
                            torch.cuda.empty_cache()
        i += len(chunk)
    return res


# ---------------------------------------------------------------------------------------------------------------
# CLI: chunked, resumable, time-budgeted
# ---------------------------------------------------------------------------------------------------------------
def _done_ids(out_dir):
    import pandas as pd
    ids = set()
    for f in sorted(out_dir.glob('part_*.parquet')):
        try:
            ids.update(pd.read_parquet(f, columns=['job_id']).job_id.tolist())
        except Exception:  # noqa: BLE001  (a half-written part from a killed run)
            f.unlink()
    return ids


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--jobs', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--device', default=None)
    ap.add_argument('--budget', type=float, default=1e9, help='seconds; stops cleanly between chunks')
    ap.add_argument('--chunk', type=int, default=2000, help='jobs per checkpointed output part')
    ap.add_argument('--bs', type=int, default=64)
    ap.add_argument('--site', default=None)
    ap.add_argument('--model', default='iceberg')
    ap.add_argument('--any-rdkit', action='store_true')
    a = ap.parse_args(argv)
    t0 = time.time()
    bootstrap(a.site, any_rdkit=a.any_rdkit)
    import numpy as np
    import pandas as pd
    import pyarrow as pa
    import pyarrow.parquet as pq
    import torch
    device = a.device or ('cuda' if torch.cuda.is_available() else 'cpu')
    out_dir = Path(a.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    jobs = pd.read_parquet(a.jobs)
    if 'instrument' not in jobs:
        jobs['instrument'] = DEFAULT_INSTRUMENT
    done = _done_ids(out_dir)
    todo = jobs[~jobs.job_id.isin(done)].reset_index(drop=True)
    meta = {'env': env_info(), 'device': device, 'n_jobs': int(len(jobs)), 'n_done_before': int(len(done)),
            'parts': [], 'status': 'running'}
    log(f'{len(jobs)} jobs, {len(done)} already done, {len(todo)} to do; device {device}; budget {a.budget:.0f}s')
    (load_glacier if a.model == 'glacier' else load_iceberg)(device)
    t_load = time.time() - t0
    n_part = len(list(out_dir.glob('part_*.parquet')))
    rate = None
    status = 'complete'
    for s in range(0, len(todo), a.chunk):
        el = time.time() - t0
        need = (min(a.chunk, len(todo) - s) / rate) if rate else 0
        if el + need > a.budget:
            status = 'budget'
            log(f'budget reached ({el:.0f}s elapsed, next chunk needs ~{need:.0f}s); stopping')
            break
        ch = todo.iloc[s:s + a.chunk]
        t1 = time.time()
        res = predict(zip(ch.smiles, ch.adduct, ch.ce, ch.instrument), device=device, batch_size=a.bs,
                      model=a.model)
        dt = time.time() - t1
        rate = len(ch) / max(dt, 1e-6)
        ok = np.array([r[0].size > 0 for r in res])
        tbl = pa.table({'job_id': pa.array(ch.job_id.to_numpy()), 'ok': pa.array(ok),
                        'mz': pa.array([r[0] for r in res], type=pa.list_(pa.float32())),
                        'it': pa.array([r[1] for r in res], type=pa.list_(pa.float32()))})
        tmp = out_dir / f'.part_{n_part:05d}.tmp'
        pq.write_table(tbl, tmp)
        tmp.rename(out_dir / f'part_{n_part:05d}.parquet')
        meta['parts'].append({'part': n_part, 'jobs': int(len(ch)), 'ok': int(ok.sum()), 'sec': round(dt, 1)})
        n_part += 1
        meta['elapsed_sec'] = round(time.time() - t0, 1)
        meta['load_sec'] = round(t_load, 1)
        (out_dir / 'meta.json').write_text(json.dumps(meta, indent=1))
        log(f'part {n_part - 1}: {len(ch)} jobs, {ok.sum()} ok, {dt:.0f}s ({rate:.1f}/s); '
            f'{s + len(ch)}/{len(todo)} done, {time.time() - t0:.0f}s elapsed')
    meta['status'] = status
    meta['elapsed_sec'] = round(time.time() - t0, 1)
    meta['load_sec'] = round(t_load, 1)
    pred_sec = sum(p['sec'] for p in meta['parts'])
    pred_n = sum(p['jobs'] for p in meta['parts'])
    meta['sec_per_1k'] = round(1000 * pred_sec / pred_n, 1) if pred_n else None
    (out_dir / 'meta.json').write_text(json.dumps(meta, indent=1))
    log(f'finished: {status}; {pred_n} jobs in {pred_sec:.0f}s ({meta["sec_per_1k"]} s / 1k)')
    return 0


if __name__ == '__main__':
    sys.exit(main())
