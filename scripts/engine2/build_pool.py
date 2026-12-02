"""Engine-2 candidate pool, built from public sources with our own code (E2 eligible rebuild).

Replaces the three candidate copies the public Engine 2 read (prvsiyan/coconut-casmi26-candidates,
sergiomalv/casmi-chebi-lmsd-structures, franciscoangulo/casmi26-pubchemlite-cc0-candidate-fingerprints) and
prvsiyan's fp_bits.npy bit selection.

Sources (all public, open licences, none NIST-derived):
  COCONUT 2.0 (2026-11 dump, CC BY 4.0) and LOTUS (Zenodo 19360665, CC0/CC BY 4.0): our rebuilt tables from
      scripts/data/build_candidate_dbs.py (kernel output homeshwarrao/casmi26-data-build: coconut/coconut.parquet,
      lotus/lotus.parquet; stereo removed, largest fragment, uncharged).
  ChEBI (CC BY 4.0)            https://ftp.ebi.ac.uk/pub/databases/chebi/SDF/chebi.sdf.gz
  LIPID MAPS LMSD (CC BY 4.0)  https://lipidmaps.org/files/?file=LMSD&ext=sdf.zip
  PubChemLite for Exposomics   Zenodo record 22953038, PubChemLite_exposomics_20260925.csv (CC BY 4.0)
  train.parquet structures (competition data; hosts: may be treated as open source).
Standardisation of ChEBI / LMSD / PubChemLite = the same as build_candidate_dbs.std_full (largest fragment,
uncharge, remove stereo, canonical SMILES, InChIKey first block, ExactMolWt) plus: drop dummy / R-group atoms,
isotope labels and carbon-free entries.

Fingerprints (two spaces, both packed uint8, row-aligned with pool.parquet, pool sorted by mass):
  fp.npy   'analog' space: RDKit Morgan r2 4096 | Morgan r3 4096 | RDKit path FP 2048 (maxPath 6) | MACCS 167
           (the bit layout prvsiyan's casmi_engine.fp_and_mass uses), restricted to bits.npy = every bit set in at
           least MIN_BIT_COUNT pool structures and unset in at least MIN_BIT_COUNT (our documented rule).
  mfp.npy  'model' space: Morgan r2 2048 (the PeakFormer fpnet2 target space, scripts/baseline/build_candidates.fp_chunk).

Usage (Kaggle CPU, internet on):
  python -I build_pool.py --coconut .../coconut.parquet --lotus .../lotus.parquet --train .../train.parquet \
      --raw /kaggle/temp/raw --out /kaggle/working/e2pool --workers 4
"""
import argparse
import datetime as dt
import gzip
import hashlib
import io
import json
import os
import time
import urllib.request
import zipfile
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

URLS = {
    'chebi': 'https://ftp.ebi.ac.uk/pub/databases/chebi/SDF/chebi.sdf.gz',
    'lmsd': 'https://lipidmaps.org/files/?file=LMSD&ext=sdf.zip',
    'pubchemlite': 'https://zenodo.org/api/records/22953038/files/PubChemLite_exposomics_20260925.csv/content',
}
MIN_BIT_COUNT = 100
MASS_RANGE = (50.0, 2000.0)
T0 = time.time()


def log(m):
    print(f'[{time.time() - T0:7.0f}s] {m}', flush=True)


def md5(path):
    h = hashlib.md5()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1 << 22), b''):
            h.update(b)
    return h.hexdigest()


def download(key, raw):
    os.makedirs(raw, exist_ok=True)
    dst = os.path.join(raw, key + {'chebi': '.sdf.gz', 'lmsd': '.sdf.zip', 'pubchemlite': '.csv'}[key])
    if not os.path.exists(dst):
        req = urllib.request.Request(URLS[key], headers={'User-Agent': 'Mozilla/5.0 (research data build)'})
        with urllib.request.urlopen(req, timeout=600) as r, open(dst + '.part', 'wb') as f:
            while True:
                b = r.read(1 << 22)
                if not b:
                    break
                f.write(b)
        os.replace(dst + '.part', dst)
    return dict(file=os.path.basename(dst), url=URLS[key], bytes=os.path.getsize(dst), md5=md5(dst),
                downloaded_utc=dt.datetime.now(dt.timezone.utc).isoformat(timespec='seconds'))


# ------------------------------------------------------------------ standardisation
def _std_mols(molblocks_or_smiles, kind):
    from rdkit import Chem, RDLogger
    from rdkit.Chem import Descriptors
    from rdkit.Chem.MolStandardize import rdMolStandardize
    RDLogger.DisableLog('rdApp.*')
    lfc = rdMolStandardize.LargestFragmentChooser()
    unc = rdMolStandardize.Uncharger()
    out = []
    for x in molblocks_or_smiles:
        try:
            mol = Chem.MolFromMolBlock(x) if kind == 'molblock' else Chem.MolFromSmiles(x)
            if mol is None:
                raise ValueError
            if any(a.GetAtomicNum() == 0 or a.GetIsotope() for a in mol.GetAtoms()):
                raise ValueError
            mol = unc.uncharge(lfc.choose(mol))
            if not any(a.GetAtomicNum() == 6 for a in mol.GetAtoms()):
                raise ValueError
            Chem.RemoveStereochemistry(mol)
            ik = Chem.MolToInchiKey(mol)
            if not ik:
                raise ValueError
            out.append((Chem.MolToSmiles(mol), ik[:14], Descriptors.ExactMolWt(mol)))
        except Exception:  # noqa: BLE001
            out.append((None, None, np.nan))
    return out


def _job(args):
    return _std_mols(*args)


def std_parallel(items, kind, workers, chunk=4000):
    jobs = [(items[i:i + chunk], kind) for i in range(0, len(items), chunk)]
    with ProcessPoolExecutor(workers) as ex:
        res = [x for part in ex.map(_job, jobs) for x in part]
    return pd.DataFrame(res, columns=['smiles', 'ik14', 'mass'])


def sdf_blocks(fh):
    buf = []
    for line in io.TextIOWrapper(fh, encoding='utf-8', errors='replace'):
        if line.startswith('$$$$'):
            yield ''.join(buf)
            buf = []
        else:
            buf.append(line)


def molblock_only(block):
    i = block.find('M  END')
    return block[:i + 6] if i >= 0 else block


def load_sdf(key, path, workers):
    if key == 'chebi':
        fh = gzip.open(path, 'rb')
    else:
        z = zipfile.ZipFile(path)
        name = [n for n in z.namelist() if n.lower().endswith('.sdf')][0]
        fh = z.open(name)
    blocks = [molblock_only(b) for b in sdf_blocks(fh)]
    log(f'{key}: {len(blocks):,} SDF records')
    df = std_parallel(blocks, 'molblock', workers)
    return df


def load_pubchemlite(path, workers):
    raw = pd.read_csv(path, usecols=lambda c: c.lower() in ('smiles', 'identifier'), dtype=str)
    col = [c for c in raw.columns if c.lower() == 'smiles'][0]
    log(f'pubchemlite: {len(raw):,} rows')
    return std_parallel(raw[col].fillna('').tolist(), 'smiles', workers)


# ------------------------------------------------------------------ fingerprints
def _fp_chunk(smiles):
    from rdkit import Chem, RDLogger
    from rdkit.Chem import MACCSkeys, rdFingerprintGenerator
    from rdkit.Chem.Descriptors import ExactMolWt
    RDLogger.DisableLog('rdApp.*')
    m2 = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=4096)
    m3 = rdFingerprintGenerator.GetMorganGenerator(radius=3, fpSize=4096)
    rk = rdFingerprintGenerator.GetRDKitFPGenerator(fpSize=2048, maxPath=6)
    mm = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    n = len(smiles)
    full = np.zeros((n, 10407), np.uint8)
    mfp = np.zeros((n, 256), np.uint8)
    ok = np.zeros(n, bool)
    mass = np.full(n, np.nan)
    for i, s in enumerate(smiles):
        try:
            m = Chem.MolFromSmiles(s)
            if m is None:
                continue
            full[i] = np.concatenate([m2.GetFingerprintAsNumPy(m).astype(np.uint8),
                                      m3.GetFingerprintAsNumPy(m).astype(np.uint8),
                                      rk.GetFingerprintAsNumPy(m).astype(np.uint8),
                                      np.array(MACCSkeys.GenMACCSKeys(m), dtype=np.uint8)])
            mfp[i] = np.packbits(mm.GetFingerprintAsNumPy(m).astype(np.uint8))
            mass[i] = ExactMolWt(m)
            ok[i] = True
        except Exception:  # noqa: BLE001
            pass
    return np.packbits(full, axis=1), mfp, ok, mass, full.sum(0, dtype=np.int64)


def fingerprints(smiles, workers, chunk=5000):
    jobs = [smiles[i:i + chunk] for i in range(0, len(smiles), chunk)]
    F, M, OK, MS = [], [], [], []
    cnt = np.zeros(10407, np.int64)
    with ProcessPoolExecutor(workers) as ex:
        for k, (f, m, ok, ms, c) in enumerate(ex.map(_fp_chunk, jobs)):
            F.append(f); M.append(m); OK.append(ok); MS.append(ms); cnt += c
            if k % 40 == 0:
                log(f'  fingerprints {min((k + 1) * chunk, len(smiles)):,}/{len(smiles):,}')
    return np.concatenate(F), np.concatenate(M), np.concatenate(OK), np.concatenate(MS), cnt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--coconut', required=True)
    ap.add_argument('--lotus', required=True)
    ap.add_argument('--train', required=True)
    ap.add_argument('--raw', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--workers', type=int, default=os.cpu_count() or 4)
    ap.add_argument('--skip', nargs='*', default=[], help='external sources to skip (chebi lmsd pubchemlite)')
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    manifest = dict(sources={}, rule=dict(min_bit_count=MIN_BIT_COUNT, mass_range=MASS_RANGE))
    import rdkit
    manifest['rdkit'] = rdkit.__version__

    parts = []
    tr = pd.read_parquet(a.train, columns=['inchikey14', 'normalized_smiles']).dropna()
    tr = tr.drop_duplicates('inchikey14').rename(columns={'inchikey14': 'ik14', 'normalized_smiles': 'smiles'})
    tr['src'] = 'train'
    parts.append(tr[['smiles', 'ik14', 'src']])
    log(f'train structures {len(tr):,}')
    for key, path in (('coconut', a.coconut), ('lotus', a.lotus)):
        d = pd.read_parquet(path, columns=['smiles', 'ik14'])
        d['src'] = key
        parts.append(d)
        manifest['sources'][key] = dict(path=path, rows=len(d), md5=md5(path))
        log(f'{key} {len(d):,}')
    for key in ('chebi', 'lmsd', 'pubchemlite'):
        if key in a.skip:
            continue
        try:
            info = download(key, a.raw)
            p = os.path.join(a.raw, info['file'])
            d = load_pubchemlite(p, a.workers) if key == 'pubchemlite' else load_sdf(key, p, a.workers)
            n_in = len(d)
            d = d.dropna(subset=['ik14']).drop_duplicates('ik14')
            d['src'] = key
            parts.append(d[['smiles', 'ik14', 'src']])
            info.update(records=n_in, standardised_unique=len(d))
            manifest['sources'][key] = info
            log(f'{key}: {n_in:,} records -> {len(d):,} unique standardised structures')
        except Exception as e:  # noqa: BLE001 - a dead mirror must not kill the build; recorded in the manifest
            manifest['sources'][key] = dict(url=URLS[key], error=repr(e))
            log(f'!! {key} failed: {e!r}')
    allp = pd.concat(parts, ignore_index=True)
    order = {'train': 0, 'coconut': 1, 'lotus': 2, 'chebi': 3, 'lmsd': 4, 'pubchemlite': 5}
    srcmask = allp.groupby('ik14').src.agg(lambda s: int(sum(1 << order[x] for x in set(s))))
    allp = allp.drop_duplicates('ik14', keep='first').set_index('ik14')
    allp['srcmask'] = srcmask.reindex(allp.index).values.astype(np.int64)
    allp = allp.reset_index()
    allp['in_train'] = (allp.srcmask & 1) > 0
    allp['in_ext'] = (allp.srcmask & ~1) > 0
    log(f'union {len(allp):,} structures (train {int(allp.in_train.sum()):,}, external {int(allp.in_ext.sum()):,})')

    F, MF, OK, MASS, cnt = fingerprints(allp.smiles.tolist(), a.workers)
    keep = OK & np.isfinite(MASS) & (allp.in_train.values | ((MASS >= MASS_RANGE[0]) & (MASS <= MASS_RANGE[1])))
    n = int(keep.sum())
    bits = np.where((cnt >= MIN_BIT_COUNT) & (cnt <= len(allp) - MIN_BIT_COUNT))[0].astype(np.int64)
    log(f'kept {n:,} structures; analog bits {len(bits):,} of 10407 '
        f'(m2 {int((bits < 4096).sum())}, m3 {int(((bits >= 4096) & (bits < 8192)).sum())}, '
        f'rk {int(((bits >= 8192) & (bits < 10240)).sum())}, maccs {int((bits >= 10240).sum())})')
    idx = np.where(keep)[0]
    o = idx[np.argsort(MASS[idx], kind='mergesort')]
    nbp = (len(bits) + 7) // 8
    fp = np.zeros((len(o), nbp), np.uint8)
    for s in range(0, len(o), 50000):
        blk = np.unpackbits(F[o[s:s + 50000]], axis=1)[:, :10407][:, bits]
        fp[s:s + 50000] = np.packbits(blk, axis=1)
    pool = allp.iloc[o][['smiles', 'ik14', 'srcmask', 'in_train', 'in_ext']].reset_index(drop=True)
    pool['mass'] = MASS[o]
    pool.to_parquet(os.path.join(a.out, 'pool.parquet'), index=False)
    np.save(os.path.join(a.out, 'fp.npy'), fp)
    np.save(os.path.join(a.out, 'mfp.npy'), MF[o])
    np.save(os.path.join(a.out, 'bits.npy'), bits)
    manifest.update(rows=len(pool), n_bits=int(len(bits)), src_order=order,
                    by_src={k: int(((pool.srcmask.values.astype(np.int64) >> v) & 1).sum()) for k, v in order.items()},
                    built_utc=dt.datetime.now(dt.timezone.utc).isoformat(timespec='seconds'))
    json.dump(manifest, open(os.path.join(a.out, 'manifest.json'), 'w'), indent=2)
    log(f'done: {json.dumps(manifest)[:2000]}')


if __name__ == '__main__':
    main()
