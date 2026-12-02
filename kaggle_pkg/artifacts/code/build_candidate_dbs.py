"""Rebuild the candidate-structure tables used by the pipeline from the official upstream downloads.

Why this exists
---------------
The pipeline reads three external candidate tables (see scripts/baseline/build_candidates.py and
build_pubchem_ext.py):

  data/external/coconut/coconut_pure_shard_01.parquet     (copied from Kaggle rishavae/casmi-2026-candidate-database)
  data/external/pubchem/pubchem_pure_shard_0[1-8].parquet (copied from Kaggle rishavae/casmi-2026-candidate-database)
  data/external/lotus/candidates_lotus.parquet            (copied from Kaggle qwertykeypadapple/casmi26-lotus-candidates)

Neither Kaggle dataset ships its generation code. The hosts ruled that intermediates need the code that generates
them and must be "fully provenanced to their data" (forum #751373, #753662, #754610; research/discussion_synthesis.md
section 1.3). This script regenerates equivalent tables from the official sources, records download dates and
checksums in a manifest, and can compare its output with the Kaggle copies.

Sources (all free, public, open licences; none is NIST-derived)
---------------------------------------------------------------
  COCONUT 2.0   Zenodo record 13692394, coconut-09-2024.csv.zip (CC BY 4.0)  [what rishavae lists as its source]
                or a monthly dump from https://coconut.naturalproducts.net/download, e.g.
                https://coconut.s3.uni-jena.de/prod/downloads/2026-11/coconut_csv_lite-11-2026.zip  (--coconut-url)
  LOTUS         Zenodo record 19360665, 260413_frozen_metadata.csv.gz (CC BY 4.0 on Zenodo; LOTUS/Wikidata data CC0)
  PubChem       https://ftp.ncbi.nlm.nih.gov/pubchem/Compound/Extras/ (public domain / NCBI terms):
                CID-SMILES.gz (~1.5 GB), CID-Mass.gz (~1.4 GB), optionally CID-PMID.gz (~0.3 GB),
                CID-Patent.gz (~6.6 GB) for the subset selection.
  train.parquet (competition data) is used only to subtract structures that already have training spectra
                (the 'pure' shards contain none of the 275,810 train InChIKey14s; the pipeline adds them back).

Processing (mirrors what the Kaggle copies contain; verified against them, see research/compliance_audit.md)
-----------------------------------------------------------------------------------------------------------
  'pure' mode  (COCONUT, PubChem; reproduces the rishavae shard format)
      RDKit parse -> canonical isomeric SMILES of the whole record (salts are NOT stripped: ~0.6 % of COCONUT and
      ~3-5 % of PubChem rows contain '.'), inchikey14 = MolToInchiKey(mol)[:14], exact_mass = ExactMolWt(mol),
      keep 100 <= exact_mass <= 1200, deduplicate on inchikey14 (first occurrence in source order),
      remove train inchikey14s; PubChem additionally removes COCONUT inchikey14s.
      Columns: smiles, inchikey14, exact_mass, ik14 (= inchikey14).
      NOTE: the rishavae description claims salt stripping and an 8-75 heavy-atom filter; the shipped data obeys
      neither (heavy atoms 1-90). Use --min-ha/--max-ha only if you want the documented rather than the shipped
      behaviour.
  'lotus' mode (reproduces qwertykeypadapple's README):
      structure_smiles_2D -> RDKit parse, remove stereo, largest fragment, neutralise, canonical SMILES; formula,
      monoisotopic_mass = ExactMolWt, inchikey14; keep 100-1500 Da; deduplicate on inchikey14 (first occurrence);
      sort by mass. Columns: smiles, inchikey14, formula, monoisotopic_mass, source.

PubChem subset: the rishavae PubChem slice (17,595,828 rows) is described only as "bio-active small molecules";
its selection rule is unpublished and cannot be reproduced exactly. --pubchem-select chooses an explicit rule:
  all              every PubChem CID in the mass window (~100M+ rows; large)
  pmid             CIDs with >=1 PubMed link (CID-PMID.gz)
  patent           CIDs with >=1 patent link (CID-Patent.gz)
  pmid_or_patent   union of the two (default)
  file:<path>      CIDs listed one per line in <path>
Run `compare` afterwards to measure the overlap with the rishavae shards, then FREEZE the chosen rule and the
download date in the manifest; the final submission must use the rebuilt tables (and a ranker refit on them).

Usage (run from the project root; downloads go to data/raw/, which is git-ignored)
------------------------------------------------------------------------------------
  python -I scripts/data/build_candidate_dbs.py download --what coconut lotus          # ~180 MB
  python -I scripts/data/build_candidate_dbs.py download --what pubchem                # ~3 GB (+ PMID/Patent)
  python -I scripts/data/build_candidate_dbs.py coconut  --out data/external_rebuilt/coconut
  python -I scripts/data/build_candidate_dbs.py lotus    --out data/external_rebuilt/lotus
  python -I scripts/data/build_candidate_dbs.py pubchem  --out data/external_rebuilt/pubchem \
          --coconut data/external_rebuilt/coconut/coconut_pure_shard_01.parquet --pubchem-select pmid_or_patent
  python -I scripts/data/build_candidate_dbs.py compare  --new data/external_rebuilt --ref data/external

'full' modes (preferred; ALL structures kept, train structures flagged with in_train instead of removed):
  python -I scripts/data/build_candidate_dbs.py download --what coconut_latest lotus
  python -I scripts/data/build_candidate_dbs.py coconut_full   # -> data/external_rebuilt/coconut/coconut.parquet
  python -I scripts/data/build_candidate_dbs.py lotus_full     # -> data/external_rebuilt/lotus/lotus.parquet
  Standardisation (std_full): largest fragment, neutralise, remove stereo, canonical SMILES,
  ik14 = MolToInchiKey[:14], mass = ExactMolWt, 100-1600 Da, dedupe on ik14 (representative = lowest source id).
  Columns: smiles, ik14, mass, in_train + source id and organism/reference counts. coconut_full uses the newest
  monthly dump (URLS['coconut_latest']); --zenodo uses the frozen 09-2024 Zenodo record instead.

To switch the pipeline to the rebuilt tables, copy data/external_rebuilt/* over data/external/* (same file
names and columns) and re-run the stages listed in scripts/reproduce_all.md.
Expected cost (12-core desktop): COCONUT ~3 min, LOTUS ~3 min, PubChem 'pmid_or_patent' ~1-3 h CPU, ~15 GB disk.
"""
from __future__ import annotations

import argparse
import datetime as dt
import gzip
import hashlib
import io
import json
import os
import shutil
import sys
import time
import urllib.request
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path(os.environ.get('CASMI_ROOT', Path(__file__).resolve().parents[2]))
DATA = ROOT / 'data'
RAW = DATA / 'raw'
MANIFEST = RAW / 'manifest.json'

URLS = {
    'coconut': 'https://zenodo.org/api/records/13692394/files/coconut-09-2024.csv.zip/content',
    'lotus': 'https://zenodo.org/api/records/19360665/files/260413_frozen_metadata.csv.gz/content',
    # newest monthly COCONUT 2.0 full CSV dump listed on https://coconut.naturalproducts.net/download
    # (verified 2026-11-09; S3 Last-Modified 2026-11-01). Older months are not kept online, so the manifest
    # md5 is the reproducibility anchor; Zenodo 13692394 ('coconut') is the permanent fallback.
    'coconut_latest': 'https://coconut.s3.uni-jena.de/prod/downloads/2026-11/coconut_csv-11-2026.zip',
    'pubchem_smiles': 'https://ftp.ncbi.nlm.nih.gov/pubchem/Compound/Extras/CID-SMILES.gz',
    'pubchem_mass': 'https://ftp.ncbi.nlm.nih.gov/pubchem/Compound/Extras/CID-Mass.gz',
    'pubchem_pmid': 'https://ftp.ncbi.nlm.nih.gov/pubchem/Compound/Extras/CID-PMID.gz',
    'pubchem_patent': 'https://ftp.ncbi.nlm.nih.gov/pubchem/Compound/Extras/CID-Patent.gz',
    'pubchem_inchikey': 'https://ftp.ncbi.nlm.nih.gov/pubchem/Compound/Extras/CID-InChI-Key.gz',
}
FILENAMES = {
    'coconut': 'coconut-09-2024.csv.zip', 'coconut_latest': 'coconut_csv-11-2026.zip', 'lotus': '260413_frozen_metadata.csv.gz',
    'pubchem_smiles': 'CID-SMILES.gz', 'pubchem_mass': 'CID-Mass.gz',
    'pubchem_pmid': 'CID-PMID.gz', 'pubchem_patent': 'CID-Patent.gz', 'pubchem_inchikey': 'CID-InChI-Key.gz',
}
GROUPS = {'coconut': ['coconut'], 'coconut_latest': ['coconut_latest'], 'lotus': ['lotus'],
          'pubchem': ['pubchem_smiles', 'pubchem_mass', 'pubchem_pmid', 'pubchem_patent'],
          'pubchem_full': ['pubchem_smiles', 'pubchem_mass', 'pubchem_inchikey']}
SHARD_ROWS = 2_500_000


def log(msg):
    print(f'[{time.strftime("%H:%M:%S")}] {msg}', flush=True)


# ------------------------------------------------------------------------------------------- download + manifest
def md5sum(path, block=1 << 22):
    h = hashlib.md5()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(block), b''):
            h.update(b)
    return h.hexdigest()


def load_manifest():
    return json.loads(MANIFEST.read_text()) if MANIFEST.exists() else {}


def save_manifest(m):
    RAW.mkdir(parents=True, exist_ok=True)
    MANIFEST.write_text(json.dumps(m, indent=2, sort_keys=True))


def download(key, url=None):
    """Download one upstream file into data/raw/ (skipped if present) and record url, size, md5, date."""
    custom = url is not None and url != URLS[key]
    url = url or URLS[key]
    name = url.rstrip('/').split('/')[-1] if custom else FILENAMES[key]
    dst = RAW / name
    RAW.mkdir(parents=True, exist_ok=True)
    fresh = not dst.exists()
    last_mod = None
    if fresh:
        log(f'{key}: downloading {url}')
        tmp = dst.with_suffix(dst.suffix + '.part')
        for attempt in range(20):                  # resumable: continue a partial .part file with an HTTP Range
            have = tmp.stat().st_size if tmp.exists() else 0
            req = urllib.request.Request(url, headers={'Range': f'bytes={have}-'} if have else {})
            try:
                with urllib.request.urlopen(req, timeout=120) as r:
                    total = int(r.headers.get('Content-Length', 0)) + (have if r.status == 206 else 0)
                    with open(tmp, 'ab' if r.status == 206 else 'wb') as f:
                        shutil.copyfileobj(r, f, length=1 << 22)
                if not total or tmp.stat().st_size == total:
                    break
            except OSError as e:
                if getattr(e, 'code', None) == 416:   # range not satisfiable -> already complete
                    break
                log(f'{key}: attempt {attempt} interrupted at {tmp.stat().st_size if tmp.exists() else 0} B ({e}); resuming')
                time.sleep(10)
        else:
            raise RuntimeError(f'{key}: download did not complete')
        tmp.replace(dst)
    else:
        log(f'{key}: exists {dst} ({dst.stat().st_size / 1e6:.0f} MB), skipping download')
    digest = md5sum(dst)
    if url.startswith('https://ftp.ncbi.nlm.nih.gov/'):
        try:
            with urllib.request.urlopen(url + '.md5') as r:
                ref = r.read().decode().split()[0]
            if ref != digest:
                log(f'{key}: WARNING md5 {digest} != upstream {ref} (upstream file was updated since download)')
        except OSError as e:
            log(f'{key}: could not fetch upstream md5 ({e})')
    m = load_manifest()
    prev = m.get(key, {})
    when = prev['downloaded_utc'] if (not fresh and prev.get('md5') == digest and prev.get('downloaded_utc'))         else dt.datetime.now(dt.timezone.utc).isoformat(timespec='seconds')
    m[key] = {'url': url, 'file': dst.name, 'bytes': dst.stat().st_size, 'md5': digest, 'downloaded_utc': when}
    if last_mod or prev.get('upstream_last_modified'):
        m[key]['upstream_last_modified'] = last_mod or prev['upstream_last_modified']
    save_manifest(m)
    log(f'{key}: md5 {digest}')
    return dst


# ------------------------------------------------------------------------------------------------ standardisers
def _rdkit():
    from rdkit import Chem, RDLogger
    from rdkit.Chem import Descriptors, rdMolDescriptors
    from rdkit.Chem.MolStandardize import rdMolStandardize
    RDLogger.DisableLog('rdApp.*')
    return Chem, Descriptors, rdMolDescriptors, rdMolStandardize


def std_pure(smiles, min_ha=None, max_ha=None):
    """rishavae-format record: (smiles, inchikey14, exact_mass) per input, None where unparseable / filtered."""
    Chem, Descriptors, _, _ = _rdkit()
    out_s, out_k, out_m = [], [], []
    for s in smiles:
        mol = Chem.MolFromSmiles(s) if isinstance(s, str) and s else None
        if mol is None:
            out_s.append(None); out_k.append(None); out_m.append(np.nan)
            continue
        ha = mol.GetNumHeavyAtoms()
        if (min_ha is not None and ha < min_ha) or (max_ha is not None and ha > max_ha):
            out_s.append(None); out_k.append(None); out_m.append(np.nan)
            continue
        ik = Chem.MolToInchiKey(mol)
        out_s.append(Chem.MolToSmiles(mol)); out_k.append(ik[:14] if ik else None)
        out_m.append(Descriptors.ExactMolWt(mol))
    return out_s, out_k, out_m


def _std_pure_job(args):
    return std_pure(*args)


def run_pure(smiles, workers, min_ha=None, max_ha=None, chunk=20000):
    """std_pure over a list in parallel; order-preserving. Returns (smiles, ik14, mass) lists/array."""
    jobs = [(smiles[i:i + chunk], min_ha, max_ha) for i in range(0, len(smiles), chunk)]
    with ProcessPoolExecutor(workers) as ex:
        res = list(ex.map(_std_pure_job, jobs))
    return ([x for r in res for x in r[0]], [x for r in res for x in r[1]],
            np.asarray([x for r in res for x in r[2]], np.float64))


def std_lotus(smiles):
    """qwertykeypadapple-format record: (smiles, inchikey14, formula, mass)."""
    Chem, Descriptors, rdMolDescriptors, rdMolStandardize = _rdkit()
    lfc = rdMolStandardize.LargestFragmentChooser()
    unc = rdMolStandardize.Uncharger()
    res = []
    for s in smiles:
        mol = Chem.MolFromSmiles(s) if isinstance(s, str) and s else None
        if mol is None:
            res.append((None, None, None, np.nan))
            continue
        Chem.RemoveStereochemistry(mol)
        mol = unc.uncharge(lfc.choose(mol))
        ik = Chem.MolToInchiKey(mol)
        res.append((Chem.MolToSmiles(mol), ik[:14] if ik else None, rdMolDescriptors.CalcMolFormula(mol),
                    Descriptors.ExactMolWt(mol)))
    return res


def parallel(fn, items, workers, chunk=20000):
    parts = [items[i:i + chunk] for i in range(0, len(items), chunk)]
    with ProcessPoolExecutor(workers) as ex:      # ex.map keeps input order -> deterministic output
        return list(ex.map(fn, parts))


def train_ik14():
    t = pq.read_table(DATA / 'train.parquet', columns=['inchikey14'])
    return set(t.column(0).unique().to_pylist())


# ------------------------------------------------------------------------------------------------------ COCONUT
def read_coconut_smiles(path):
    with zipfile.ZipFile(path) as z:
        name = next(n for n in z.namelist() if n.endswith('.csv'))
        with z.open(name) as f:
            df = pd.read_csv(f, usecols=lambda c: c in ('canonical_smiles', 'identifier'), dtype=str)
    return df['canonical_smiles'].tolist()


def build_coconut(a):
    src = Path(a.coconut_file) if a.coconut_file else download('coconut', a.coconut_url)
    smiles = read_coconut_smiles(src)
    log(f'COCONUT rows {len(smiles)}')
    s, k, m = run_pure(smiles, a.workers, a.min_ha, a.max_ha)
    df = pd.DataFrame({'smiles': s, 'inchikey14': k, 'exact_mass': m})
    n0 = len(df)
    df = df.dropna(subset=['smiles', 'inchikey14'])
    n1 = len(df)
    df = df[df.exact_mass.between(a.min_mass, a.max_mass)]
    n2 = len(df)
    df = df.drop_duplicates('inchikey14', keep='first')
    n3 = len(df)
    if not a.keep_train:
        df = df[~df.inchikey14.isin(train_ik14())]
    df['ik14'] = df['inchikey14']
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pandas(df.reset_index(drop=True), preserve_index=False),
                   out / 'coconut_pure_shard_01.parquet')
    stats = {'source': str(src), 'rows_in': n0, 'parsed': n1, 'in_mass_window': n2, 'unique_ik14': n3, 'final': len(df)}
    (out / 'build_stats.json').write_text(json.dumps(stats, indent=2))
    log(f'COCONUT done {stats}')


# -------------------------------------------------------------------------------------------------------- LOTUS
def build_lotus(a):
    src = Path(a.lotus_file) if a.lotus_file else download('lotus', a.lotus_url)
    df = pd.read_csv(src, usecols=['structure_smiles_2D'], dtype=str)
    smiles = df.structure_smiles_2D.tolist()
    log(f'LOTUS rows {len(smiles)}')
    res = [x for part in parallel(std_lotus, smiles, a.workers) for x in part]
    df = pd.DataFrame(res, columns=['smiles', 'inchikey14', 'formula', 'monoisotopic_mass'])
    n0 = len(df)
    bad = int(df.smiles.isna().sum())
    df = df.dropna(subset=['smiles', 'inchikey14'])
    inwin = df.monoisotopic_mass.between(100, 1500)
    n_mass = int((~inwin).sum())
    df = df[inwin]
    n_before = len(df)
    df = df.drop_duplicates('inchikey14', keep='first')
    df = df.sort_values('monoisotopic_mass', kind='stable').reset_index(drop=True)
    df['source'] = 'LOTUS'
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out / 'candidates_lotus.parquet', index=False)
    stats = {'source': str(src), 'rows_in': n0, 'unparseable': bad, 'dropped_mass': n_mass,
             'dropped_duplicate_ik14': n_before - len(df), 'final': len(df)}
    (out / 'build_stats.json').write_text(json.dumps(stats, indent=2))
    log(f'LOTUS done {stats}')


# ------------------------------------------------------------------------------- 'full' modes (all structures)
# Standardisation shared by coconut_full / lotus_full, consistent with the competition labels: train.parquet's
# inchikey14 equals MolToInchiKey(MolFromSmiles(normalized_smiles))[:14] for 100 % of a 2,000-structure sample.
#   parse SMILES -> largest fragment -> neutralise (Uncharger) -> remove stereo -> canonical SMILES (no stereo),
#   ik14 = MolToInchiKey(mol)[:14], mass = ExactMolWt(mol); keep min_mass <= mass <= max_mass; dedupe on ik14.
# (scripts/casmi_metric.py additionally tautomer-canonicalises before keying; that changes the key for ~1.5 % of
#  train structures. Validation scorers that run candidate SMILES through the metric are unaffected.)
def std_full(smiles):
    """-> list of (smiles, ik14, mass) per input; (None, None, nan) where RDKit fails."""
    Chem, Descriptors, _, rdMolStandardize = _rdkit()
    lfc = rdMolStandardize.LargestFragmentChooser()
    unc = rdMolStandardize.Uncharger()
    res = []
    for s in smiles:
        try:
            mol = Chem.MolFromSmiles(s) if isinstance(s, str) and s else None
            if mol is None:
                raise ValueError
            mol = unc.uncharge(lfc.choose(mol))
            Chem.RemoveStereochemistry(mol)
            ik = Chem.MolToInchiKey(mol)
            if not ik:
                raise ValueError
            res.append((Chem.MolToSmiles(mol), ik[:14], Descriptors.ExactMolWt(mol)))
        except Exception:                         # noqa: BLE001 - one bad record must not stop the build
            res.append((None, None, np.nan))
    return res


def standardise_unique(smiles, workers):
    """Standardise each distinct input SMILES once; returns a DataFrame indexed by the input SMILES."""
    uniq = pd.unique(pd.Series(smiles).dropna())
    log(f'standardising {len(uniq)} unique SMILES with {workers} workers')
    res = [x for part in parallel(std_full, list(uniq), workers, chunk=5000) for x in part]
    return pd.DataFrame(res, columns=['smiles', 'ik14', 'mass'], index=uniq)


def _finish_full(df, a, out_name, extra_stats):
    """df: one row per ik14 with smiles, ik14, mass + provenance columns. Adds in_train, sorts by mass, writes."""
    tr = train_ik14()
    df['in_train'] = df.ik14.isin(tr)
    df = df.sort_values(['mass', 'ik14'], kind='stable').reset_index(drop=True)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out / out_name, index=False)
    import rdkit
    stats = dict(extra_stats, final=len(df), in_train=int(df.in_train.sum()), train_ik14_total=len(tr),
                 mass_window=[a.min_mass, a.max_mass], rdkit=rdkit.__version__,
                 built_utc=dt.datetime.now(dt.timezone.utc).isoformat(timespec='seconds'))
    (out / f'{Path(out_name).stem}_build_stats.json').write_text(json.dumps(stats, indent=2))
    log(f'done {out / out_name}: {stats}')


def _nunique_pipe(series):
    """Number of distinct '|'-separated tokens over all values of a group."""
    toks = set()
    for v in series.dropna():
        toks.update(t for t in v.split('|') if t)
    return len(toks)


def build_coconut_full(a):
    key = 'coconut' if a.zenodo else 'coconut_latest'
    src = Path(a.coconut_file) if a.coconut_file else download(key, a.coconut_url)
    with zipfile.ZipFile(src) as z:
        name = next(n for n in z.namelist() if n.endswith('.csv'))
        with z.open(name) as f:
            raw = pd.read_csv(f, usecols=lambda c: c in ('identifier', 'canonical_smiles', 'name', 'annotation_level',
                                                        'organisms', 'collections', 'dois'), dtype=str)
    n0 = len(raw)
    log(f'COCONUT {src.name}: {n0} rows')
    std = standardise_unique(raw.canonical_smiles.tolist(), a.workers)
    raw = raw.join(std, on='canonical_smiles')
    n_bad = int(raw.ik14.isna().sum())
    raw = raw.dropna(subset=['ik14'])
    inwin = raw.mass.between(a.min_mass, a.max_mass)
    n_out = int((~inwin).sum())
    raw = raw[inwin].copy()
    # deterministic representative per ik14: lowest CNP number (identifier like 'CNP0123456.2')
    raw['_num'] = raw.identifier.str.extract(r'CNP(\d+)', expand=False).astype(float)
    raw = raw.sort_values(['ik14', '_num'], kind='stable')
    g = raw.groupby('ik14', sort=False)
    df = g.agg(smiles=('smiles', 'first'), mass=('mass', 'first'), coconut_id=('identifier', 'first'),
               n_coconut_records=('identifier', 'size')).reset_index()
    for col, outc in (('organisms', 'n_organisms'), ('dois', 'n_dois'), ('collections', 'n_collections')):
        if col in raw:
            df[outc] = g[col].agg(_nunique_pipe).to_numpy().astype(np.int32)
    if 'name' in raw:
        df['has_name'] = g['name'].agg(lambda x: x.notna().any()).to_numpy()
    if 'annotation_level' in raw:
        raw['annotation_level'] = pd.to_numeric(raw.annotation_level, errors='coerce')
        df['annotation_level'] = g['annotation_level'].max().to_numpy().astype(np.float32)
    df['n_coconut_records'] = df.n_coconut_records.astype(np.int32)
    df = df[['smiles', 'ik14', 'mass'] + [c for c in df.columns if c not in ('smiles', 'ik14', 'mass')]]
    _finish_full(df, a, 'coconut.parquet', {
        'source': src.name, 'manifest': load_manifest().get(key), 'rows_in': n0, 'unique_smiles': len(std),
        'unparseable_rows': n_bad, 'outside_mass_window_rows': n_out, 'rows_in_window': len(raw)})


def build_lotus_full(a):
    src = Path(a.lotus_file) if a.lotus_file else download('lotus', a.lotus_url)
    raw = pd.read_csv(src, usecols=['structure_wikidata', 'structure_smiles', 'organism_wikidata',
                                    'reference_wikidata'], dtype=str)
    n0 = len(raw)
    log(f'LOTUS {src.name}: {n0} structure-organism-reference rows')
    std = standardise_unique(raw.structure_smiles.tolist(), a.workers)
    raw = raw.join(std, on='structure_smiles')
    n_bad = int(raw.ik14.isna().sum())
    raw = raw.dropna(subset=['ik14'])
    inwin = raw.mass.between(a.min_mass, a.max_mass)
    n_out = int((~inwin).sum())
    raw = raw[inwin].copy()
    raw['_q'] = raw.structure_wikidata.str.extract(r'Q(\d+)', expand=False).astype(float)
    raw = raw.sort_values(['ik14', '_q'], kind='stable')
    g = raw.groupby('ik14', sort=False)
    df = g.agg(smiles=('smiles', 'first'), mass=('mass', 'first'),
               wikidata_id=('structure_wikidata', 'first'),
               n_wikidata_structures=('structure_wikidata', 'nunique'),
               n_organisms=('organism_wikidata', 'nunique'),
               n_references=('reference_wikidata', 'nunique'),
               n_pairs=('structure_wikidata', 'size')).reset_index()
    df['wikidata_id'] = df.wikidata_id.str.rsplit('/', n=1).str[-1]
    for c in ('n_wikidata_structures', 'n_organisms', 'n_references', 'n_pairs'):
        df[c] = df[c].astype(np.int32)
    df = df[['smiles', 'ik14', 'mass'] + [c for c in df.columns if c not in ('smiles', 'ik14', 'mass')]]
    _finish_full(df, a, 'lotus.parquet', {
        'source': src.name, 'manifest': load_manifest().get('lotus'), 'rows_in': n0,
        'unique_smiles': len(std), 'unparseable_rows': n_bad, 'outside_mass_window_rows': n_out,
        'rows_in_window': len(raw)})


# ------------------------------------------------------------------------------------------------------ PubChem
def read_cid_set(path, col=0):
    """Unique CIDs (int64) from a tab-separated PubChem Extras file, streamed."""
    cids = []
    with gzip.open(path, 'rt') as f:
        for chunk in pd.read_csv(f, sep='\t', header=None, usecols=[col], dtype=np.int64, chunksize=5_000_000):
            cids.append(np.unique(chunk[col].to_numpy()))
    return np.unique(np.concatenate(cids)) if cids else np.zeros(0, np.int64)


def select_cids(rule):
    if rule == 'all':
        return None
    if rule.startswith('file:'):
        return np.unique(np.loadtxt(rule[5:], dtype=np.int64))
    sets = []
    if rule in ('pmid', 'pmid_or_patent'):
        sets.append(read_cid_set(download('pubchem_pmid')))
    if rule in ('patent', 'pmid_or_patent'):
        sets.append(read_cid_set(download('pubchem_patent')))
    if not sets:
        raise ValueError(rule)
    return np.unique(np.concatenate(sets))


def iter_pubchem(smiles_path, mass_path, lo, hi, keep, block=2_000_000):
    """Stream (cid, smiles) for CIDs whose PubChem exact mass is in [lo, hi] (and in `keep`, if given).
    CID-SMILES.gz and CID-Mass.gz are both sorted by CID; they are joined block-wise on CID."""
    fs, fm = gzip.open(smiles_path, 'rt'), gzip.open(mass_path, 'rt')
    rs = pd.read_csv(fs, sep='\t', header=None, names=['cid', 'smiles'], dtype={'cid': np.int64, 'smiles': str},
                     chunksize=block, quoting=3)
    rm = pd.read_csv(fm, sep='\t', header=None, names=['cid', 'formula', 'mono', 'exact'], usecols=['cid', 'exact'],
                     dtype={'cid': np.int64, 'exact': np.float64}, chunksize=block, quoting=3)
    mass_buf = pd.DataFrame(columns=['cid', 'exact'])
    for s in rs:
        hi_cid = int(s.cid.iloc[-1])
        while len(mass_buf) == 0 or int(mass_buf.cid.iloc[-1]) < hi_cid:
            try:
                mass_buf = pd.concat([mass_buf, next(rm)], ignore_index=True)
            except StopIteration:
                break
        j = s.merge(mass_buf[mass_buf.cid <= hi_cid], on='cid', how='inner')
        mass_buf = mass_buf[mass_buf.cid > hi_cid]
        j = j[j.exact.between(lo, hi)]
        if keep is not None:
            j = j[np.isin(j.cid.to_numpy(), keep)]
        yield j[['cid', 'smiles']]


def build_pubchem(a):
    sp, mp = download('pubchem_smiles'), download('pubchem_mass')
    keep = select_cids(a.pubchem_select)
    log(f'selection {a.pubchem_select}: {"all" if keep is None else len(keep)} CIDs')
    tmp = Path(a.out) / '_parts'
    shutil.rmtree(tmp, ignore_errors=True); tmp.mkdir(parents=True)
    n_in = 0
    for bi, blk in enumerate(iter_pubchem(sp, mp, a.min_mass - 1.0, a.max_mass + 1.0, keep)):
        if not len(blk):
            continue
        sm = blk.smiles.tolist()
        s, k, m = run_pure(sm, a.workers, a.min_ha, a.max_ha)
        df = pd.DataFrame({'cid': blk.cid.to_numpy(), 'smiles': s, 'inchikey14': k, 'exact_mass': m})
        df = df.dropna(subset=['smiles', 'inchikey14'])
        df = df[df.exact_mass.between(a.min_mass, a.max_mass)]
        df['part'] = df.inchikey14.str[0]
        for p, g in df.groupby('part'):            # partition by first ik14 letter -> exact dedup per partition
            pq.write_table(pa.Table.from_pandas(g.drop(columns='part'), preserve_index=False),
                           tmp / f'{p}_{bi:05d}.parquet')
        n_in += len(blk)
        log(f'block {bi}: {len(blk)} CIDs in window, {len(df)} kept (total {n_in})')
    excl = set() if a.keep_train else train_ik14()
    if a.coconut:
        excl |= set(pq.read_table(a.coconut, columns=['inchikey14']).column(0).to_pylist())
    parts = []
    for p in sorted({f.name.split('_')[0] for f in tmp.glob('*.parquet')}):
        d = pd.concat([pd.read_parquet(f) for f in sorted(tmp.glob(f'{p}_*.parquet'))], ignore_index=True)
        d = d.sort_values('cid', kind='stable').drop_duplicates('inchikey14', keep='first')   # lowest CID wins
        d = d[~d.inchikey14.isin(excl)]
        parts.append(d)
    df = pd.concat(parts, ignore_index=True).sort_values('exact_mass', kind='stable').reset_index(drop=True)
    df['ik14'] = df['inchikey14']
    out = Path(a.out)
    for i in range(0, len(df), SHARD_ROWS):
        pq.write_table(pa.Table.from_pandas(df.iloc[i:i + SHARD_ROWS][['smiles', 'inchikey14', 'exact_mass', 'ik14']],
                                            preserve_index=False),
                       out / f'pubchem_pure_shard_{i // SHARD_ROWS + 1:02d}.parquet')
    df[['cid', 'inchikey14']].to_parquet(out / 'pubchem_cid_map.parquet', index=False)   # provenance: CID per row
    shutil.rmtree(tmp, ignore_errors=True)
    stats = {'select': a.pubchem_select, 'cids_in_window': n_in, 'final': len(df),
             'manifest': {k: load_manifest().get(k) for k in GROUPS['pubchem']}}
    (out / 'build_stats.json').write_text(json.dumps(stats, indent=2))
    log(f'PubChem done: {len(df)} rows')


# ------------------------------------------------------------------------------------------ PubChem FULL (fast)
# No RDKit. Joins CID-SMILES / CID-Mass / CID-InChI-Key on CID (all three are CID-sorted; checked while streaming),
# keeps 100 <= monoisotopic mass <= 1600, flags rather than removes, dedupes on ik14 and writes mass-sorted parts.
#   stage 1  stream-join  -> _work/ik/<b>/c<batch>.parquet   (partitioned by ik14 prefix => exact dedupe per partition)
#   stage 2  dedupe per ik partition -> _work/mass/<m>/i<b>.parquet   (re-partitioned into 15-Da mass buckets)
#   stage 3  per mass bucket: concat, sort by mass -> part_<m>.parquet (row groups of 50k rows, column stats on)
# Every stage writes a done-marker, so a re-run skips finished work (stage 1 restarts from scratch if interrupted).
# Partitioning for the dedupe is by ik14, not by mass: the same ik14 can occur at different masses (isotopologues,
# /p protonation variants, e.g. an amine and its ammonium cation), so mass buckets would not dedupe exactly.
PCF_LO, PCF_HI, PCF_STEP = 100.0, 1600.0, 15.0
PCF_NMASS = int((PCF_HI - PCF_LO) // PCF_STEP)                 # 100 mass buckets; mass == 1600 goes to the last one
PCF_ROW_GROUP = 50_000
_IK_LETTERS = 'ABCDEFGHIJKLMNOPQRSTUVWXYZ'


def _ik_bucket(ik14):
    """52 partitions: first letter x (second letter >= 'N')."""
    a = ik14.str[0].map({c: i for i, c in enumerate(_IK_LETTERS)}).fillna(0).astype(np.int16)
    b = (ik14.str[1] >= 'N').astype(np.int16)
    return a * 2 + b


def _mass_bucket(m):
    return np.clip(((m - PCF_LO) // PCF_STEP).astype(np.int16), 0, PCF_NMASS - 1)


class _CidStream:
    """Streaming tab-separated gzip reader (pyarrow.csv) with a CID-ordered buffer for merge-joins."""

    def __init__(self, path, names, keep, types, block=64 << 20):
        import pyarrow.csv as pacsv
        self.reader = pacsv.open_csv(
            pa.input_stream(str(path), compression='gzip'),
            read_options=pacsv.ReadOptions(column_names=names, block_size=block),
            parse_options=pacsv.ParseOptions(delimiter='\t', quote_char=False, escape_char=False),
            convert_options=pacsv.ConvertOptions(include_columns=keep, column_types=types))
        self.buf = None
        self.eof = False
        self.last = -1
        self.rows = 0
        self.name = Path(path).name

    def next_batch(self):
        try:
            b = self.reader.read_next_batch()
        except StopIteration:
            self.eof = True
            return None
        d = b.to_pandas()
        c = d['cid'].to_numpy()
        if len(c) and (c[0] <= self.last or (len(c) > 1 and np.any(np.diff(c) <= 0))):
            raise RuntimeError(f'{self.name} is not strictly CID-sorted near CID {c[0]}; stream join invalid')
        if len(c):
            self.last = int(c[-1])
        self.rows += len(d)
        return d

    def take_upto(self, hi):
        """All buffered+streamed rows with cid <= hi (removed from the buffer)."""
        while not self.eof and (self.buf is None or len(self.buf) == 0 or int(self.buf['cid'].iloc[-1]) < hi):
            d = self.next_batch()
            if d is not None:
                self.buf = d if self.buf is None or not len(self.buf) else pd.concat([self.buf, d], ignore_index=True)
        if self.buf is None:
            return None
        k = int(np.searchsorted(self.buf['cid'].to_numpy(), hi, side='right'))
        out, self.buf = self.buf.iloc[:k], self.buf.iloc[k:].reset_index(drop=True)
        return out


_CHARGE_RE = r'[+-]\d*$'                       # PubChem formulas carry the NET charge as a suffix, e.g. C4H12N+
_ISOTOPE_RE = r'\[\d'                          # isotope-labelled atom in SMILES, e.g. [2H], [13C]


def pcf_stage1(sp, mp, kp, work, train):
    done = work / 'stage1.done'
    if done.exists():
        log('stage 1 done earlier, skipping')
        return json.loads(done.read_text())
    shutil.rmtree(work / 'ik', ignore_errors=True)
    s_smi = _CidStream(sp, ['cid', 'smiles'], ['cid', 'smiles'], {'cid': pa.int64(), 'smiles': pa.string()})
    s_mass = _CidStream(mp, ['cid', 'formula', 'mono', 'exact'], ['cid', 'formula', 'mono'],
                        {'cid': pa.int64(), 'formula': pa.string(), 'mono': pa.float64()})
    s_ik = _CidStream(kp, ['cid', 'inchi', 'inchikey'], ['cid', 'inchikey'],
                      {'cid': pa.int64(), 'inchikey': pa.string()})
    st = {'joined_smiles_mass_inchikey': 0, 'smiles_without_mass_or_inchikey': 0, 'mass_nan': 0,
          'outside_mass_window': 0, 'bad_inchikey': 0, 'written': 0}
    bi = 0
    t0 = time.time()
    while True:
        s = s_smi.next_batch()
        if s is None:
            break
        if not len(s):
            continue
        hi = int(s['cid'].iloc[-1])
        m, k = s_mass.take_upto(hi), s_ik.take_upto(hi)
        j = s.merge(m, on='cid', how='inner').merge(k, on='cid', how='inner')
        st['smiles_without_mass_or_inchikey'] += len(s) - len(j)
        st['joined_smiles_mass_inchikey'] += len(j)
        nan = j['mono'].isna()
        st['mass_nan'] += int(nan.sum())
        j = j[~nan]
        win = (j['mono'] >= PCF_LO) & (j['mono'] <= PCF_HI)
        st['outside_mass_window'] += int((~win).sum())
        j = j[win]
        okk = j['inchikey'].str.len().eq(27)
        st['bad_inchikey'] += int((~okk).sum())
        j = j[okk]
        smi = j['smiles']
        d = pd.DataFrame({
            'cid': j['cid'].to_numpy(np.int64), 'smiles': smi.to_numpy(), 'ik14': j['inchikey'].str[:14].to_numpy(),
            'mass': j['mono'].to_numpy(np.float64),
            'multi': smi.str.contains('.', regex=False).to_numpy(),
            'charged': j['formula'].str.contains(_CHARGE_RE, regex=True).to_numpy(),
            'isotopic': smi.str.contains(_ISOTOPE_RE, regex=True).to_numpy()})
        d['in_train'] = d['ik14'].isin(train).to_numpy()
        for b, g in d.groupby(_ik_bucket(d['ik14'])):
            o = work / 'ik' / f'{b:02d}'
            o.mkdir(parents=True, exist_ok=True)
            pq.write_table(pa.Table.from_pandas(g, preserve_index=False), o / f'c{bi:05d}.parquet')
        st['written'] += len(d)
        bi += 1
        if bi % 20 == 0:
            log(f'stage1 batch {bi}: cid<={hi:,}  written {st["written"]:,}  ({time.time() - t0:.0f}s)')
    for s_ in (s_mass, s_ik):                  # drain (rows counted; CIDs beyond the last SMILES CID are unused)
        s_.buf = None
        while not s_.eof:
            s_.next_batch()
    st.update({'rows_CID-SMILES': s_smi.rows, 'rows_CID-Mass': s_mass.rows, 'rows_CID-InChI-Key': s_ik.rows,
               'stage1_seconds': round(time.time() - t0)})
    done.write_text(json.dumps(st, indent=2))
    log(f'stage 1 done {st}')
    return st


def pcf_stage2(work, prune=False):
    """Dedupe per ik14 partition. Preference within an ik14 group: non-isotopic, net-neutral, single-component,
    then lowest CID (the same ik14 can occur with different masses: isotopologues and /p protonation variants).
    prune=True deletes each ik partition once its mass-bucket output is written (lower peak disk use)."""
    tot = {'rows_in': 0, 'rows_out': 0, 'groups_where_kept_cid_is_not_lowest': 0}
    (work / 'mass').mkdir(parents=True, exist_ok=True)
    (work / 'ik').mkdir(parents=True, exist_ok=True)
    names = sorted({p.name for p in (work / 'ik').iterdir() if p.is_dir()}
                   | {p.name[3:-5] for p in (work / 'mass').glob('_ik*.done')})
    for name in names:
        bdir = work / 'ik' / name
        mark = work / 'mass' / f'_ik{name}.done'
        if mark.exists():
            r = json.loads(mark.read_text())
            if prune:
                shutil.rmtree(bdir, ignore_errors=True)
        else:
            d = pd.concat([pd.read_parquet(f) for f in sorted(bdir.glob('*.parquet'))], ignore_index=True)
            n0 = len(d)
            mincid = d.groupby('ik14', sort=False)['cid'].min()
            d = d.sort_values(['ik14', 'isotopic', 'charged', 'multi', 'cid'], kind='stable')
            d = d[~d['ik14'].duplicated()]
            notlow = int((d['cid'].to_numpy() != mincid.reindex(d['ik14']).to_numpy()).sum())
            del mincid
            mb = _mass_bucket(d['mass'].to_numpy())
            for m, g in d.groupby(mb):
                o = work / 'mass' / f'{m:03d}'
                o.mkdir(parents=True, exist_ok=True)
                pq.write_table(pa.Table.from_pandas(g, preserve_index=False), o / f'i{bdir.name}.parquet')
            r = {'rows_in': n0, 'rows_out': len(d), 'groups_where_kept_cid_is_not_lowest': notlow}
            mark.write_text(json.dumps(r))
            log(f'stage2 ik partition {bdir.name}: {n0:,} -> {len(d):,} (kept non-lowest CID in {notlow:,})')
            del d
            if prune:
                shutil.rmtree(bdir, ignore_errors=True)
        for k in tot:
            tot[k] += r[k]
    return tot


PCF_COLS = ['cid', 'smiles', 'ik14', 'mass', 'in_train', 'multi', 'charged', 'isotopic']
PCF_SCHEMA = pa.schema([('cid', pa.int64()), ('smiles', pa.string()), ('ik14', pa.string()), ('mass', pa.float64()),
                        ('in_train', pa.bool_()), ('multi', pa.bool_()), ('charged', pa.bool_()),
                        ('isotopic', pa.bool_())])


def pcf_stage3(work, out, prune=False):
    parts = []
    out.mkdir(parents=True, exist_ok=True)
    for m in range(PCF_NMASS):
        f = out / f'part_{m:03d}.parquet'
        mark = work / f'_part{m:03d}.done'
        if not mark.exists():
            src = sorted((work / 'mass' / f'{m:03d}').glob('*.parquet'))
            if src:
                d = pd.concat([pd.read_parquet(x) for x in src], ignore_index=True)
            else:
                d = PCF_SCHEMA.empty_table().to_pandas()
            d = d.sort_values(['mass', 'cid'], kind='stable')[PCF_COLS]
            pq.write_table(pa.Table.from_pandas(d, schema=PCF_SCHEMA, preserve_index=False), f,
                           row_group_size=PCF_ROW_GROUP, compression='zstd', write_statistics=True)
            info = {'file': f.name, 'rows': len(d),
                    'min_mass': float(d['mass'].min()) if len(d) else None,
                    'max_mass': float(d['mass'].max()) if len(d) else None,
                    'bucket_lo': PCF_LO + m * PCF_STEP, 'bucket_hi': PCF_LO + (m + 1) * PCF_STEP,
                    'in_train': int(d['in_train'].sum()), 'multi': int(d['multi'].sum()),
                    'charged': int(d['charged'].sum()), 'isotopic': int(d['isotopic'].sum()),
                    'bytes': f.stat().st_size}
            mark.write_text(json.dumps(info))
            log(f'stage3 {f.name}: {len(d):,} rows {info["min_mass"]}-{info["max_mass"]}')
            del d
        if prune:
            shutil.rmtree(work / 'mass' / f'{m:03d}', ignore_errors=True)
        parts.append(json.loads(mark.read_text()))
    return parts


def build_pubchem_full(a):
    out = Path(a.out)
    work = Path(a.work) if getattr(a, 'work', None) else out / '_work'
    work.mkdir(parents=True, exist_ok=True)
    prune = getattr(a, 'prune', False)
    if (work / 'stage1.done').exists():       # raw files are only read by stage 1 (and may have been pruned)
        log('stage 1 done earlier: skipping downloads')
        sp = mp = kp = None
    else:
        sp, mp, kp = (download(k) for k in GROUPS['pubchem_full'])
        man = load_manifest()
        for k in GROUPS['pubchem_full']:      # also store NCBI's published .md5 in the manifest entry
            try:
                with urllib.request.urlopen(URLS[k] + '.md5') as r:
                    man[k]['upstream_md5'] = r.read().decode().split()[0]
                man[k]['md5_matches_upstream'] = man[k]['upstream_md5'] == man[k]['md5']
            except OSError:
                pass
        save_manifest(man)
    train = train_ik14()
    s1 = pcf_stage1(sp, mp, kp, work, train)
    if prune:
        for p in (sp, mp, kp):
            if p is not None and Path(p).exists():
                log(f'prune: deleting {p}')
                Path(p).unlink()
    s2 = pcf_stage2(work, prune)
    parts = pcf_stage3(work, out, prune)
    total = sum(p['rows'] for p in parts)
    index = {'columns': PCF_COLS, 'sorted_by': 'mass (then cid) within each part; parts in ascending mass order',
             'mass': 'PubChem monoisotopic mass (CID-Mass.gz column 3)', 'row_group_size': PCF_ROW_GROUP,
             'total_rows': total, 'parts': parts}
    (out / 'index.json').write_text(json.dumps(index, indent=1))
    stats = {'built_utc': dt.datetime.now(dt.timezone.utc).isoformat(timespec='seconds'),
             'mass_window': [PCF_LO, PCF_HI], 'stage1_join': s1, 'stage2_dedupe': s2, 'final_rows': total,
             'final_in_train': sum(p['in_train'] for p in parts), 'final_bytes': sum(p['bytes'] for p in parts),
             'train_ik14_total': len(train),
             'downloads': {k: load_manifest().get(k) for k in GROUPS['pubchem_full']}}
    (out / 'build_stats.json').write_text(json.dumps(stats, indent=2))
    m = load_manifest()
    m['pubchem_full_build'] = {k: v for k, v in stats.items() if k != 'downloads'}
    save_manifest(m)
    if not a.keep_work:
        shutil.rmtree(work, ignore_errors=True)
    log(f'PubChem full done: {total:,} rows, {stats["final_bytes"] / 1e9:.2f} GB')


# ------------------------------------------------------------------------------------------------------ compare
def compare(a):
    new, ref = Path(a.new), Path(a.ref)
    pairs = [('coconut', 'coconut/*.parquet'), ('pubchem', 'pubchem/pubchem_pure_shard_*.parquet'),
             ('lotus', 'lotus/*.parquet')]
    for name, pat in pairs:
        fn, fr = sorted(new.glob(pat)), sorted(ref.glob(pat))
        if not fn or not fr:
            print(f'{name}: missing ({len(fn)} new files, {len(fr)} reference files)')
            continue
        kn = set(pa.concat_tables([pq.read_table(f, columns=['inchikey14']) for f in fn]).column(0).to_pylist())
        kr = set(pa.concat_tables([pq.read_table(f, columns=['inchikey14']) for f in fr]).column(0).to_pylist())
        inter = len(kn & kr)
        print(f'{name}: new {len(kn)}  ref {len(kr)}  shared {inter}  only-new {len(kn) - inter}  '
              f'only-ref {len(kr) - inter}  Jaccard {inter / max(len(kn | kr), 1):.4f}')


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    sub = ap.add_subparsers(dest='cmd', required=True)
    d = sub.add_parser('download'); d.add_argument('--what', nargs='+', choices=list(GROUPS), required=True)
    for name in ('coconut', 'lotus', 'pubchem'):
        p = sub.add_parser(name)
        p.add_argument('--out', default=str(DATA / 'external_rebuilt' / name))
        p.add_argument('--workers', type=int, default=os.cpu_count() or 4)
        p.add_argument('--min-mass', type=float, default=100.0)
        p.add_argument('--max-mass', type=float, default=1200.0)
        p.add_argument('--min-ha', type=int, default=None)
        p.add_argument('--max-ha', type=int, default=None)
        p.add_argument('--keep-train', action='store_true', help='do not subtract train.parquet structures')
    sub.choices['coconut'].add_argument('--coconut-url', default=None)
    sub.choices['coconut'].add_argument('--coconut-file', default=None, help='already-downloaded COCONUT csv zip')
    sub.choices['lotus'].add_argument('--lotus-url', default=None)
    sub.choices['lotus'].add_argument('--lotus-file', default=None, help='already-downloaded LOTUS frozen_metadata')
    sub.choices['pubchem'].add_argument('--coconut', default=None, help='COCONUT pure shard to subtract')
    sub.choices['pubchem'].add_argument('--pubchem-select', default='pmid_or_patent')
    pf = sub.add_parser('pubchem_full', help='all PubChem CIDs 100-1600 Da, no RDKit (SMILES+Mass+InChIKey join)')
    pf.add_argument('--out', default=str(DATA / 'external_rebuilt' / 'pubchem_full'))
    pf.add_argument('--keep-work', action='store_true', help='keep the _work intermediate partitions')
    pf.add_argument('--work', default=None, help='intermediate directory (default <out>/_work); e.g. a scratch disk')
    pf.add_argument('--prune', action='store_true',
                    help='delete raw downloads after stage 1 and intermediate partitions once consumed (peak disk)')
    for name in ('coconut_full', 'lotus_full'):
        p = sub.add_parser(name, help='all structures, standardised, in_train flag (see std_full)')
        p.add_argument('--out', default=str(DATA / 'external_rebuilt' / name.split('_')[0]))
        p.add_argument('--workers', type=int, default=min(6, os.cpu_count() or 4))
        p.add_argument('--min-mass', type=float, default=100.0)
        p.add_argument('--max-mass', type=float, default=1600.0)
    sub.choices['coconut_full'].add_argument('--coconut-url', default=None)
    sub.choices['coconut_full'].add_argument('--coconut-file', default=None)
    sub.choices['coconut_full'].add_argument('--zenodo', action='store_true',
                                             help='use Zenodo 13692394 (09-2024) instead of the latest monthly dump')
    sub.choices['lotus_full'].add_argument('--lotus-url', default=None)
    sub.choices['lotus_full'].add_argument('--lotus-file', default=None)
    c = sub.add_parser('compare'); c.add_argument('--new', required=True); c.add_argument('--ref', default=str(DATA / 'external'))
    a = ap.parse_args()
    if a.cmd == 'download':
        for g in a.what:
            for k in GROUPS[g]:
                download(k)
    elif a.cmd == 'coconut':
        build_coconut(a)
    elif a.cmd == 'lotus':
        build_lotus(a)
    elif a.cmd == 'coconut_full':
        build_coconut_full(a)
    elif a.cmd == 'lotus_full':
        build_lotus_full(a)
    elif a.cmd == 'pubchem':
        build_pubchem(a)
    elif a.cmd == 'pubchem_full':
        build_pubchem_full(a)
    else:
        compare(a)


if __name__ == '__main__':
    main()
