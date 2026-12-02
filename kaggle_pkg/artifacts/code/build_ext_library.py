"""Build our own external MS/MS reference library from public, host-allowed sources (MassBank, GNPS).

Every step is explicit and logged so the data asset can be reproduced and audited (prize-winner requirement).

Sources (official releases, downloaded by this script; url / bytes / md5 / date go to manifest.json):
  massbank  MassBank-data GitHub release asset MassBank_NISTformat.msp (spectra) + MassBank.json (per-record licence)
  gnps      GNPS2 public library export ALL_GNPS_NO_PROPOGATED.mgf (https://external.gnps2.org/gnpslibrary/)
  mona      NOT used: MoNA bulk exports (https://mona.fiehnlab.ucdavis.edu/downloads; mona.massbank.us no longer
            resolves) require a logged-in account (rest/downloads/retrieve/<id> -> HTTP 401), so there is no stable
            anonymous URL. The parser slot is kept ('mona' source priority in dedup) for a future MSP export.

Filters, in order (each stage's removals are counted per source in build_report.json):
  1. text_banned      record text (name, library, comments, file name, PI, collector) mentions NIST (word, e.g.
                      GNPS-NIST14-MATCHES), METLIN, CASMI (old challenge records), or Enveda (the competition
                      host's own data, e.g. MoNA 'Enveda-180' - could overlap the hidden test set).
  2. in_silico        in-silico / predicted / computed spectra (keywords 'in silico', 'insilico', 'predicted',
                      'theoretical', 'CFM-ID', 'computed spectr'; GNPS LIBRARYQUALITY 4 = in-silico, 10 = challenge).
  3. putative_lib     GNPS libraries whose structures are propagated / computational annotations of unknowns rather
                      than reference standards (PUTATIVE_GNPS_LIBS below).
  4. not_ms2          MS level != 2.
  5. few_peaks        < 3 raw peaks.
  6. no_structure     no SMILES / InChI that RDKit parses (SMILES preferred, InChI fallback).
  7. adduct           adduct not normalisable to a key of common.ADDUCTS.
  8. mode             ionisation mode unknown or contradicting the adduct's charge sign (missing mode is taken
                      from the adduct sign).
  9. ppm              |precursor m/z - common.ion_mz(M, adduct)| > 20 ppm, M = exact mass of the standardised
                      structure (largest fragment, neutralised, stereo removed; charged structures use the formula
                      mass, i.e. RDKit ExactMolWt + charge * electron, so '[M]+' gives the cation mass).
 10. few_peaks_pp     < 3 peaks left after common.preprocess (same call as build_library.py: sqrt intensity,
                      L2-normalised, top 64, peaks >= 30 m/z and < precursor - 0.5).
 11. dedup            exact duplicates across/within sources: same ik14, adduct, precursor m/z within 0.01 and
                      preprocessed-peak cosine >= 0.99 (0.005 Da matching) -> keep one, massbank > mona > gnps.

ik14 = InChIKey[:14] of the standardised structure (RDKit, pinned wheel 2026.3.3 on Kaggle) - the same recipe as
build_candidate_dbs.std_full, which reproduces train.parquet's inchikey14 on 100 % of a 2,000-structure sample.

Output (--out):
  ext_meta.parquet   one row per spectrum: ik14, smiles, formula, M, prec_mz, adduct, mode, source, library,
                     record_id, instrument, licence, in_train
  ext_spec.npz       mz, it, off (common.flat_store), row-aligned with ext_meta
  build_report.json  stage counts per source, unique ik14, ik14 / spectra not in train, licences, libraries
  manifest.json      download provenance

Usage:
  python -I scripts/data/build_ext_library.py --raw data/raw/ext --out data/work/extlib --train data/train.parquet
  (--download fetches the sources; --limit N parses only N records per source for a dry run;
   --massbank-msp / --massbank-json / --gnps-mgf point at local files instead.)
"""
import argparse
import datetime as dt
import hashlib
import json
import os
import re
import shutil
import sys
import time
import urllib.request
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

URLS = {
    'massbank_msp': 'https://github.com/MassBank/MassBank-data/releases/download/2026.11/MassBank_NISTformat.msp',
    'massbank_json': 'https://github.com/MassBank/MassBank-data/releases/download/2026.11/MassBank.json',
    'gnps_mgf': 'https://external.gnps2.org/gnpslibrary/ALL_GNPS_NO_PROPOGATED.mgf',
}
MASSBANK_RELEASE = '2026.11'
SOURCE_PRIORITY = {'massbank': 0, 'mona': 1, 'gnps': 2}
MAX_PPM = 20.0

RE_BANNED = re.compile(r'\bNIST\d*\b|NIST\d+|METLIN|CASMI|ENVEDA', re.I)
RE_INSILICO = re.compile(r'in[\s_-]?silico|\bpredicted\b|\btheoretical\b|CFM-?ID|computed spectr', re.I)
GNPS_BAD_QUALITY = {'4', '10'}          # Library_Class: 1 gold, 2 silver, 3 bronze, 4 in-silico, 10 challenge
PUTATIVE_GNPS_LIBS = {                  # annotations of unknowns by propagation / MassQL rules / Dereplicator
    'DEREPLICATOR_IDENTIFIED_LIBRARY', 'GNPS-IIMN-PROPOGATED', 'GNPS-SUSPECTLIST',
    'GNPS-CANDIDATE-CARNITINES-MASSQL', 'GNPS-N-ACYL-LIPIDS-MASSQL', 'GNPS-MASSQL-BILE-ACID-ISOMER',
}
STAGES = ['parsed', 'text_banned', 'in_silico', 'putative_lib', 'not_ms2', 'few_peaks', 'no_structure', 'adduct',
          'mode', 'ppm', 'few_peaks_pp', 'dedup', 'kept']


def log(msg):
    print(f'[{time.strftime("%H:%M:%S")}] {msg}', flush=True)


def import_common(common_dir=None):
    d = Path(common_dir) if common_dir else Path(__file__).resolve().parents[1] / 'baseline'
    sys.path.insert(0, str(d))
    import common  # noqa: E402
    return common


# ------------------------------------------------------------------------------------------- download + manifest
def md5sum(path, block=1 << 22):
    h = hashlib.md5()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(block), b''):
            h.update(b)
    return h.hexdigest()


def download(key, raw: Path, manifest: dict):
    """Resumable download of URLS[key] into raw/ (skipped if present); records provenance in manifest."""
    url = URLS[key]
    dst = raw / url.rstrip('/').split('/')[-1]
    raw.mkdir(parents=True, exist_ok=True)
    last_mod = None
    if not dst.exists():
        log(f'{key}: downloading {url}')
        tmp = dst.with_suffix(dst.suffix + '.part')
        for attempt in range(30):
            have = tmp.stat().st_size if tmp.exists() else 0
            req = urllib.request.Request(url, headers={'User-Agent': 'casmi26-ext-library/1.0',
                                                       **({'Range': f'bytes={have}-'} if have else {})})
            try:
                with urllib.request.urlopen(req, timeout=180) as r:
                    last_mod = r.headers.get('Last-Modified') or last_mod
                    total = int(r.headers.get('Content-Length', 0)) + (have if r.status == 206 else 0)
                    with open(tmp, 'ab' if r.status == 206 else 'wb') as f:
                        shutil.copyfileobj(r, f, length=1 << 22)
                if not total or tmp.stat().st_size == total:
                    break
            except OSError as e:
                if getattr(e, 'code', None) == 416:
                    break
                log(f'{key}: attempt {attempt} interrupted at {tmp.stat().st_size if tmp.exists() else 0} B ({e})')
                time.sleep(15)
        else:
            raise RuntimeError(f'{key}: download did not complete')
        tmp.replace(dst)
    manifest[key] = {'url': url, 'file': dst.name, 'bytes': dst.stat().st_size, 'md5': md5sum(dst),
                     'downloaded_utc': dt.datetime.now(dt.timezone.utc).isoformat(timespec='seconds'),
                     'upstream_last_modified': last_mod}
    log(f'{key}: {dst} {dst.stat().st_size / 1e6:.0f} MB md5 {manifest[key]["md5"]}')
    return dst


# ------------------------------------------------------------------------------------------------------ parsers
def _peaks(lines):
    """['mz int [annotation]', ...] -> float64 arrays (annotations ignored)."""
    if not lines:
        return np.zeros(0), np.zeros(0)
    toks = [ln.replace('\t', ' ').split(None, 2)[:2] for ln in lines]
    try:
        a = np.asarray(toks, dtype=np.float64)
    except ValueError:
        a = np.asarray([t for t in toks if len(t) == 2 and _isnum(t[0]) and _isnum(t[1])], dtype=np.float64)
        if a.size == 0:
            return np.zeros(0), np.zeros(0)
    return a[:, 0], a[:, 1]


def _isnum(s):
    try:
        float(s)
        return True
    except ValueError:
        return False


def _na(v):
    v = (v or '').strip()
    return '' if v.upper() in ('N/A', 'NA', 'NAN', 'NONE', 'NULL', '-', '') else v


def iter_gnps_mgf(path, limit=None):
    """GNPS MGF -> record dicts. Adduct = last token of NAME (GNPS MGF has no ADDUCT key)."""
    n = 0
    with open(path, encoding='utf-8', errors='replace') as f:
        kv, pk, inside = {}, [], False
        for line in f:
            line = line.strip()
            if line == 'BEGIN IONS':
                kv, pk, inside = {}, [], True
            elif line == 'END IONS':
                if inside:
                    name = kv.get('NAME', '')
                    mz, it = _peaks(pk)
                    lib = kv.get('ORGANISM', '')
                    yield {'source': 'gnps', 'library': lib, 'record_id': kv.get('SPECTRUMID', ''),
                           'name': name, 'smiles': _na(kv.get('SMILES')), 'inchi': _na(kv.get('INCHI')),
                           'adduct_raw': name.rsplit(' ', 1)[-1] if ' ' in name else '',
                           'mode_raw': kv.get('IONMODE', ''), 'prec': kv.get('PEPMASS', '').split(' ')[0],
                           'ms_level': kv.get('MSLEVEL', ''), 'instrument': kv.get('SOURCE_INSTRUMENT', ''),
                           'quality': kv.get('LIBRARYQUALITY', ''), 'licence': None,
                           'text': ' '.join([name, lib, kv.get('FILENAME', ''), kv.get('PI', ''),
                                             kv.get('DATACOLLECTOR', ''), kv.get('SUBMITUSER', '')]),
                           'mz': mz, 'it': it}
                    n += 1
                    if limit and n >= limit:
                        return
                inside = False
            elif inside and line:
                if line[0].isdigit():
                    pk.append(line)
                elif '=' in line:
                    k, v = line.split('=', 1)
                    kv[k.upper()] = v


def iter_massbank_msp(path, licences=None, limit=None):
    """MassBank NIST-format MSP -> record dicts."""
    licences = licences or {}
    n = 0

    def emit(kv, pk):
        rid = kv.get('DB#', '')
        mz, it = _peaks(pk)
        st = kv.get('SPECTRUM_TYPE', '')
        return {'source': 'massbank', 'library': rid.split('-')[1] if rid.count('-') >= 2 else '',
                'record_id': rid, 'name': kv.get('NAME', ''), 'smiles': _na(kv.get('SMILES')),
                'inchi': _na(kv.get('INCHI')), 'adduct_raw': kv.get('PRECURSOR_TYPE', ''),
                'mode_raw': kv.get('ION_MODE', ''), 'prec': kv.get('PRECURSORMZ', ''),
                'ms_level': st.upper().replace('MS', '') if st.upper().startswith('MS') else st,
                'instrument': '; '.join(x for x in (kv.get('INSTRUMENT_TYPE', ''), kv.get('INSTRUMENT', '')) if x),
                'quality': '', 'licence': licences.get(rid),
                'text': ' '.join([kv.get('NAME', ''), kv.get('COMMENTS', ''), kv.get('SYNON', ''), rid]),
                'mz': mz, 'it': it}

    with open(path, encoding='utf-8', errors='replace') as f:
        kv, pk, in_peaks = {}, [], False
        for line in f:
            line = line.rstrip('\r\n')
            if not line.strip():
                if kv:
                    yield emit(kv, pk)
                    n += 1
                    if limit and n >= limit:
                        return
                kv, pk, in_peaks = {}, [], False
                continue
            if in_peaks and (line[0].isdigit() or line[0] == '.'):
                pk.append(line)
                continue
            if ':' in line:
                k, v = line.split(':', 1)
                k = k.strip().upper()
                v = v.strip()
                if k == 'NUM PEAKS':
                    in_peaks = True
                elif k in ('SYNON', 'COMMENTS') and k in kv:
                    kv[k] += ' | ' + v
                else:
                    kv[k] = v
        if kv:
            yield emit(kv, pk)


def massbank_licences(json_path):
    """MassBank.json (bioschemas) -> {accession: licence url}."""
    with open(json_path, encoding='utf-8') as f:
        data = json.load(f)
    out = {}
    for o in data:
        if isinstance(o, dict) and o.get('license') and o.get('identifier'):
            out[o['identifier']] = o['license']
    del data
    return out


# ------------------------------------------------------------------------------------------- adduct normalisation
_SYN = {'HCOO': ('+', 'CH2O2', '-H'), 'CHO2': ('+', 'CH2O2', '-H'), 'FA': ('+', 'CH2O2', ''),
        'HCOOH': ('+', 'CH2O2', ''), 'CH2O2': ('+', 'CH2O2', ''), 'FORMATE': ('+', 'CH2O2', '-H'),
        'CH3COO': ('+', 'C2H4O2', '-H'), 'C2H3O2': ('+', 'C2H4O2', '-H'), 'OAC': ('+', 'C2H4O2', '-H'),
        'CH3COOH': ('+', 'C2H4O2', ''), 'C2H4O2': ('+', 'C2H4O2', ''), 'HAC': ('+', 'C2H4O2', ''),
        'ACETATE': ('+', 'C2H4O2', '-H')}
_TERM = re.compile(r'([+-])(\d*)([A-Za-z][A-Za-z0-9]*)')


def normalise_adduct(raw, adduct_keys):
    """Free-text adduct ('M+H', '[M+H]+', 'M+FA-H', '[M+HCOO]-', 'M-H2O+H', '2M+Na', 'M+2H]2+', 'M+') ->
    a key of common.ADDUCTS, or None."""
    s = (raw or '').strip().replace(' ', '').replace('*', '')
    if not s:
        return None
    charge = None
    m = re.match(r'^\[(.+)\](\d*)([+-])?$', s) or re.match(r'^(.+?)\](\d*)([+-])?$', s)
    if m:
        core, cnum, csign = m.group(1).lstrip('['), m.group(2), m.group(3)
        if csign:
            charge = (int(cnum) if cnum else 1) * (1 if csign == '+' else -1)
    else:
        core = s
        body_re = r'\d*M(?:[+-]\d*[A-Za-z][A-Za-z0-9]*)*'
        if not re.fullmatch(body_re, core) and core[-1:] in ('+', '-') and re.fullmatch(body_re, core[:-1]):
            core, charge = core[:-1], (1 if core[-1] == '+' else -1)   # trailing sign = charge ('M+H+', 'M+')
    mm = re.fullmatch(r'(\d*)M((?:[+-]\d*[A-Za-z][A-Za-z0-9]*)*)', core)
    if not mm:
        return None
    nM = int(mm.group(1)) if mm.group(1) else 1
    terms = Counter()
    for sign, cnt, grp in _TERM.findall(mm.group(2)):
        c = int(cnt) if cnt else 1
        g = grp.upper() if grp.upper() in _SYN else grp
        if g in _SYN:
            sg, formula, extra = _SYN[g]
            terms[formula] += c * (1 if sign == '+' else -1)
            if extra == '-H':
                terms['H'] -= c * (1 if sign == '+' else -1)
            continue
        terms[g] += c * (1 if sign == '+' else -1)
    terms = {k: v for k, v in terms.items() if v}
    table = _canon_table(adduct_keys)
    key = (nM, tuple(sorted(terms.items())))
    hits = table.get(key, [])
    if charge is not None:
        hits = [h for h in hits if adduct_keys[h][1] == charge]
    elif len(hits) > 1:
        return None
    return hits[0] if len(hits) == 1 else None


_CANON = {}


def _canon_table(adducts):
    if id(adducts) in _CANON:
        return _CANON[id(adducts)]
    tab = defaultdict(list)
    for k in adducts:
        core = re.match(r'^\[(.+)\]', k).group(1)
        mm = re.fullmatch(r'(\d*)M((?:[+-]\d*[A-Za-z][A-Za-z0-9]*)*)', core)
        nM = int(mm.group(1)) if mm.group(1) else 1
        terms = Counter()
        for sign, cnt, grp in _TERM.findall(mm.group(2)):
            terms[grp] += (int(cnt) if cnt else 1) * (1 if sign == '+' else -1)
        tab[(nM, tuple(sorted((a, b) for a, b in terms.items() if b)))].append(k)
    # the formic / acetic keys are written '+CH2O2-H' / '+C2H4O2-H' in ADDUCTS, which the generic parse
    # already produces; nothing else to add.
    _CANON[id(adducts)] = dict(tab)
    return _CANON[id(adducts)]


def mode_of(raw):
    s = (raw or '').strip().lower()
    if s.startswith('pos') or s in ('p', '+'):
        return 'positive'
    if s.startswith('neg') or s in ('n', '-'):
        return 'negative'
    return None


# ------------------------------------------------------------------------------------------------ structures
def std_structs(items):
    """[(smiles, inchi)] -> [(smiles_std, ik14, formula, M) | None]; same recipe as build_candidate_dbs.std_full."""
    from rdkit import Chem, RDLogger
    from rdkit.Chem import Descriptors, rdMolDescriptors
    from rdkit.Chem.MolStandardize import rdMolStandardize
    RDLogger.DisableLog('rdApp.*')
    lfc = rdMolStandardize.LargestFragmentChooser()
    unc = rdMolStandardize.Uncharger()
    ELECTRON = 0.000548580
    out = []
    for smi, inchi in items:
        res = None
        for kind, s in (('smi', smi), ('inchi', inchi)):
            if not s:
                continue
            try:
                mol = Chem.MolFromSmiles(s) if kind == 'smi' else Chem.MolFromInchi(s)
                if mol is None or mol.GetNumAtoms() == 0:
                    continue
                mol = unc.uncharge(lfc.choose(mol))
                Chem.RemoveStereochemistry(mol)
                ik = Chem.MolToInchiKey(mol)
                if not ik:
                    continue
                q = Chem.GetFormalCharge(mol)
                res = (Chem.MolToSmiles(mol), ik[:14], rdMolDescriptors.CalcMolFormula(mol),
                       Descriptors.ExactMolWt(mol) + q * ELECTRON)
                break
            except Exception:  # noqa: BLE001 - one bad record must not stop the build
                continue
        out.append(res)
    return out


def std_parallel(items, workers, chunk=5000):
    parts = [items[i:i + chunk] for i in range(0, len(items), chunk)]
    if workers <= 1 or len(parts) <= 1:
        return [x for p in parts for x in std_structs(p)]
    with ProcessPoolExecutor(workers) as ex:
        return [x for r in ex.map(std_structs, parts) for x in r]


# ------------------------------------------------------------------------------------------------------ dedup
def peak_cosine(m1, i1, m2, i2, tol=0.005):
    """Greedy one-to-one peak-matched cosine of two preprocessed (L2-normalised) spectra."""
    if not len(m1) or not len(m2):
        return 0.0
    prod = np.where(np.abs(m1[:, None] - m2[None, :]) <= tol, i1[:, None] * i2[None, :], 0.0)
    if prod.max(axis=1).sum() < 0.98:              # cheap upper bound: cannot be a duplicate
        return float(prod.max(axis=1).sum())
    s, used1, used2 = 0.0, set(), set()
    for idx in np.argsort(-prod, axis=None):
        a, b = divmod(int(idx), prod.shape[1])
        if prod[a, b] <= 0:
            break
        if a in used1 or b in used2:
            continue
        used1.add(a); used2.add(b); s += prod[a, b]
    return float(s)


def dedup(meta, spectra, min_cos=0.99, prec_tol=0.01):
    """Return boolean keep mask. Rows are sorted by source priority so the first of a duplicate set wins."""
    order = np.lexsort((meta['record_id'].to_numpy(), meta['source'].map(SOURCE_PRIORITY).to_numpy()))
    keep = np.ones(len(meta), bool)
    groups = defaultdict(list)                     # (ik14, adduct) -> kept row indices
    ik, ad, pr = meta['ik14'].to_numpy(), meta['adduct'].to_numpy(), meta['prec_mz'].to_numpy()
    for r in order:
        g = groups[(ik[r], ad[r])]
        m1, i1 = spectra[r]
        dup = False
        for q in g:
            if abs(pr[q] - pr[r]) <= prec_tol and peak_cosine(m1, i1, *spectra[q]) >= min_cos:
                dup = True
                break
        if dup:
            keep[r] = False
        else:
            g.append(r)
    return keep


# ------------------------------------------------------------------------------------------------------ build
def process_source(records, common, counts, workers):
    """Apply filters 1-10 to an iterator of record dicts. Returns (rows list, spectra list)."""
    adducts = common.ADDUCTS
    pre = []
    lib_counts = Counter()
    for r in records:
        src = r['source']
        c = counts[src]
        c['parsed'] += 1
        lib_counts[(src, r['library'])] += 1
        if RE_BANNED.search(r['text']) or RE_BANNED.search(r['library']):
            c['text_banned'] += 1; continue
        if RE_INSILICO.search(r['text']) or RE_INSILICO.search(r['library']) or r['quality'] in GNPS_BAD_QUALITY:
            c['in_silico'] += 1; continue
        if src == 'gnps' and r['library'] in PUTATIVE_GNPS_LIBS:
            c['putative_lib'] += 1; continue
        if str(r['ms_level']).strip() not in ('2',):
            c['not_ms2'] += 1; continue
        if len(r['mz']) < 3:
            c['few_peaks'] += 1; continue
        r.pop('text')
        pre.append(r)
    log(f'text/level filters done: {len(pre)} records; standardising structures')
    uniq = sorted({(r['smiles'], r['inchi']) for r in pre})
    std = dict(zip(uniq, std_parallel(uniq, workers)))
    rows, spectra = [], []
    for r in pre:
        c = counts[r['source']]
        s = std[(r['smiles'], r['inchi'])]
        if s is None:
            c['no_structure'] += 1; continue
        a = normalise_adduct(r['adduct_raw'], adducts)
        if a is None:
            c['adduct'] += 1; continue
        z = adducts[a][1]
        mode = mode_of(r['mode_raw'])
        if mode is None:
            mode = 'positive' if z > 0 else 'negative'
        if (mode == 'positive') != (z > 0):
            c['mode'] += 1; continue
        try:
            prec = float(r['prec'])
        except ValueError:
            prec = np.nan
        theo = common.ion_mz(s[3], a)
        if not (prec > 0) or abs(prec - theo) / theo * 1e6 > MAX_PPM:
            c['ppm'] += 1; continue
        sm, si = common.preprocess(r['mz'], r['it'], prec)
        if sm.size < 3:
            c['few_peaks_pp'] += 1; continue
        rows.append((s[1], s[0], s[2], s[3], prec, (prec - theo) / theo * 1e6, a, mode, r['source'],
                     r['library'], r['record_id'], r['instrument'], r['licence']))
        spectra.append((sm, si))
    return rows, spectra, lib_counts


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--raw', default='data/raw/ext', help='download directory')
    ap.add_argument('--out', default='data/work/extlib')
    ap.add_argument('--train', default='data/train.parquet', help='competition train.parquet (in_train flag)')
    ap.add_argument('--common-dir', default=None, help='directory holding common.py (default scripts/baseline)')
    ap.add_argument('--download', action='store_true')
    ap.add_argument('--sources', nargs='+', default=['massbank', 'gnps'])
    ap.add_argument('--massbank-msp'); ap.add_argument('--massbank-json'); ap.add_argument('--gnps-mgf')
    ap.add_argument('--limit', type=int, default=None, help='records per source (dry run)')
    ap.add_argument('--workers', type=int, default=os.cpu_count() or 4)
    a = ap.parse_args(argv)
    t0 = time.time()
    common = import_common(a.common_dir)
    raw, out = Path(a.raw), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    manifest = {}
    if a.download:
        if 'massbank' in a.sources:
            a.massbank_msp = a.massbank_msp or str(download('massbank_msp', raw, manifest))
            a.massbank_json = a.massbank_json or str(download('massbank_json', raw, manifest))
        if 'gnps' in a.sources:
            a.gnps_mgf = a.gnps_mgf or str(download('gnps_mgf', raw, manifest))
        json.dump(manifest, open(out / 'manifest.json', 'w'), indent=2)

    counts = defaultdict(Counter)
    rows, spectra, lib_counts = [], [], Counter()

    def run(it):
        r, s, lc = process_source(it, common, counts, a.workers)
        rows.extend(r); spectra.extend(s); lib_counts.update(lc)

    if 'massbank' in a.sources:
        lic = {}
        if a.massbank_json and Path(a.massbank_json).exists():
            try:
                lic = massbank_licences(a.massbank_json)
            except (ValueError, json.JSONDecodeError) as e:
                log(f'massbank licences: could not parse {a.massbank_json} ({e})')
        log(f'massbank: {len(lic)} licences; parsing {a.massbank_msp}')
        run(iter_massbank_msp(a.massbank_msp, lic, a.limit))
        log(f'massbank: {dict(counts["massbank"])}')
    if 'gnps' in a.sources:
        log(f'gnps: parsing {a.gnps_mgf}')
        run(iter_gnps_mgf(a.gnps_mgf, a.limit))
        log(f'gnps: {dict(counts["gnps"])}')

    meta = pd.DataFrame(rows, columns=['ik14', 'smiles', 'formula', 'M', 'prec_mz', 'ppm', 'adduct', 'mode',
                                       'source', 'library', 'record_id', 'instrument', 'licence'])
    log(f'{len(meta)} spectra before dedup; deduplicating')
    keep = dedup(meta, spectra) if len(meta) else np.zeros(0, bool)
    for src, n in meta.loc[~keep, 'source'].value_counts().items():
        counts[src]['dedup'] += int(n)
    order = np.where(keep)[0]
    order = order[np.lexsort((meta['record_id'].to_numpy()[order],
                              meta['source'].map(SOURCE_PRIORITY).to_numpy()[order]))]
    meta = meta.iloc[order].reset_index(drop=True)
    spectra = [spectra[i] for i in order]

    train_ik = set()
    if a.train and Path(a.train).exists():
        import pyarrow.parquet as pq
        train_ik = set(pq.read_table(a.train, columns=['inchikey14']).column(0).unique().to_pylist())
    meta['in_train'] = meta['ik14'].isin(train_ik)
    for src, n in meta['source'].value_counts().items():
        counts[src]['kept'] = int(n)

    mz, it, off = common.flat_store(spectra)
    meta.to_parquet(out / 'ext_meta.parquet', index=False)
    np.savez(out / 'ext_spec.npz', mz=mz, it=it, off=off)

    def summ(d):
        return {'spectra': int(len(d)), 'unique_ik14': int(d['ik14'].nunique()),
                'spectra_not_in_train': int((~d['in_train']).sum()),
                'unique_ik14_not_in_train': int(d.loc[~d['in_train'], 'ik14'].nunique())}

    report = {
        'built_utc': dt.datetime.now(dt.timezone.utc).isoformat(timespec='seconds'),
        'massbank_release': MASSBANK_RELEASE, 'urls': URLS, 'manifest': manifest,
        'mona': 'skipped: bulk exports at mona.fiehnlab.ucdavis.edu require a logged-in account (HTTP 401); '
                'mona.massbank.us does not resolve',
        'filters': {'banned_regex': RE_BANNED.pattern, 'in_silico_regex': RE_INSILICO.pattern,
                    'gnps_bad_quality': sorted(GNPS_BAD_QUALITY), 'putative_gnps_libs': sorted(PUTATIVE_GNPS_LIBS),
                    'max_ppm': MAX_PPM, 'dedup': 'same ik14+adduct, |dprec|<=0.01, cosine>=0.99 @0.005 Da',
                    'adducts': list(common.ADDUCTS)},
        'stage_order': STAGES,
        'counts': {s: {k: int(c.get(k, 0)) for k in STAGES} for s, c in counts.items()},
        'total': summ(meta) if len(meta) else {},
        'per_source': {s: summ(d) for s, d in meta.groupby('source')},
        'train_unique_ik14': len(train_ik),
        'licences': {str(k): int(v) for k, v in meta['licence'].fillna('unknown').value_counts().items()},
        'adducts': {k: int(v) for k, v in meta['adduct'].value_counts().items()},
        'modes': {k: int(v) for k, v in meta['mode'].value_counts().items()},
        'kept_per_library': {f'{s}:{l}': int(v) for (s, l), v in meta.groupby(['source', 'library']).size()
                             .sort_values(ascending=False).items()},
        'parsed_per_library': {f'{s}:{l}': int(v) for (s, l), v in lib_counts.most_common()},
        'n_peaks': int(len(mz)),
        'output_bytes': {p.name: p.stat().st_size for p in out.iterdir() if p.is_file()},
        'runtime_s': round(time.time() - t0),
    }
    json.dump(report, open(out / 'build_report.json', 'w'), indent=2)
    log(json.dumps({k: report[k] for k in ('counts', 'total', 'per_source', 'licences')}, indent=1))
    log(f'done in {time.time() - t0:.0f}s -> {out}')
    return report


if __name__ == '__main__':
    main()
