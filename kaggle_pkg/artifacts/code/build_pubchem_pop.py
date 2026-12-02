"""PubChem "popularity" counts per stereo-stripped InChIKey first block (ik14).

Builds a compact table  pubchem_pop.parquet  keyed by ik14 (same key as the candidate tables built by
scripts/data/build_candidate_dbs.py: first 14 characters of the PubChem InChIKey) with, per ik14:

  n_cid         number of PubChem CIDs sharing the ik14 (stereo-isomers, isotopologues, charge variants)
  n_sid         number of CID-SID links (deposited substances), SUM over those CIDs
  n_pmid        number of distinct (CID, PMID) links (PubMed articles), SUM over those CIDs
  n_patent      number of CID-patent links (patent publication numbers), SUM over those CIDs
  n_sid_max / n_pmid_max / n_patent_max   the same counts for the single best-documented CID (MAX over CIDs)

Aggregation choice: SUM is the primary column (an ik14 is "the compound regardless of stereo"; a natural product
deposited once as the defined stereo-isomer and 20 times flat should count 21 depositions). SUM can double-count a
PMID / patent linked to several stereo-CIDs, so the MAX columns are kept as a robust alternative.
popularity score used by public notebooks:  pop = ln(1 + n_sid) + ln(1 + n_pmid).

Only non-trivial rows are written:  n_sid > 1  or  n_pmid > 0  or  n_patent > 0.
A candidate that is in PubChem but absent from the table therefore has n_cid = 1, n_sid = 1, n_pmid = n_patent = 0;
a candidate that is not in PubChem at all has all counts 0 (use the pipeline's in_pubchem flag to tell them apart).

Upstream (NCBI PubChem FTP, public domain / NCBI terms; formats per Compound/Extras/README-Extras):
  https://ftp.ncbi.nlm.nih.gov/pubchem/Compound/Extras/CID-SID.gz        CID <tab> SID <tab> type   (1.9 GB)
        type 1 = standardised form of the deposited substance, 2 = component, ...; ALL link types are counted
  https://ftp.ncbi.nlm.nih.gov/pubchem/Compound/Extras/CID-PMID.gz       CID <tab> PMID <tab> type  (0.3 GB)
        not CID-sorted; one (CID, PMID) pair can occur with several types -> distinct pairs are counted
  https://ftp.ncbi.nlm.nih.gov/pubchem/Compound/Extras/CID-Patent.gz     CID <tab> publication no.  (6.1 GB)
  https://ftp.ncbi.nlm.nih.gov/pubchem/Compound/Extras/CID-InChI-Key.gz  CID <tab> InChI <tab> key  (6.9 GB)
No NIST / METLIN / SIRIUS data is involved.

Method (streaming, roughly 10 GB RAM, 15 GB scratch disk, about 1 h on a 4-core Kaggle CPU notebook):
  1. per-CID counts in dense int32 arrays indexed by CID (CID-SID, CID-PMID, CID-Patent);
  2. stream CID-InChI-Key.gz, attach the counts to every CID, split rows by the first letter of ik14;
  3. per letter: group by ik14 (sum / max / count), drop trivial rows, sort by ik14;
  4. write one parquet sorted by ik14 (zstd, 1M-row groups -> row-group min/max statistics allow range lookups),
     pubchem_pop_summary.json (row counts, histograms, download manifest with md5) and, if --keys is given, the
     exact counts for a list of ik14 keys (pubchem_pop_keys.parquet, includes trivial rows; in_pubchem = key seen
     in CID-InChI-Key.gz).

Usage:
  python -I scripts/data/build_pubchem_pop.py --out data/external_rebuilt/pubchem_pop --raw data/raw \
        [--keys keys.txt[.gz]] [--no-patent] [--pubchem-full DIR]   # DIR: pubchem_full table, coverage check only
On Kaggle (kaggle_pkg/pop_build/casmi26-pubchem-pop.py is a verbatim copy of this file) all paths are auto-detected.
"""
import argparse
import datetime as dt
import glob
import gzip
import hashlib
import json
import os
import shutil
import sys
import threading
import time
import urllib.request

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.csv as pacsv
import pyarrow.parquet as pq

BASE_URL = 'https://ftp.ncbi.nlm.nih.gov/pubchem/Compound/Extras/'
FILES = {'sid': 'CID-SID.gz', 'pmid': 'CID-PMID.gz', 'patent': 'CID-Patent.gz', 'inchikey': 'CID-InChI-Key.gz'}
T0 = time.time()
ON_KAGGLE = os.path.isdir('/kaggle/working')
N0 = 200_000_000          # initial size of the per-CID arrays (grown on demand)


def log(msg):
    print(f'[{time.time() - T0:7.0f}s] {msg}', flush=True)


def free_gb(p):
    try:
        return shutil.disk_usage(p).free / 1e9
    except OSError:
        return -1


def md5sum(path, block=1 << 22):
    h = hashlib.md5()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(block), b''):
            h.update(b)
    return h.hexdigest()


def download(key, raw, manifest):
    """Resumable download (HTTP Range, 20 attempts) + md5 check against NCBI's published .md5."""
    url = BASE_URL + FILES[key]
    dst = os.path.join(raw, FILES[key])
    os.makedirs(raw, exist_ok=True)
    if not os.path.exists(dst):
        log(f'{key}: downloading {url}')
        tmp = dst + '.part'
        for attempt in range(20):
            have = os.path.getsize(tmp) if os.path.exists(tmp) else 0
            req = urllib.request.Request(url, headers={'Range': f'bytes={have}-'} if have else {})
            try:
                with urllib.request.urlopen(req, timeout=120) as r:
                    total = int(r.headers.get('Content-Length', 0)) + (have if r.status == 206 else 0)
                    with open(tmp, 'ab' if r.status == 206 else 'wb') as f:
                        shutil.copyfileobj(r, f, length=1 << 22)
                if not total or os.path.getsize(tmp) == total:
                    break
            except OSError as e:
                if getattr(e, 'code', None) == 416:      # range not satisfiable -> already complete
                    break
                log(f'{key}: attempt {attempt} interrupted at '
                    f'{os.path.getsize(tmp) if os.path.exists(tmp) else 0} B ({e}); resuming')
                time.sleep(10)
        else:
            raise RuntimeError(f'{key}: download did not complete')
        os.replace(tmp, dst)
    else:
        log(f'{key}: exists {dst}, skipping download')
    digest = md5sum(dst)
    ref = None
    try:
        with urllib.request.urlopen(url + '.md5', timeout=60) as r:
            ref = r.read().decode().split()[0]
        if ref != digest:
            log(f'{key}: WARNING md5 {digest} != upstream {ref} (upstream file updated during download?)')
    except OSError as e:
        log(f'{key}: could not fetch upstream md5 ({e})')
    manifest[key] = {'url': url, 'bytes': os.path.getsize(dst), 'md5': digest, 'upstream_md5': ref,
                     'downloaded_utc': dt.datetime.now(dt.timezone.utc).isoformat(timespec='seconds')}
    log(f'{key}: {os.path.getsize(dst) / 1e9:.2f} GB, md5 {digest} ({"matches" if ref == digest else "UNVERIFIED"})')
    return dst


def stream(path, names, keep, types, block=64 << 20):
    rd = pacsv.open_csv(
        pa.input_stream(str(path), compression='gzip'),
        read_options=pacsv.ReadOptions(column_names=names, block_size=block),
        parse_options=pacsv.ParseOptions(delimiter='\t', quote_char=False, escape_char=False),
        convert_options=pacsv.ConvertOptions(include_columns=keep, column_types=types))
    while True:
        try:
            yield rd.read_next_batch()
        except StopIteration:
            return


class Counts:
    """Dense per-CID int32 counter that grows with the largest CID seen."""

    def __init__(self):
        self.a = np.zeros(N0, np.int32)

    def add(self, cid):
        if not len(cid):
            return
        u, c = np.unique(cid, return_counts=True)
        if u[0] < 0:
            raise ValueError('negative CID')
        if u[-1] >= len(self.a):
            self.a = np.concatenate([self.a, np.zeros(int(u[-1]) + 10_000_000 - len(self.a), np.int32)])
        self.a[u] += c.astype(np.int32)

    def get(self, cid):
        out = np.zeros(len(cid), np.int32)
        ok = cid < len(self.a)
        out[ok] = self.a[cid[ok]]
        return out


def count_sid(path, stats):
    cnt, rows, types = Counts(), 0, {}
    for b in stream(path, ['cid', 'sid', 'type'], ['cid', 'type'], {'cid': pa.int64(), 'type': pa.int8()}):
        cnt.add(b.column('cid').to_numpy())
        t, c = np.unique(b.column('type').to_numpy(), return_counts=True)
        for k, v in zip(t.tolist(), c.tolist()):
            types[k] = types.get(k, 0) + v
        rows += b.num_rows
    stats['CID-SID'] = {'rows': rows, 'cids': int((cnt.a > 0).sum()), 'rows_by_link_type': types}
    log(f'CID-SID: {stats["CID-SID"]}')
    return cnt


def count_pmid(path, stats):
    keys, rows = [], 0
    for b in stream(path, ['cid', 'pmid', 'type'], ['cid', 'pmid'], {'cid': pa.int64(), 'pmid': pa.int64()}):
        cid, pmid = b.column('cid').to_numpy(), b.column('pmid').to_numpy()
        assert not len(cid) or (cid.max() < 2 ** 31 and pmid.max() < 2 ** 32 and pmid.min() >= 0)
        keys.append(np.unique((cid.astype(np.uint64) << np.uint64(32)) | pmid.astype(np.uint64)))
        rows += b.num_rows
    k = np.unique(np.concatenate(keys))            # distinct (CID, PMID) pairs (the file repeats pairs per type)
    del keys
    cnt = Counts()
    cnt.add((k >> np.uint64(32)).astype(np.int64))
    stats['CID-PMID'] = {'rows': rows, 'distinct_pairs': int(len(k)), 'cids': int((cnt.a > 0).sum())}
    log(f'CID-PMID: {stats["CID-PMID"]}')
    return cnt


def count_patent(path, stats):
    cnt, rows = Counts(), 0
    for i, b in enumerate(stream(path, ['cid', 'pub'], ['cid'], {'cid': pa.int64()})):
        cnt.add(b.column('cid').to_numpy())
        rows += b.num_rows
        if i % 100 == 0:
            log(f'CID-Patent batch {i}: {rows:,} rows')
    stats['CID-Patent'] = {'rows': rows, 'cids': int((cnt.a > 0).sum())}
    log(f'CID-Patent: {stats["CID-Patent"]}')
    return cnt


LETTERS = [chr(65 + i) for i in range(26)]
AGG = [('cid', 'count'), ('n_sid', 'sum'), ('n_pmid', 'sum'), ('n_patent', 'sum'),
       ('n_sid', 'max'), ('n_pmid', 'max'), ('n_patent', 'max')]
COLS = ['ik14', 'n_cid', 'n_sid', 'n_pmid', 'n_patent', 'n_sid_max', 'n_pmid_max', 'n_patent_max']


def aggregate(kp, sid, pmid, patent, stats):
    """Stream CID-InChI-Key.gz; yield (letter, frame of ALL ik14 starting with that letter, sorted by ik14)."""
    buckets = {c: [] for c in LETTERS}
    rows = bad = 0
    for i, b in enumerate(stream(kp, ['cid', 'inchi', 'inchikey'], ['cid', 'inchikey'],
                                 {'cid': pa.int64(), 'inchikey': pa.string()})):
        cid = b.column('cid').to_numpy()
        ik = pc.utf8_slice_codeunits(b.column('inchikey'), 0, 14)
        t = pa.table({'ik14': ik, 'cid': pa.array(cid),
                      'n_sid': pa.array(sid.get(cid)), 'n_pmid': pa.array(pmid.get(cid)),
                      'n_patent': pa.array(patent.get(cid) if patent is not None else np.zeros(len(cid), np.int32))})
        ok = pc.fill_null(pc.match_substring_regex(t['ik14'], '^[A-Z]{14}$'), False)
        bad += len(t) - int(pc.sum(ok).as_py() or 0)
        t = t.filter(ok)
        first = pc.utf8_slice_codeunits(t['ik14'], 0, 1)
        for c in LETTERS:
            s = t.filter(pc.equal(first, c))
            if len(s):
                buckets[c].append(s)
        rows += b.num_rows
        if i % 50 == 0:
            log(f'CID-InChI-Key batch {i}: {rows:,} CIDs')
    stats['CID-InChI-Key'] = {'rows': rows, 'rows_without_valid_key': bad}
    log(f'CID-InChI-Key: {stats["CID-InChI-Key"]}')
    for c in LETTERS:
        parts = buckets.pop(c)
        if not parts:
            continue
        g = pa.concat_tables(parts).group_by('ik14').aggregate(AGG).to_pandas()
        del parts
        g = g.rename(columns={'cid_count': 'n_cid', 'n_sid_sum': 'n_sid', 'n_pmid_sum': 'n_pmid',
                              'n_patent_sum': 'n_patent'})[COLS]
        for col in COLS[1:]:
            g[col] = g[col].astype(np.int32)
        yield c, g.sort_values('ik14', kind='stable').reset_index(drop=True)


def read_keys(path):
    op = gzip.open if str(path).endswith('.gz') else open
    with op(path, 'rt') as f:
        return sorted({ln.strip() for ln in f if len(ln.strip()) == 14})


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--out', default=None)
    ap.add_argument('--raw', default=None, help='download directory (needs ~15 GB)')
    ap.add_argument('--keys', default=None, help='optional text file (one ik14 per line) -> pubchem_pop_keys.parquet')
    ap.add_argument('--pubchem-full', default=None, help='pubchem_full directory for a key-coverage check')
    ap.add_argument('--no-patent', action='store_true')
    ap.add_argument('--keep-raw', action='store_true')
    a = ap.parse_args()
    if ON_KAGGLE:                                        # auto-detect everything inside a Kaggle notebook
        scratch = max([p for p in ['/kaggle/temp', '/tmp'] if os.path.isdir(p)], key=free_gb)
        a.out = a.out or '/kaggle/working'
        a.raw = a.raw or f'{scratch}/pop_raw'
        hit = sorted(glob.glob('/kaggle/input/**/pop_keys*.txt*', recursive=True), key=len)
        a.keys = a.keys or (hit[0] if hit else None)
        hit = sorted(glob.glob('/kaggle/input/**/pubchem_full/index.json', recursive=True), key=len)
        a.pubchem_full = a.pubchem_full or (os.path.dirname(hit[0]) if hit else None)
        log(f'kaggle: cpus {os.cpu_count()}, scratch {scratch} ({free_gb(scratch):.0f} GB free), keys {a.keys}, '
            f'pubchem_full {a.pubchem_full}')

        def heartbeat():
            while True:
                time.sleep(600)
                log(f'heartbeat: free scratch {free_gb(scratch):.1f} GB')
        threading.Thread(target=heartbeat, daemon=True).start()
    assert a.out and a.raw, '--out and --raw are required outside Kaggle'
    os.makedirs(a.out, exist_ok=True)
    print('versions: python ' + sys.version.split()[0] + f' numpy={np.__version__} pandas={pd.__version__} '
          f'pyarrow={pa.__version__}', flush=True)
    manifest, stats = {}, {}

    def drop(p):
        if not a.keep_raw:
            os.remove(p)

    p = download('sid', a.raw, manifest)
    sid = count_sid(p, stats)
    drop(p)
    p = download('pmid', a.raw, manifest)
    pmid = count_pmid(p, stats)
    drop(p)
    patent = None
    if not a.no_patent:
        p = download('patent', a.raw, manifest)
        patent = count_patent(p, stats)
        drop(p)
    kp = download('inchikey', a.raw, manifest)

    keys = read_keys(a.keys) if a.keys else None
    key_hits = []
    out_path = os.path.join(a.out, 'pubchem_pop.parquet')
    schema = pa.schema([('ik14', pa.string())] + [(c, pa.int32()) for c in COLS[1:]])
    writer = pq.ParquetWriter(out_path, schema, compression='zstd', compression_level=9)
    n_all = n_kept = 0
    hist = {c: np.zeros(64, np.int64) for c in ['n_sid', 'n_pmid', 'n_patent', 'n_cid']}   # log2-binned histograms
    for letter, g in aggregate(kp, sid, pmid, patent, stats):
        n_all += len(g)
        for c in hist:
            hist[c] += np.bincount(np.floor(np.log2(g[c].to_numpy() + 1.0)).astype(int), minlength=64)[:64]
        if keys is not None:
            key_hits.append(g[g.ik14.isin(keys)])
        g = g[(g.n_sid > 1) | (g.n_pmid > 0) | (g.n_patent > 0)]
        n_kept += len(g)
        writer.write_table(pa.Table.from_pandas(g, schema=schema, preserve_index=False), row_group_size=1_000_000)
        log(f'letter {letter}: kept {len(g):,} (running: {n_kept:,} of {n_all:,} ik14)')
    writer.close()
    drop(kp)

    summary = {'table': 'pubchem_pop.parquet', 'columns': COLS, 'sorted_by': 'ik14', 'row_group_size': 1_000_000,
               'rows': n_kept, 'ik14_in_pubchem': n_all, 'bytes': os.path.getsize(out_path),
               'row_filter': 'n_sid > 1 or n_pmid > 0 or n_patent > 0',
               'defaults_for_missing_rows': {'in PubChem': {'n_cid': 1, 'n_sid': 1, 'n_pmid': 0, 'n_patent': 0},
                                             'not in PubChem': 'all 0'},
               'aggregation': 'n_* = SUM over CIDs sharing the ik14, n_*_max = MAX over those CIDs',
               'log2_histograms_all_ik14 (bin b: 2^b-1 <= n < 2^(b+1)-1)':
                   {c: h[:int(np.nonzero(h)[0].max()) + 1].tolist() for c, h in hist.items() if h.any()},
               'inputs': stats, 'downloads': manifest}
    if keys is not None:
        K = pd.concat(key_hits, ignore_index=True) if key_hits else pd.DataFrame(columns=COLS)
        K['in_pubchem'] = True
        K = pd.DataFrame({'ik14': keys}).merge(K, on='ik14', how='left')
        K['in_pubchem'] = K['in_pubchem'].notna()
        for c in COLS[1:]:
            K[c] = K[c].fillna(0).astype(np.int32)
        K.to_parquet(os.path.join(a.out, 'pubchem_pop_keys.parquet'), index=False)
        summary['keys'] = {'file': 'pubchem_pop_keys.parquet', 'n_keys': len(keys),
                           'in_pubchem': int(K.in_pubchem.sum()),
                           'non_trivial': int(((K.n_sid > 1) | (K.n_pmid > 0) | (K.n_patent > 0)).sum())}
        log(f'keys: {summary["keys"]}')
    if a.pubchem_full:                                    # coverage check against the candidate table (every 10th part)
        P = pq.read_table(out_path, columns=['ik14']).column('ik14')
        ix = json.load(open(os.path.join(a.pubchem_full, 'index.json')))
        tot = hit = 0
        for part in ix['parts'][::10]:
            k = pq.read_table(os.path.join(a.pubchem_full, part['file']), columns=['ik14']).column('ik14')
            tot += len(k)
            hit += int(pc.sum(pc.is_in(k, value_set=P)).as_py() or 0)
        summary['pubchem_full_check'] = {'candidate_rows_checked': tot, 'with_non_trivial_counts': hit,
                                         'fraction': round(hit / max(tot, 1), 4)}
        log(f'pubchem_full check: {summary["pubchem_full_check"]}')
    summary['runtime_min'] = round((time.time() - T0) / 60, 1)
    json.dump(summary, open(os.path.join(a.out, 'pubchem_pop_summary.json'), 'w'), indent=1)
    print(json.dumps(summary, indent=1), flush=True)
    log(f'done: {n_kept:,} rows, {os.path.getsize(out_path) / 1e6:.0f} MB')


if __name__ == '__main__':
    main()
