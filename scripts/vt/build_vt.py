"""Open build of the virtual natural-product tier ("VT"): every single-step derivative of every candidate-pool structure.

Replaces the public `ishankarnick/casmi26-vt0` dataset (no build code) with an equivalent tier we build ourselves.

Inputs (all already attached by the clean exp356 notebook):
  * the 45 single-step transforms of Ertugrul Ozer's MIT `casmi/derive.py`
    (dataset ahmedberatozer/casmi26-v3-models, code/casmi/derive.py), applied with derive.apply_transform
    (RDKit reaction SMARTS, sanitised products, at most 64 distinct products per (parent, transform));
  * the 710,701-structure candidate pool `pool_meta.parquet` (ahmedberatozer/casmi26-v2-pool: train + COCONUT + LOTUS).

Output layout = the vt0 layout read by the notebook's vt_core.py (PubChem-tier style):
  vt_mass.npy    float64 (n,)   monoisotopic neutral mass, ascending
  vt_off.npy     int64   (n+1,) byte offsets into vt_smiles.npy
  vt_smiles.npy  uint8   (..)   concatenated ASCII SMILES (RDKit canonical, stereo removed)
  vt_npar.npy    uint16  (n,)   number of distinct pool parents that yield the row
  vt_tfmask.npy  uint64  (n,)   bit t = produced by transform t (order of vt_tf_names.json)
  vt_tf_names.json              the 45 transform names
  (no vt_pc.npy: we have no PubChem membership; vt_core then treats every row as pc=1, which only matters for SKIP_PC.)
Rows whose canonical stereo-free SMILES is a pool structure are removed from the tier (the runtime also drops
pool metric keys). Those removed rows are kept separately as the POSITIVE examples of the realness prior
(scripts/vt/train_prior.py): `vt_pos_*` (same columns) - they are pool structures reachable in one step from
another pool structure, i.e. a leave-one-out "this derivative is a reported structure" label.
Per-row cheap descriptors (float16, see DESC_NAMES) are stored as vt_desc.npy / vt_pos_desc.npy for the prior.

Two stages (Kaggle CPU kernels; the 47.7 M-row set is too big for one 12 h session on 4 cores):
  python build_vt.py shard   --code <dir holding casmi/> --pool <dir of pool_meta.parquet> --shard i --nshards N --out <dir>
  python build_vt.py combine --shards <dir> [<dir> ...] --out <dir>
`shard` processes parents i, i+N, i+2N, ... and writes <out>/shard_<i>.parquet (deduplicated inside the shard).
`combine` deduplicates across shards (hash-partitioned so memory stays bounded), splits pool positives off,
mass-sorts and writes the vt_* arrays.
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import sys
import time

import numpy as np

DESC_NAMES = ['heavy', 'nC', 'nN', 'nO', 'nS', 'nP', 'nHal', 'rings', 'arom_rings', 'fsp3', 'hbd_lip', 'amide', 'rotb',
              'charge', 'ring_atom_frac', 'n_stereo_sites', 'sugar_like', 'mass']
ND = len(DESC_NAMES)
_G = {}


def _init(code_dir, pool_can):
    if code_dir not in sys.path:
        sys.path.insert(0, code_dir)
    from rdkit import RDLogger
    RDLogger.DisableLog('rdApp.*')
    from casmi import derive
    _G['derive'] = derive
    _G['names'] = tf_names(derive)
    _G['pool_can'] = pool_can


_SUGAR = None


_FRE = None


def _desc(m):
    """cheap stereo-free descriptors of a sanitised product (all C++ calls; no per-atom Python loop)"""
    import re
    from rdkit import Chem
    from rdkit.Chem import rdMolDescriptors as D
    global _SUGAR, _FRE
    if _SUGAR is None:
        _SUGAR = Chem.MolFromSmarts('[OX2;R1]1[CX4;R1][CX4;R1][CX4;R1][CX4;R1][CX4;R1]1')
        _FRE = re.compile(r'([A-Z][a-z]?)(\d*)')
    cnt = {}
    for el, n in _FRE.findall(D.CalcMolFormula(m).split('+')[0].split('-')[0]):
        cnt[el] = cnt.get(el, 0) + (int(n) if n else 1)
    heavy = m.GetNumHeavyAtoms(); ri = m.GetRingInfo()
    ring_atoms = len(set(i for r in ri.AtomRings() for i in r))
    return [heavy, cnt.get('C', 0), cnt.get('N', 0), cnt.get('O', 0), cnt.get('S', 0), cnt.get('P', 0),
            cnt.get('F', 0) + cnt.get('Cl', 0) + cnt.get('Br', 0) + cnt.get('I', 0),
            ri.NumRings(), D.CalcNumAromaticRings(m), D.CalcFractionCSP3(m), D.CalcNumLipinskiHBD(m), D.CalcNumAmideBonds(m),
            D.CalcNumRotatableBonds(m, D.NumRotatableBondsOptions.NonStrict), Chem.GetFormalCharge(m), ring_atoms / max(heavy, 1), D.CalcNumAtomStereoCenters(m),
            len(m.GetSubstructMatches(_SUGAR)), D.CalcExactMolWt(m)]


def _canon(smi):
    from rdkit import Chem
    m = Chem.MolFromSmiles(smi)
    return Chem.MolToSmiles(m, isomericSmiles=False) if m is not None else None


def _canon_chunk(smis):
    from rdkit import RDLogger
    RDLogger.DisableLog('rdApp.*')
    return [_canon(s) for s in smis]


def _parent(smi):
    """-> list of (smiles, tfmask, desc) of the distinct products of one parent (stereo-free canonical SMILES).
    Products come from derive.apply_transform (sanitised, <= 64 distinct per transform); stereo is removed and the
    RDKit canonical SMILES of the sanitised product is the row key (rare non-canonical round-trip variants stay as
    separate rows; the runtime deduplicates by metric key)."""
    from rdkit import Chem
    derive = _G['derive']; names = _G['names']
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        return []
    try:
        pcan = Chem.MolToSmiles(mol, isomericSmiles=False)
    except Exception:
        return []
    out = {}
    for t, name in enumerate(names):
        for m in derive.apply_transform(mol, name):
            try:
                Chem.RemoveStereochemistry(m)
                s = Chem.MolToSmiles(m, isomericSmiles=False)
                if s == pcan or not s or '.' in s:
                    continue
                v = out.get(s)
                if v is not None:
                    v[0] |= (1 << t); continue
                out[s] = [1 << t, _desc(m)]
            except Exception:
                continue
    return [(s, v[0], v[1]) for s, v in out.items()]


def _parent_chunk(smis):
    return [_parent(s) for s in smis]


def cmd_shard(a):
    import multiprocessing as mp
    import pandas as pd
    import pyarrow as pa, pyarrow.parquet as pq
    t0 = time.time()
    meta = pd.read_parquet(os.path.join(a.pool, 'pool_meta.parquet'))
    print('pool_meta columns', meta.columns.tolist(), len(meta), flush=True)
    scol = 'smiles' if 'smiles' in meta.columns else [c for c in meta.columns if 'smi' in c.lower()][0]
    allsmi = meta[scol].astype(str).tolist()
    nw = a.workers or os.cpu_count() or 4
    ctx = mp.get_context('fork' if sys.platform != 'win32' else 'spawn')
    # stereo-free canonical SMILES of the whole pool (to split pool structures off as prior positives)
    CH = 2000
    with ctx.Pool(nw) as P:
        pc = P.map(_canon_chunk, [allsmi[i:i + CH] for i in range(0, len(allsmi), CH)])
    pool_can = set(x for ch in pc for x in ch if x)
    print(f'pool canonical set {len(pool_can)} ({time.time()-t0:.0f}s)', flush=True)
    idx = list(range(a.shard, len(allsmi), a.nshards))
    if a.limit:
        idx = idx[:a.limit]
    par = [allsmi[i] for i in idx]
    print(f'shard {a.shard}/{a.nshards}: {len(par)} parents, {nw} workers', flush=True)
    rows = {}        # smiles -> [mask, npar, desc]
    CH = 50
    done = 0; nprod = 0
    with ctx.Pool(nw, initializer=_init, initargs=(a.code, None)) as P:
        for chunk in P.imap(_parent_chunk, [par[i:i + CH] for i in range(0, len(par), CH)], chunksize=1):
            for prods in chunk:
                for s, mk, d in prods:
                    nprod += 1
                    v = rows.get(s)
                    if v is None:
                        rows[s] = [mk, 1, np.asarray(d, np.float32).tobytes(), float(d[-1])]   # exact float64 mass kept apart
                    else:
                        v[0] |= mk; v[1] += 1
                done += 1
            if done % 20000 < CH:
                el = time.time() - t0
                print(f'  {done}/{len(par)} parents, {nprod} products, {len(rows)} unique, {el:.0f}s, eta {el/done*(len(par)-done):.0f}s', flush=True)
            if a.budget and time.time() - t0 > a.budget:
                raise SystemExit(f'budget {a.budget}s exceeded after {done} parents')
    print(f'shard done: {done} parents, {nprod} products, {len(rows)} unique ({time.time()-t0:.0f}s)', flush=True)
    os.makedirs(a.out, exist_ok=True)
    smis = list(rows.keys())
    mask = np.fromiter((rows[s][0] for s in smis), np.uint64, len(smis))
    npar = np.fromiter((rows[s][1] for s in smis), np.uint32, len(smis))
    desc = np.frombuffer(b''.join(rows[s][2] for s in smis), np.float32).reshape(len(smis), ND)
    mass = np.fromiter((rows[s][3] for s in smis), np.float64, len(smis))
    del rows
    inpool = np.fromiter((s in pool_can for s in smis), bool, len(smis))
    tb = pa.table({'smiles': pa.array(smis, pa.string()), 'mass': mass, 'tfmask': mask, 'npar': npar, 'inpool': inpool,
                   **{f'd_{n}': desc[:, k] for k, n in enumerate(DESC_NAMES)}})
    pq.write_table(tb, os.path.join(a.out, f'shard_{a.shard:02d}.parquet'), compression='zstd', row_group_size=1_000_000)
    json.dump(dict(shard=a.shard, nshards=a.nshards, parents=done, products=nprod, unique=len(smis), inpool=int(inpool.sum()),
                   secs=time.time() - t0, names=_names_from(a.code)), open(os.path.join(a.out, f'shard_{a.shard:02d}.json'), 'w'))
    print(f'wrote shard {a.shard}: {len(smis)} rows, {int(inpool.sum())} in pool ({time.time()-t0:.0f}s)', flush=True)


def _names_from(code_dir):
    if code_dir not in sys.path:
        sys.path.insert(0, code_dir)
    from casmi import derive
    return tf_names(derive)


def tf_names(derive):
    """derive.py's transforms with duplicate reaction SMARTS dropped (dehexose2 == dehexose): the 45 single-step
    transforms of the vt0 layout (bit order = this order)."""
    out, seen = [], set()
    for n, (sm, _) in derive._TRANSFORMS.items():
        if sm not in seen:
            seen.add(sm); out.append(n)
    return out


def _bucket(smis, nb):
    return np.fromiter((int.from_bytes(hashlib.blake2b(s.encode(), digest_size=4).digest(), 'little') % nb for s in smis),
                       np.int32, len(smis))


def cmd_combine(a):
    """Global dedup across shards: rows of every shard are hash-partitioned by SMILES into NB buckets (on disk), each bucket
    is deduplicated (mask OR, npar sum), then all buckets are concatenated and mass-sorted."""
    import pandas as pd
    import pyarrow as pa, pyarrow.parquet as pq, pyarrow.compute as pc
    t0 = time.time()
    files = sorted(f for d in a.shards for f in glob.glob(os.path.join(d, '**', 'shard_*.parquet'), recursive=True))
    metas = sorted(f for d in a.shards for f in glob.glob(os.path.join(d, '**', 'shard_*.json'), recursive=True))
    M = [json.load(open(f)) for f in metas]
    ns = {m['nshards'] for m in M}; got = sorted(m['shard'] for m in M)
    print('shards', got, 'of', ns, flush=True)
    assert len(ns) == 1 and got == list(range(ns.pop())), 'missing shards'
    names = M[0]['names']; assert len(names) == 45, len(names)
    tmp = os.path.join(a.work, 'buckets'); os.makedirs(tmp, exist_ok=True)
    NB = a.nbuckets
    writers = {}
    for f in files:
        pf = pq.ParquetFile(f)
        for rg in range(pf.num_row_groups):
            t = pf.read_row_group(rg)
            b = _bucket(t.column('smiles').to_pylist(), NB)
            for k in range(NB):
                sel = np.flatnonzero(b == k)
                if not len(sel):
                    continue
                part = t.take(pa.array(sel))
                if k not in writers:
                    writers[k] = pq.ParquetWriter(os.path.join(tmp, f'b{k:03d}.parquet'), part.schema, compression='lz4')
                writers[k].write_table(part)
        print(f'  partitioned {os.path.basename(f)} ({time.time()-t0:.0f}s)', flush=True)
    for w in writers.values():
        w.close()
    tier, pos = [], []
    for k in range(NB):
        p = os.path.join(tmp, f'b{k:03d}.parquet')
        if not os.path.exists(p):
            continue
        df = pd.read_parquet(p)
        n0 = len(df)
        df = df.sort_values('smiles', kind='stable').reset_index(drop=True)
        sm = df.smiles.values
        st = np.flatnonzero(np.r_[True, sm[1:] != sm[:-1]])          # first row of each distinct SMILES
        mk = np.bitwise_or.reduceat(df.tfmask.values.astype(np.uint64), st)
        npr = np.add.reduceat(df.npar.values.astype(np.int64), st)
        df = df.iloc[st].reset_index(drop=True)
        df['tfmask'] = mk; df['npar'] = npr
        for n in DESC_NAMES:
            df[f'd_{n}'] = df[f'd_{n}'].astype(np.float16)
        df['npar'] = np.minimum(df.npar.values, 65535).astype(np.uint16)
        for lst, sel in ((tier, ~df.inpool.values), (pos, df.inpool.values)):
            tb = pa.Table.from_pandas(df[sel].drop(columns=['inpool']), preserve_index=False)
            lst.append(tb.set_column(tb.schema.get_field_index('smiles'), 'smiles', tb.column('smiles').cast(pa.large_string())))   # > 2 GB of SMILES
        os.remove(p)
        if k % 8 == 0:
            print(f'  bucket {k}: {n0} -> {len(df)} rows ({time.time()-t0:.0f}s)', flush=True)
    os.makedirs(a.out, exist_ok=True)
    for pre, parts in (('vt_', tier), ('vt_pos_', pos)):
        T = pa.concat_tables(parts); del parts[:]
        mass = T.column('mass').to_numpy().astype(np.float64)
        o = np.argsort(mass, kind='stable')
        T = T.take(pa.array(o)); mass = mass[o]
        sm = T.column('smiles').combine_chunks(); assert sm.type == pa.large_string(), sm.type
        offs = np.frombuffer(sm.buffers()[1], np.int64)[sm.offset:sm.offset + len(sm) + 1].copy()
        data = np.frombuffer(sm.buffers()[2], np.uint8)[offs[0]:offs[-1]].copy(); offs -= offs[0]
        np.save(os.path.join(a.out, f'{pre}mass.npy'), mass)
        np.save(os.path.join(a.out, f'{pre}off.npy'), offs)
        np.save(os.path.join(a.out, f'{pre}smiles.npy'), data)
        np.save(os.path.join(a.out, f'{pre}npar.npy'), T.column('npar').to_numpy().astype(np.uint16))
        np.save(os.path.join(a.out, f'{pre}tfmask.npy'), T.column('tfmask').to_numpy().astype(np.uint64))
        D = np.stack([T.column(f'd_{n}').to_numpy().astype(np.float32) for n in DESC_NAMES], 1).astype(np.float16)
        np.save(os.path.join(a.out, f'{pre}desc.npy'), D)
        print(f'{pre}: {len(mass)} rows, smiles {len(data)/1e9:.2f} GB, mass {mass[0]:.2f}..{mass[-1]:.2f} ({time.time()-t0:.0f}s)', flush=True)
        # self-check: decode a few rows
        for i in (0, len(mass) // 2, len(mass) - 1):
            assert bytes(data[offs[i]:offs[i + 1]]).decode('ascii') == T.column('smiles')[i].as_py()
        del T, sm, data, offs, D
    json.dump(names, open(os.path.join(a.out, 'vt_tf_names.json'), 'w'))
    json.dump(DESC_NAMES, open(os.path.join(a.out, 'vt_desc_names.json'), 'w'))
    st = dict(shards=M, secs=time.time() - t0, n_tier=int(np.load(os.path.join(a.out, 'vt_mass.npy'), mmap_mode='r').shape[0]),
              n_pos=int(np.load(os.path.join(a.out, 'vt_pos_mass.npy'), mmap_mode='r').shape[0]))
    json.dump(st, open(os.path.join(a.out, 'vt_build_stats.json'), 'w'), indent=1)
    print('combine done', {k: v for k, v in st.items() if k != 'shards'}, flush=True)


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest='cmd', required=True)
    s = sp.add_parser('shard')
    s.add_argument('--code', required=True); s.add_argument('--pool', required=True); s.add_argument('--out', required=True)
    s.add_argument('--shard', type=int, required=True); s.add_argument('--nshards', type=int, required=True)
    s.add_argument('--workers', type=int, default=0); s.add_argument('--limit', type=int, default=0)
    s.add_argument('--budget', type=float, default=0)
    c = sp.add_parser('combine')
    c.add_argument('--shards', nargs='+', required=True); c.add_argument('--out', required=True)
    c.add_argument('--work', default='/tmp/vt_combine'); c.add_argument('--nbuckets', type=int, default=64)
    a = ap.parse_args()
    {'shard': cmd_shard, 'combine': cmd_combine}[a.cmd](a)


if __name__ == '__main__':
    main()
