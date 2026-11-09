"""Pass 1: per-spectrum scalar features from train.parquet (row group by row group) + test.parquet.

Output: research/eda_cache/spec_feats.parquet (one row per train spectrum, with row index `rid`)
        research/eda_cache/test_feats.parquet
        research/eda_cache/peak_int_hist.npz  (per-lib histogram of log10 normalized intensity)
"""
import sys, time, hashlib
import numpy as np, pandas as pd, pyarrow as pa, pyarrow.parquet as pq

sys.stdout.reconfigure(encoding='utf-8')
ROOT = 'D:/Enveda CASMI 2026'
OUT = f'{ROOT}/research/eda_cache'
ISO = 1.003355
LOGBINS = np.linspace(-7, 0, 71)


def list_parts(col):
    col = col.combine_chunks() if isinstance(col, pa.ChunkedArray) else col
    off = col.offsets.to_numpy().astype(np.int64)
    off = off - off[0]
    vals = col.flatten().to_numpy(zero_copy_only=False).astype(np.float64)
    return vals, off


def decimals(x):
    d = np.full(x.shape, 7, np.int8)
    for k in range(6, -1, -1):
        ok = np.abs(np.round(x, k) - x) < 1e-9 * np.maximum(1, np.abs(x))
        d[ok] = k
    return d


def features(tbl):
    n = tbl.num_rows
    mz, off = list_parts(tbl['ms2_mzs'])
    it, off2 = list_parts(tbl['ms2_normalized_intensities'])
    assert np.array_equal(off, off2)
    cnt = np.diff(off)
    seg = np.repeat(np.arange(n), cnt)
    nonempty = cnt > 0
    starts = off[:-1]
    f = {}
    f['n_pk'] = cnt
    red = lambda fn, a, fill: np.where(nonempty, fn.reduceat(a, np.minimum(starts, max(len(a) - 1, 0))) if len(a) else fill, fill)
    f['int_min'] = red(np.minimum, it, np.nan)
    f['int_max'] = red(np.maximum, it, np.nan)
    f['mz_min'] = red(np.minimum, mz, np.nan)
    f['mz_max'] = red(np.maximum, mz, np.nan)
    f['int_sum'] = np.bincount(seg, it, n)
    for t in (0.001, 0.005, 0.01, 0.05):
        f[f'n_ge_{t}'] = np.bincount(seg, it >= t, n).astype(np.int32)
    dec = decimals(mz)
    f['mz_dec'] = np.where(nonempty, np.maximum.reduceat(dec, np.minimum(starts, max(len(dec) - 1, 0))) if len(dec) else 0, -1)
    # sortedness
    dif = np.diff(mz)
    same = seg[1:] == seg[:-1]
    f['unsorted'] = np.bincount(seg[1:][same & (dif < 0)], minlength=n) > 0
    # min spacing within spectrum (resolution / centroiding hint)
    gap = np.where(same, dif, np.inf)
    mg = np.full(n, np.inf)
    np.minimum.at(mg, seg[1:], gap)
    f['min_gap'] = mg
    # precursor-related
    prec = tbl['precursor_mz'].to_numpy(zero_copy_only=False)
    pseg = prec[seg]
    near = np.abs(mz - pseg) <= 0.01
    pi = np.zeros(n); np.maximum.at(pi, seg[near], it[near]); f['prec_int'] = pi
    above = mz > pseg + 0.5
    f['n_above_prec'] = np.bincount(seg, above, n).astype(np.int32)
    f['int_above_prec'] = np.bincount(seg, it * above, n)
    d = mz - pseg
    piso = (np.abs(d - ISO) < 0.02) | (np.abs(d - 2 * ISO) < 0.02) | (np.abs(d - 3 * ISO) < 0.03)
    ab2 = above & ~piso
    f['n_above_prec_noniso'] = np.bincount(seg, ab2, n).astype(np.int32)
    f['int_above_prec_noniso'] = np.bincount(seg, it * ab2, n)
    f['int_prec_iso'] = np.bincount(seg, it * piso, n)
    # isotope candidates: peak at m+1.00336 (+-0.01) with lower intensity than parent
    key = seg * 1e5 + mz
    order = np.argsort(key, kind='stable')
    ks = key[order]
    lo = np.searchsorted(ks, key + ISO - 0.01)
    hi = np.searchsorted(ks, key + ISO + 0.01)
    has = hi > lo
    iso = np.zeros(len(mz), bool)
    src = np.nonzero(has)[0]
    tgt = order[lo[has]]  # first match is enough
    lower = it[tgt] < it[src]
    iso[tgt[lower]] = True
    f['n_iso'] = np.bincount(seg, iso, n).astype(np.int32)
    f['int_iso'] = np.bincount(seg, it * iso, n)
    # top-k intensity share
    o2 = np.lexsort((-it, seg))
    rank = np.empty(len(it), np.int64)
    rank[o2] = np.arange(len(it)) - starts[seg[o2]]
    for k in (5, 10, 20, 50, 100):
        f[f'top{k}_share'] = np.bincount(seg, it * (rank < k), n) / np.maximum(f['int_sum'], 1e-12)
    # hashes: exact (4dp mz, 4dp int) and mz-only (3dp)
    bm = np.round(mz, 4).tobytes(); bi = np.round(it, 4).tobytes(); bm3 = np.round(mz, 3).tobytes()
    h_exact = np.empty(n, np.int64); h_mz = np.empty(n, np.int64)
    for i in range(n):
        a, b = off[i] * 8, off[i + 1] * 8
        h_exact[i] = int.from_bytes(hashlib.blake2b(bm[a:b] + bi[a:b], digest_size=8).digest(), 'little', signed=True)
        h_mz[i] = int.from_bytes(hashlib.blake2b(bm3[a:b], digest_size=8).digest(), 'little', signed=True)
    f['h_exact'] = h_exact; f['h_mz'] = h_mz
    # CE
    ce, coff = list_parts(tbl['collision_energy_ev'])
    ccnt = np.diff(coff)
    cseg = np.repeat(np.arange(n), ccnt)
    f['n_ce'] = ccnt
    cmin = np.full(n, np.nan); cmax = np.full(n, np.nan)
    if len(ce):
        np.fmin.at(cmin, cseg, ce); np.fmax.at(cmax, cseg, ce)
    f['ce_min'] = cmin; f['ce_max'] = cmax
    f['ce_mean'] = np.bincount(cseg, ce, n) / np.maximum(ccnt, 1)
    f['ce_mean'][ccnt == 0] = np.nan
    return pd.DataFrame(f), it, seg


def main():
    meta_cols = ['ingest_lib', 'inchikey14', 'molecular_formula', 'ionization_mode', 'instrument_type', 'adduct', 'adduct_orig',
                 'precursor_mz', 'precursor_error_ppm', 'base_peak_intensity', 'collision_energy_orig', 'collision_energy_orig_units']
    pf = pq.ParquetFile(f'{ROOT}/data/train.parquet')
    parts = []; hists = {}; rid0 = 0
    t0 = time.time()
    for g in range(pf.metadata.num_row_groups):
        tbl = pf.read_row_group(g, columns=meta_cols + ['ms2_mzs', 'ms2_normalized_intensities', 'collision_energy_ev'])
        feat, it, seg = features(tbl)
        meta = tbl.select(meta_cols).to_pandas()
        df = pd.concat([meta, feat], axis=1)
        df.insert(0, 'rid', np.arange(rid0, rid0 + len(df)))
        rid0 += len(df)
        libs = meta['ingest_lib'].to_numpy()[seg]
        lit = np.log10(np.clip(it, 1e-7, 1))
        for lib in np.unique(libs):
            h, _ = np.histogram(lit[libs == lib], LOGBINS)
            hists[lib] = hists.get(lib, 0) + h
        parts.append(df)
        print(f'rg {g} rows {len(df)} t={time.time() - t0:.0f}s', flush=True)
        del tbl, feat, it, seg
    out = pd.concat(parts, ignore_index=True)
    out.to_parquet(f'{OUT}/spec_feats.parquet')
    # test
    tt = pq.read_table(f'{ROOT}/data/test.parquet')
    feat, it, seg = features(tt)
    meta = tt.drop_columns(['ms2_mzs', 'ms2_normalized_intensities', 'collision_energy_ev']).to_pandas()
    tdf = pd.concat([meta, feat], axis=1)
    tdf.to_parquet(f'{OUT}/test_feats.parquet')
    h, _ = np.histogram(np.log10(np.clip(it, 1e-7, 1)), LOGBINS); hists['TEST(visible)'] = h
    np.savez(f'{OUT}/peak_int_hist.npz', bins=LOGBINS, **{k: v for k, v in hists.items()})
    print('done', len(out), time.time() - t0)


if __name__ == '__main__':
    main()
