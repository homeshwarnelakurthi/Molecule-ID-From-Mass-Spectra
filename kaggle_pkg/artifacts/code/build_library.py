"""Build the preprocessed reference library from train.parquet.

Output (data/work/<tag>/):
  lib_meta.parquet   one row per kept spectrum: row, ik14, struct_id, M_obs, ppm, adduct, mode, lib, family, ce
  lib_spec.npz       flat mz / intensity arrays + offsets (aligned with lib_meta)
  structs.parquet    struct_id, ik14, smiles, formula, M_formula

Usage: python -I scripts/baseline/build_library.py --tag holdout --exclude data/holdout/train_exclude_rows.npy
       python -I scripts/baseline/build_library.py --tag full            (for the Kaggle submission)
"""
import argparse
import re
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parent))
from common import ADDUCTS, DATA, ELECTRON, WORK, flat_store, needs_electron_fix, preprocess  # noqa: E402

MONO = {'C': 12.0, 'H': 1.00782503207, 'N': 14.0030740048, 'O': 15.99491461956, 'S': 31.97207100,
        'P': 30.97376163, 'F': 18.99840322, 'Cl': 34.96885268, 'Br': 78.9183371, 'I': 126.904473,
        'Si': 27.9769265325, 'B': 11.0093054, 'Se': 79.9165213, 'Na': 22.9897692809, 'K': 38.96370668,
        'As': 74.9215965, 'Sn': 119.9021947, 'Fe': 55.9349375, 'Co': 58.933195, 'Cu': 62.9295975,
        'Zn': 63.9291422, 'Mg': 23.9850417, 'Ca': 39.96259098, 'Al': 26.98153863, 'Li': 7.01600455,
        'Pt': 194.9647911, 'Hg': 201.970643, 'Gd': 157.9241039, 'Ge': 73.9211778, 'Ti': 47.9479463,
        'Mn': 54.9380451, 'Ni': 57.9353429, 'Cr': 51.9405075, 'Ag': 106.905097, 'Au': 196.9665687,
        'Te': 129.9062244, 'Bi': 208.9803987, 'Sb': 120.9038157, 'Ru': 101.9043493, 'W': 183.9509312,
        'Mo': 97.9054082, 'V': 50.9439595, 'Zr': 89.9047044, 'Pd': 105.903486, 'Rh': 102.905504,
        'Ir': 192.9629264, 'Os': 191.9614807, 'Re': 186.9557531, 'Tl': 204.9744275, 'Pb': 207.9766521,
        'Ga': 68.9255736, 'In': 114.903878, 'Cd': 113.9033585, 'Ba': 137.9052472, 'Sr': 87.9056121,
        'U': 238.0507882, 'Eu': 152.9212303, 'La': 138.9063533, 'Cs': 132.905451933, 'Rb': 84.911789738,
        'Be': 9.0121822, 'Sc': 44.9559119, 'Y': 88.9058483, 'Nb': 92.9063781, 'Ta': 180.9479958,
        'Hf': 179.94655, 'Tb': 158.9253468, 'Dy': 163.9291748, 'Ho': 164.9303221, 'Er': 165.9302931,
        'Tm': 168.9342133, 'Yb': 173.9388621, 'Lu': 174.9407718, 'Nd': 141.9077233, 'Sm': 151.9197324,
        'Pr': 140.9076528, 'Ce': 139.9054387, 'D': 2.0141017778}
FORMULA_RE = re.compile(r'([A-Z][a-z]?)(\d*)')


def formula_mass(f):
    if not isinstance(f, str) or not f:
        return np.nan
    f = f.split('+')[0].split('-')[0] if f[-1] in '+-' else f
    m = 0.0
    for el, n in FORMULA_RE.findall(f):
        if el not in MONO:
            return np.nan
        m += MONO[el] * (int(n) if n else 1)
    return m


def family(inst):
    s = str(inst).lower()
    if 'tims' in s:
        return 'timsTOF'
    if 'orbitrap' in s or 'qft' in s or 'itft' in s or 'hybrid ft' in s or s.startswith('ft'):
        return 'orbitrap'
    if 'tof' in s:
        return 'tof'
    if 'qq' in s or 'trap' in s or 'it' == s:
        return 'lowres'
    return 'other'


def process_rowgroup(args):
    path, rg, start, exclude, max_ppm, top_n, rel_floor = args
    pf = pq.ParquetFile(path)
    t = pf.read_row_group(rg, columns=['ingest_lib', 'inchikey14', 'normalized_smiles', 'molecular_formula',
                                       'ionization_mode', 'instrument_type', 'adduct', 'precursor_mz',
                                       'ms2_mzs', 'ms2_normalized_intensities', 'collision_energy_ev'])
    df = t.to_pandas()
    df['row'] = np.arange(start, start + len(df))
    df = df[~np.isin(df['row'].to_numpy(), exclude)]
    df = df[df['adduct'].isin(ADDUCTS.keys())]
    keep_meta, spectra = [], []
    fm_cache = {}
    for r in df.itertuples(index=False):
        n, z, d = ADDUCTS[r.adduct]
        if abs(z) != 1:
            continue
        prec = r.precursor_mz
        fix = needs_electron_fix(r.ingest_lib, r.ionization_mode)
        if fix:
            prec -= ELECTRON
        M_obs = (prec - d) / n
        fm = fm_cache.get(r.molecular_formula)
        if fm is None:
            fm = fm_cache[r.molecular_formula] = formula_mass(r.molecular_formula)
        ppm = (M_obs - fm) / fm * 1e6 if fm == fm else np.nan
        if not (abs(ppm) <= max_ppm):
            continue
        mz = np.asarray(r.ms2_mzs, dtype=np.float64)
        if fix:
            mz = mz - ELECTRON
        sm, si = preprocess(mz, r.ms2_normalized_intensities, prec, top_n=top_n, rel_floor=rel_floor)
        if sm.size < 3:
            continue
        ce = r.collision_energy_ev
        ce = float(np.mean(ce)) if ce is not None and len(ce) else np.nan
        keep_meta.append((r.row, r.inchikey14, r.normalized_smiles, r.molecular_formula, fm, M_obs, ppm, r.adduct,
                          r.ionization_mode, r.ingest_lib, family(r.instrument_type), ce))
        spectra.append((sm, si))
    meta = pd.DataFrame(keep_meta, columns=['row', 'ik14', 'smiles', 'formula', 'M_formula', 'M_obs', 'ppm', 'adduct',
                                            'mode', 'lib', 'family', 'ce'])
    mz, it, off = flat_store(spectra)
    return meta, mz, it, off


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tag', required=True)
    ap.add_argument('--exclude', default=None)
    ap.add_argument('--max-ppm', type=float, default=15.0)
    ap.add_argument('--top-n', type=int, default=64)
    ap.add_argument('--rel-floor', type=float, default=0.01)
    ap.add_argument('--workers', type=int, default=4)
    a = ap.parse_args()
    out = WORK / a.tag
    out.mkdir(parents=True, exist_ok=True)
    path = str(DATA / 'train.parquet')
    exclude = np.sort(np.load(a.exclude)) if a.exclude else np.zeros(0, np.int64)
    pf = pq.ParquetFile(path)
    starts = np.concatenate([[0], np.cumsum([pf.metadata.row_group(i).num_rows for i in range(pf.num_row_groups)])])
    jobs = [(path, i, int(starts[i]), exclude, a.max_ppm, a.top_n, a.rel_floor) for i in range(pf.num_row_groups)]
    t0 = time.time()
    metas, mzs, its, offs = [], [], [], []
    base = 0
    with ProcessPoolExecutor(a.workers) as ex:
        for i, (meta, mz, it, off) in enumerate(ex.map(process_rowgroup, jobs)):
            metas.append(meta); mzs.append(mz); its.append(it); offs.append(off[1:] + base)
            base += len(mz)
            print(f'rowgroup {i}: kept {len(meta)} spectra  ({time.time() - t0:.0f}s)', flush=True)
    meta = pd.concat(metas, ignore_index=True)
    off = np.concatenate([[0]] + offs)
    # structure table
    st = (meta.groupby('ik14', sort=True)
          .agg(smiles=('smiles', 'first'), formula=('formula', 'first'), M_formula=('M_formula', 'first'),
               n_spec=('row', 'size'))
          .reset_index())
    st['struct_id'] = np.arange(len(st), dtype=np.int32)
    meta['struct_id'] = meta['ik14'].map(dict(zip(st.ik14, st.struct_id))).astype(np.int32)
    meta = meta.drop(columns=['smiles', 'formula'])
    meta.to_parquet(out / 'lib_meta.parquet', index=False)
    st.to_parquet(out / 'structs.parquet', index=False)
    np.savez(out / 'lib_spec.npz', mz=np.concatenate(mzs), it=np.concatenate(its), off=off)
    print(f'done: {len(meta)} spectra, {len(st)} structures, {time.time() - t0:.0f}s -> {out}')
    print(meta.groupby('lib').size().to_string())


if __name__ == '__main__':
    main()
