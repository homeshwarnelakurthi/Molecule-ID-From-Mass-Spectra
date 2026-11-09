"""Shared utilities for the CASMI 2026 baseline pipeline.

Everything here must run identically on Kaggle (offline) and locally.
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np

ROOT = Path(os.environ.get('CASMI_ROOT', Path(__file__).resolve().parents[2]))
DATA = ROOT / 'data'
WORK = DATA / 'work'          # derived artefacts (library, fingerprints, models)
WORK.mkdir(parents=True, exist_ok=True)

PROTON = 1.007276467
ELECTRON = 0.000548580
H2O = 18.010564684

# adduct -> (n_M, charge, delta) with  m/z = (n_M * M + delta) / |charge|
ADDUCTS = {
    '[M+H]+': (1, 1, PROTON),
    '[M+NH4]+': (1, 1, 18.033825568),
    '[M+Na]+': (1, 1, 22.989218),
    '[M+K]+': (1, 1, 38.963158),
    '[M-H2O+H]+': (1, 1, PROTON - H2O),
    '[M-2H2O+H]+': (1, 1, PROTON - 2 * H2O),
    '[M]+': (1, 1, -ELECTRON),
    '[M-H]-': (1, -1, -PROTON),
    '[M-H2O-H]-': (1, -1, -PROTON - H2O),
    '[M+CH2O2-H]-': (1, -1, 44.998202),   # formate: M + HCOO-
    '[M+Cl]-': (1, -1, 34.969402),
    '[M+C2H4O2-H]-': (1, -1, 59.013852),
    '[2M+H]+': (2, 1, PROTON),
    '[2M+Na]+': (2, 1, 22.989218),
    '[2M+NH4]+': (2, 1, 18.033825568),
    '[2M+K]+': (2, 1, 38.963158),
    '[2M-H]-': (2, -1, -PROTON),
    '[2M+CH2O2-H]-': (2, -1, 44.998202),
    '[M+2H]2+': (1, 2, 2 * PROTON),
    '[M-2H]2-': (1, -2, -2 * PROTON),
}
TEST_ADDUCTS = ['[M+H]+', '[M+NH4]+', '[M-H2O+H]+', '[M-2H2O+H]+', '[M+Na]+', '[M+K]+',
                '[M-H]-', '[M-H2O-H]-', '[M+CH2O2-H]-', '[M+Cl]-']
ADDUCT_ID = {a: i for i, a in enumerate(TEST_ADDUCTS)}


def neutral_mass(precursor_mz: float, adduct: str) -> float:
    if adduct not in ADDUCTS:
        return np.nan
    n, z, d = ADDUCTS[adduct]
    return (precursor_mz * abs(z) - d) / n


def ion_mz(M: float, adduct: str) -> float:
    n, z, d = ADDUCTS[adduct]
    return (n * M + d) / abs(z)


def needs_electron_fix(ingest_lib: str | None, ionization_mode: str, instrument_type: str | None = None) -> bool:
    """Enveda positive-mode spectra in train.parquet are +1 electron mass too high (host thread 746954;
    measured +0.68 mDa). The hidden test was corrected, so we correct train/holdout enveda rows."""
    if ionization_mode != 'positive':
        return False
    if ingest_lib is not None:
        return str(ingest_lib).startswith('enveda')
    return instrument_type == 'timsTOF'


def preprocess(mzs, ints, precursor_mz, *, top_n=64, rel_floor=0.01, mz_min=30.0, drop_precursor=True):
    """Clean one spectrum. Returns (mz float32, sqrt-intensity float32 L2-normalised), sorted by m/z."""
    mzs = np.asarray(mzs, dtype=np.float64)
    ints = np.asarray(ints, dtype=np.float64)
    if mzs.size == 0:
        return np.zeros(0, np.float32), np.zeros(0, np.float32)
    hi = precursor_mz - 0.5 if drop_precursor else precursor_mz + 2.0
    keep = (mzs >= mz_min) & (mzs <= hi) & (ints > 0)
    mzs, ints = mzs[keep], ints[keep]
    if mzs.size == 0:
        return np.zeros(0, np.float32), np.zeros(0, np.float32)
    ints = ints / ints.max()
    keep = ints >= rel_floor
    mzs, ints = mzs[keep], ints[keep]
    if mzs.size > top_n:
        idx = np.argpartition(-ints, top_n)[:top_n]
        mzs, ints = mzs[idx], ints[idx]
    order = np.argsort(mzs)
    mzs, ints = mzs[order], np.sqrt(ints[order])
    ints = ints / (np.linalg.norm(ints) + 1e-12)
    return mzs.astype(np.float32), ints.astype(np.float32)


def flat_store(spectra):
    """List of (mz, it) -> (mz_flat, it_flat, offsets)."""
    lens = np.fromiter((len(m) for m, _ in spectra), dtype=np.int64, count=len(spectra))
    off = np.zeros(len(spectra) + 1, np.int64)
    np.cumsum(lens, out=off[1:])
    mz = np.concatenate([m for m, _ in spectra]) if len(spectra) else np.zeros(0, np.float32)
    it = np.concatenate([i for _, i in spectra]) if len(spectra) else np.zeros(0, np.float32)
    return mz.astype(np.float32), it.astype(np.float32), off
