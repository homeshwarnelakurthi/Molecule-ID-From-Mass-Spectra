"""FF1 (formula-first class-2 ranking, research/ttt_model_designs.md) - prep: per molecule of the E2FF100 dumps, the
molecular formula of every dumped candidate, the molecule's target neutral mass and per-formula evidence
(precursor ppm, sub-formula explained fragment intensity).

python scripts/analysis/ff1_prep.py <pool_dir> <train.parquet> <train_exclude_rows.npy> <out.json> <eval_dir> [eval_dir...]
(eval_dir = kaggle_pkg/out_e2dump100_sK/eval with dump_top100.json + test_fixed.parquet)"""
import itertools
import json
import os
import re
import sys

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'kaggle_pkg', 'out_e2dump100_s0', 'e2code'))
try:
    import numba  # noqa: F401
except ImportError:                       # pv.py only needs numba for its jit kernels, not for neutral_mass
    import types
    _nb = types.ModuleType('numba'); _nb.njit = lambda *a, **k: (a[0] if a and callable(a[0]) else (lambda f: f))
    _nb.prange = range; sys.modules['numba'] = _nb
import pv  # noqa: E402  (same adduct table / neutral_mass as the dumped run)

from rdkit import Chem, RDLogger  # noqa: E402
from rdkit.Chem.rdMolDescriptors import CalcMolFormula  # noqa: E402
from rdkit.Chem.MolStandardize import rdMolStandardize  # noqa: E402

RDLogger.DisableLog('rdApp.*')
M = dict(pv.MASS); M.update(Li=7.0160034, Mg=23.9850417, Ca=39.9625909, Fe=55.9349375, Zn=63.9291422, Cu=62.9295975,
                            Co=58.9331950, As=74.9215965, Sn=119.9021947, Hg=201.9706430, Al=26.9815386, Mn=54.9380451)
E = pv.E
_TE = rdMolStandardize.TautomerEnumerator()


def canon_key(smi):
    try:
        m = Chem.MolFromSmiles(smi)
        return Chem.MolToInchiKey(_TE.Canonicalize(m))[:14] if m is not None else None
    except Exception:
        return None


def formula(smi):
    m = Chem.MolFromSmiles(smi)
    return CalcMolFormula(m) if m is not None else None


def parse(f):
    body = re.sub(r'[+-]\d*$', '', f)
    c = {}
    for el, n in re.findall(r'([A-Z][a-z]?)(\d*)', body):
        c[el] = c.get(el, 0) + (int(n) if n else 1)
    return c


def fmass(c):
    return sum(M.get(el, np.nan) * n for el, n in c.items())


_SUB = {}


def sub_masses(c, cap=3_000_000):
    """Sorted neutral masses of every sub-formula of composition c (H count kept free up to c['H'])."""
    key = tuple(sorted(c.items()))
    if key in _SUB: return _SUB[key]
    els = [e for e in c if c[e] > 0 and e in M]
    if np.prod([c[e] + 1 for e in els], dtype=float) > cap:
        _SUB[key] = None; return None
    out = np.zeros(1)
    for e in els:
        out = (out[:, None] + M[e] * np.arange(c[e] + 1)[None, :]).ravel()
    out = np.unique(out); _SUB[key] = out
    return out


def explained(c, mode, adducts, specs, precs):
    """Mean over spectra of the intensity fraction of fragment peaks (< prec - 1, >= 1% base, top 50) matched by a
    sub-formula ion of c: positive = sub-formula of M+H (or M+Na for Na adducts) minus an electron; negative = of M-H
    plus an electron. tol max(10 ppm, 3 mDa)."""
    vals = []
    for (mz, it), p, md, ad in zip(specs, precs, mode, adducts):
        mz = np.asarray(mz, float); it = np.asarray(it, float)
        if not len(mz): continue
        k = (mz < p - 1.0) & (it >= 0.01 * it.max())
        mz, it = mz[k], it[k]
        if not len(mz): continue
        o = np.argsort(-it)[:50]; mz, it = mz[o], it[o]
        ion = dict(c)
        if md > 0:
            if 'Na' in str(ad): ion['Na'] = ion.get('Na', 0) + 1
            else: ion['H'] = ion.get('H', 0) + 1
            shift = -E
        else:
            ion['H'] = max(0, ion.get('H', 0) - 1); shift = E
        sm = sub_masses(ion)
        if sm is None: return float('nan')
        tol = np.maximum(mz * 10e-6, 0.003)
        j = np.searchsorted(sm, mz - shift)
        d = np.full(len(mz), np.inf)
        for jj in (j - 1, j):
            ok = (jj >= 0) & (jj < len(sm))
            d[ok] = np.minimum(d[ok], np.abs(sm[jj[ok]] + shift - mz[ok]))
        vals.append(float(it[d <= tol].sum() / it.sum()))
    return float(np.mean(vals)) if vals else float('nan')


def main():
    pool_dir, train, excl_p, out = sys.argv[1:5]
    evals = sys.argv[5:]
    meta = pd.read_parquet(os.path.join(pool_dir, 'pool.parquet'), columns=['smiles', 'ik14', 'mass', 'in_ext'])
    tik = pq.read_table(train, columns=['inchikey14']).column(0).to_pylist()
    tik = np.asarray(tik, dtype=object); tik[np.load(excl_p).astype(np.int64)] = None
    keep = meta.in_ext.values | meta.ik14.isin(set(k for k in tik if k is not None)).values
    idx = np.where(keep)[0]
    psmi = meta.smiles.values[idx]; pmass = meta.mass.values[idx]
    print(f'pool {len(idx):,} structures', flush=True)
    res = {}; nchk = nbad = 0
    fcache = {}
    for ev in evals:
        D = json.load(open(os.path.join(ev, 'dump_top100.json')))
        te = pd.read_parquet(os.path.join(ev, 'test_fixed.parquet'))
        for mid, sub in te.groupby('molecule_id', sort=True):
            if mid not in D: continue
            d = D[mid]
            cand = np.asarray(d['cand'], np.int64)
            smis = psmi[cand]
            for j in range(min(3, len(cand))):          # index check vs dumped keys
                nchk += 1; nbad += canon_key(smis[j]) != d['keys'][j]
            fs = []
            for s in smis:
                if s not in fcache: fcache[s] = formula(s)
                fs.append(fcache[s])
            precs = sub.precursor_mz.values.astype(float)
            adds = list(sub.adduct.astype(str).values)
            nms = pv.neutral_mass(precs, np.asarray(adds, dtype=object))
            ok = np.isfinite(nms)
            target = float(np.median(nms[ok])) if ok.any() else float('nan')
            modes = np.where(sub.ionization_mode.astype(str).values == 'positive', 1, -1)
            specs = list(zip(sub.ms2_mzs.values, sub.ms2_normalized_intensities.values))
            fe = {}
            for f in set(x for x in fs if x):
                c = parse(f)
                fm = fmass(c) if not f.endswith(('+', '-')) else fmass(c) - (E if f.endswith('+') else -E)
                fe[f] = dict(ppm=(fm - target) / target * 1e6 if np.isfinite(target) else float('nan'),
                             expl=explained(c, modes, adds, specs, precs))
            res[mid] = dict(formula=fs, mass=[float(x) for x in pmass[cand]], target=target, fe=fe,
                            n_spec=int(len(sub)))
        print(ev, len(res), 'molecules', flush=True)
    ans_f = {}
    hs = pd.read_csv(os.path.join(os.path.dirname(excl_p), 'holdout_structures.csv'))
    for k, s in zip(hs.ik14, hs.smiles):
        ans_f[k] = formula(s)
    sol = pd.read_csv(os.path.join(os.path.dirname(excl_p), 'solution_meta.csv'))
    mid2ik = dict(zip(sol.molecule_id, sol.ik14))
    for mid in res:
        res[mid]['ans_formula'] = ans_f.get(mid2ik.get(mid))
    print(f'index check: {nbad} / {nchk} mismatches', flush=True)
    json.dump(res, open(out, 'w'))


if __name__ == '__main__':
    main()
