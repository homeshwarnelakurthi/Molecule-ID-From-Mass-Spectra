"""Engine 2 (two-ranker engine), eligible rebuild.

Adapted from `casmi_engine.py` as embedded in the public 0.465 pipeline (frozen cell 32 of the exp356 notebook,
ENG_FILES['casmi_engine.py']), which in turn follows prvsiyan's analog-propagation notebook. The per-molecule
channels (library entropy similarity incl. adduct-shifted matches, analog propagation, MetFrag-lite) and the
feature blocks are kept verbatim. Changes, all marked `# E2:`:

  * candidate pool: our own build (scripts/engine2/build_pool.py) instead of the prvsiyan / sergiomalv /
    franciscoangulo copies; training structures are taken from the pool's `in_train` rows that are present in the
    (possibly holdout-reduced) library, exactly like the original added the library's structures;
  * spectrum -> fingerprint model: our PeakFormer `fpnet2` (scripts/baseline/fp_model2.py, Morgan-2048 r2, trained
    with the holdout structures excluded) instead of prvsiyan's fp-models-v2; its logits are scored against the
    candidates' Morgan-2048 bits (pool `mfp`), the analog features use the pool's own `fp` bits;
  * simulation hooks for building training rows on train.parquet: `excl_rows` (class-1 simulation: the query's own
    spectra are hidden from the library) and `excl_p` (class-2 simulation: every spectrum of the true structure is
    hidden from the library and analog search, the structure stays in the candidate pool);
  * rankers are fitted on our rows (scripts/engine2/build_rank_rows.py) instead of prvsiyan's rank_train.npz and
    megayak's sim_rank_rows_nofp.npz; GBM settings, priors, seeds and the 0.88 / 0.12 rank blend are unchanged.
"""
import glob
import json
import os
import re as _re
import sys
import time

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow as pa  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

import pv  # noqa: E402
from pv import CFG  # noqa: E402

CFG.N_ANALOG = 200          # E2: the public eng_runner.py sets E.CFG.N_ANALOG = 200 before running the engine
ELECTRON = 0.00054857990    # E2: enveda positive-mode train spectra carry +1 electron (host thread 746954)
_MONO = dict(C=12.0, H=1.00782503207, N=14.0030740048, O=15.9949146196, S=31.97207100, P=30.97376163,
             Cl=34.96885268, Br=78.9183371, F=18.99840322, I=126.904473, Si=27.9769265325, Se=79.9165213,
             Na=22.9897692809, K=38.96370668, B=11.0093054, As=74.9215965, Fe=55.9349375, D=2.0141017778)
_TOK = _re.compile(r"([A-Z][a-z]?)(\d*)")


def formula_mass(f):
    if not isinstance(f, str) or not f: return np.nan
    m = 0.0
    for el, n in _TOK.findall(f):
        if el not in _MONO: return np.nan
        m += _MONO[el] * (int(n) if n else 1)
    return m


POOL = None


class RANK:
    W_A = (0.35, 0.55)          # as set by the public eng_runner.py
    SEEDS = (0, 1)              # as set by the public eng_runner.py
    GBM = dict(max_depth=6, max_iter=500, learning_rate=0.03, min_samples_leaf=80, l2_regularization=1.0)


PV_PRIORS = (0.30, 0.60)        # fit_pv_rankers defaults
PV_SEEDS = (0, 1, 2, 3)
OURS_BLOCKS = ("base", "libx", "anapol", "fragx")   # E2: = the `blocks` array of megayak's sim_rank_rows_nofp.npz
T0 = time.time()


def log(msg):
    print(f"[{time.time()-T0:6.0f}s] {msg}", flush=True)


def find(name, roots=("/kaggle/input",)):
    for root in roots:
        hits = glob.glob(os.path.join(root, "**", name), recursive=True)
        if hits: return sorted(hits, key=len)[0]
    raise FileNotFoundError(name)


# ---------------------------------------------------------------------------------------------
# library (verbatim, plus E2: optional excluded rows -> treated as absent from the library)
# ---------------------------------------------------------------------------------------------
def load_library(path, exclude_rows=None):
    f = pq.ParquetFile(path)
    n_rows = f.metadata.num_rows
    npk = 0
    for i in range(f.num_row_groups):
        c = f.read_row_group(i, columns=["ms2_mzs"]).column(0).combine_chunks()
        npk += len(c.values)
    off = np.zeros(n_rows + 1, np.int64)
    allmz = np.empty(npk, np.float32); allin = np.empty(npk, np.float32)
    prec, add, pol, ik, smi = [], [], [], [], []
    fo, tims, fam = [], [], []
    r0 = p0 = 0
    for i in range(f.num_row_groups):
        t = f.read_row_group(i, columns=["inchikey14", "normalized_smiles", "adduct", "precursor_mz", "ionization_mode",
                                         "ms2_mzs", "ms2_normalized_intensities", "molecular_formula", "instrument_type"])
        mzc = t.column("ms2_mzs").combine_chunks(); itc = t.column("ms2_normalized_intensities").combine_chunks()
        o = mzc.offsets.to_numpy().astype(np.int64)
        n = len(o) - 1; k = int(o[-1] - o[0])
        allmz[p0:p0 + k] = mzc.values.to_numpy(zero_copy_only=False)[o[0]:o[-1]]
        allin[p0:p0 + k] = itc.values.to_numpy(zero_copy_only=False)[o[0]:o[-1]]
        off[r0 + 1:r0 + n + 1] = p0 + (o[1:] - o[0])
        prec.append(t.column("precursor_mz").to_numpy(zero_copy_only=False).astype(np.float64))
        add += t.column("adduct").cast(pa.string()).to_pylist()
        pol.append(np.array(t.column("ionization_mode").cast(pa.string()).to_pylist(), dtype=object) == "positive")
        ik += t.column("inchikey14").cast(pa.string()).to_pylist()
        smi += t.column("normalized_smiles").cast(pa.string()).to_pylist()
        fo += t.column("molecular_formula").cast(pa.string()).to_pylist()
        _it = t.column("instrument_type").cast(pa.string()).to_pylist()
        tims.append(np.array([isinstance(x, str) and x.lower().replace("-", "").replace(" ", "") == "timstof" for x in _it]))
        fam.append(np.array([FAMILIES.index(family(x)) for x in _it], np.int8))      # M2: instrument family
        r0 += n; p0 += k
        del t, mzc, itc
    prec = np.concatenate(prec); add = np.asarray(add, dtype=object)
    pol = np.where(np.concatenate(pol), 1, -1).astype(np.int8)
    nmp = pv.neutral_mass(prec, add)
    _fm = {x: formula_mass(x) for x in set(v for v in fo if isinstance(v, str))}
    nmf = np.array([_fm.get(x, np.nan) if isinstance(x, str) else np.nan for x in fo])
    nm = np.where(np.isfinite(nmf), nmf, nmp)
    tims = np.concatenate(tims); fam = np.concatenate(fam)
    log(f"library mass index: formula {np.isfinite(nmf).mean():.1%}, timsTOF rows {tims.mean():.1%}")
    del fo
    ik = np.asarray(ik, dtype=object); smi = np.asarray(smi, dtype=object)
    ik_all = ik.copy()                                                     # E2: true labels (for simulations)
    if exclude_rows is not None and len(exclude_rows):                     # E2: holdout library
        ik[np.asarray(exclude_rows, np.int64)] = None; smi[np.asarray(exclude_rows, np.int64)] = None
        log(f"E2: {len(exclude_rows):,} library rows excluded")
    return dict(off=off, mz=allmz, it=allin, prec=prec, nm=nm, pol=pol, tims=tims, fam=fam, add=add,
                ik=ik, smi=smi, ik_all=ik_all)


# ---------------------------------------------------------------------------------------------
# candidate pool  (E2: our build_pool.py output instead of the COCONUT / ChEBI-LMSD / PubChemLite copies)
# ---------------------------------------------------------------------------------------------
def load_pool(pool_dir, train_keys):
    meta = pd.read_parquet(os.path.join(pool_dir, "pool.parquet"), columns=["smiles", "ik14", "mass", "in_train", "in_ext"])
    keep = meta.in_ext.values | meta.ik14.isin(train_keys).values      # library structures + external DBs
    idx = np.where(keep)[0]
    fp = np.load(os.path.join(pool_dir, "fp.npy"), mmap_mode="r")
    mfp = np.load(os.path.join(pool_dir, "mfp.npy"), mmap_mode="r")
    nbits = int(len(np.load(os.path.join(pool_dir, "bits.npy"))))
    P = dict(fp=np.ascontiguousarray(fp[idx]), mfp=np.ascontiguousarray(mfp[idx]), mass=meta.mass.values[idx],
             keys=meta.ik14.values[idx].astype(object), smiles=meta.smiles.values[idx].astype(object), nbits=nbits)
    P["k2i"] = pd.Series(np.arange(len(idx)), index=P["keys"]); P["k2i"] = P["k2i"][~P["k2i"].index.duplicated()]
    log(f"pool {len(idx):,} structures ({int(meta.in_ext.values[idx].sum()):,} external, "
        f"{int((~meta.in_ext.values[idx]).sum()):,} library-only); analog bits {nbits}")
    return P


def canon_key(smi):
    from rdkit import Chem, RDLogger
    from rdkit.Chem.MolStandardize import rdMolStandardize
    RDLogger.DisableLog("rdApp.*")
    g = canon_key.__dict__
    if "te" not in g: g["te"] = rdMolStandardize.TautomerEnumerator()
    try:
        m = Chem.MolFromSmiles(smi)
        return Chem.MolToInchiKey(g["te"].Canonicalize(m))[:14] if m is not None else None
    except Exception:
        return None


def pool_fps(idx):
    return np.unpackbits(np.asarray(POOL["fp"][np.asarray(idx, np.int64)]), axis=1)[:, :POOL["nbits"]]


def pool_mfps(idx):   # E2: model-space (Morgan-2048 r2) candidate bits
    return np.unpackbits(np.asarray(POOL["mfp"][np.asarray(idx, np.int64)]), axis=1)


def pool_window(t, ppm):
    a = np.searchsorted(POOL["mass"], t * (1 - ppm / 1e6), "left")
    b = np.searchsorted(POOL["mass"], t * (1 + ppm / 1e6), "right")
    return np.arange(a, b)


# ---------------------------------------------------------------------------------------------
# PC: full-PubChem pool extension (class 2).  Opt-in with E2_PC=<dir of our pubchem_full build>
# (scripts/data/build_candidate_dbs.py pubchem_full; NCBI CID-SMILES / CID-Mass / CID-InChI-Key, 104M rows).
# Per query molecule: every clean PubChem structure in the +-PPM_WIN window that is not already in the pool is scored
# by its Morgan-2048 r2 bits against the PeakFormer logits (log-likelihood up to a per-molecule constant = bits . z);
# the top E2_PC_K enter the pool with both fingerprint spaces, before the library index and ranking are built.
# ---------------------------------------------------------------------------------------------
PC_STATS = {}


def _pc_mfp_job(smiles):
    from rdkit import Chem, RDLogger
    from rdkit.Chem import rdFingerprintGenerator
    RDLogger.DisableLog("rdApp.*")
    mm = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    out = np.zeros((len(smiles), 256), np.uint8); ok = np.zeros(len(smiles), bool)
    for i, s in enumerate(smiles):
        try:
            m = Chem.MolFromSmiles(s)
            if m is None: continue
            out[i] = np.packbits(mm.GetFingerprintAsNumPy(m).astype(np.uint8)); ok[i] = True
        except Exception:
            pass
    return out, ok


def _pc_full_job(smiles):
    """Pool conventions (build_pool.py): stereo removed, canonical SMILES; analog bits (10,407 before bits.npy)."""
    from rdkit import Chem, RDLogger
    from rdkit.Chem import MACCSkeys, rdFingerprintGenerator
    RDLogger.DisableLog("rdApp.*")
    m2 = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=4096)
    m3 = rdFingerprintGenerator.GetMorganGenerator(radius=3, fpSize=4096)
    rk = rdFingerprintGenerator.GetRDKitFPGenerator(fpSize=2048, maxPath=6)
    mm = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    n = len(smiles)
    full = np.zeros((n, 10407), np.uint8); mfp = np.zeros((n, 256), np.uint8); ok = np.zeros(n, bool); smi = [None] * n
    for i, s in enumerate(smiles):
        try:
            m = Chem.MolFromSmiles(s)
            if m is None: continue
            Chem.RemoveStereochemistry(m)
            full[i] = np.concatenate([m2.GetFingerprintAsNumPy(m).astype(np.uint8), m3.GetFingerprintAsNumPy(m).astype(np.uint8),
                                      rk.GetFingerprintAsNumPy(m).astype(np.uint8), np.array(MACCSkeys.GenMACCSKeys(m), np.uint8)])
            mfp[i] = np.packbits(mm.GetFingerprintAsNumPy(m).astype(np.uint8)); smi[i] = Chem.MolToSmiles(m); ok[i] = True
        except Exception:
            pass
    return full, mfp, ok, smi


def _pc_map(fn, items, workers, chunk):
    from concurrent.futures import ProcessPoolExecutor
    jobs = [items[i:i + chunk] for i in range(0, len(items), chunk)]
    if workers <= 1: return [fn(j) for j in jobs]
    with ProcessPoolExecutor(workers) as ex:
        return list(ex.map(fn, jobs))


def pc_extend(pc_dir, queries, k, workers, bits_path, dump_n=0):
    """queries: list of (mid, target_mass, zlog or None). Appends the kept PubChem structures to POOL (re-sorted by mass).
    Must run before L['row_p'] / build_index (pool indices change)."""
    global POOL
    t0 = time.time()
    idx = json.load(open(os.path.join(pc_dir, "index.json")))
    q = [x for x in queries if x[2] is not None and np.isfinite(x[1])]
    if not q: return
    T = np.array([x[1] for x in q]); lo = T * (1 - CFG.PPM_WIN / 1e6); hi = T * (1 + CFG.PPM_WIN / 1e6)
    known = set(POOL["keys"].tolist())
    if os.environ.get("E2_PC_EXCLUDE"):   # holdout only: structures that must stay out of reach (simulated class-3 answers)
        known |= set(open(os.environ["E2_PC_EXCLUDE"]).read().split())
    U_s, U_k, U_m, uid = [], [], [], {}
    win = [[] for _ in q]
    for p in idx["parts"]:
        sel = np.where((hi >= p["min_mass"]) & (lo <= p["max_mass"]))[0]
        if not len(sel): continue
        t = pq.read_table(os.path.join(pc_dir, p["file"]), columns=["smiles", "ik14", "mass", "multi", "charged", "isotopic"])
        m = t.column("mass").to_numpy()
        bad = t.column("multi").to_numpy() | t.column("charged").to_numpy() | t.column("isotopic").to_numpy()
        sm = t.column("smiles").to_numpy(zero_copy_only=False); ik = t.column("ik14").to_numpy(zero_copy_only=False)
        for j in sel:
            a = np.searchsorted(m, lo[j], "left"); b = np.searchsorted(m, hi[j], "right")
            for r in range(a, b):
                if bad[r]: continue
                key = ik[r]
                if key in known: continue
                u = uid.get(key)
                if u is None:
                    u = uid[key] = len(U_s); U_s.append(sm[r]); U_k.append(key); U_m.append(float(m[r]))
                win[j].append(u)
        del t
    log(f"PC: {len(U_s):,} unique PubChem window structures for {len(q)} molecules "
        f"(median window {int(np.median([len(w) for w in win])) if win else 0}) in {time.time() - t0:.0f}s")
    res = _pc_map(_pc_mfp_job, U_s, workers, 20000)
    MF = np.concatenate([r[0] for r in res]); OK = np.concatenate([r[1] for r in res]); del res
    log(f"PC: Morgan bits for {int(OK.sum()):,}/{len(OK):,} in {time.time() - t0:.0f}s")
    keep = set()
    for (mid, tgt, z), w in zip(q, win):
        w = np.array([u for u in w if OK[u]], np.int64)
        if not len(w): PC_STATS[str(mid)] = dict(n=0, top=[]); continue
        s = np.unpackbits(MF[w], axis=1).astype(np.float32) @ np.asarray(z, np.float32)
        o = np.argsort(-s, kind="mergesort")
        keep.update(w[o[:k]].tolist())
        PC_STATS[str(mid)] = dict(n=int(len(w)), top=[U_k[u] for u in w[o[:dump_n]]] if dump_n else [])
    del MF
    kl = sorted(keep)
    res = _pc_map(_pc_full_job, [U_s[u] for u in kl], workers, 2000)
    full = np.concatenate([r[0] for r in res]); mfp = np.concatenate([r[1] for r in res])
    ok = np.concatenate([r[2] for r in res]); smi = [s for r in res for s in r[3]]; del res
    bits = np.load(bits_path)
    fp = np.packbits(full[:, bits][ok], axis=1); del full
    nb = POOL["fp"].shape[1]
    if fp.shape[1] < nb: fp = np.pad(fp, ((0, 0), (0, nb - fp.shape[1])))
    kl = np.array(kl, np.int64)[ok]
    new = dict(fp=fp, mfp=mfp[ok], mass=np.array([U_m[u] for u in kl]), keys=np.array([U_k[u] for u in kl], dtype=object),
               smiles=np.array([s for s, o_ in zip(smi, ok) if o_], dtype=object))
    n0 = len(POOL["mass"])
    NP = {f: np.concatenate([POOL[f], new[f]]) for f in ("fp", "mfp", "mass", "keys", "smiles")}
    o = np.argsort(NP["mass"], kind="mergesort")
    NP = {f: v[o] for f, v in NP.items()}
    NP["pc"] = o >= n0
    k2i = pd.Series(np.arange(len(NP["keys"])), index=NP["keys"]); NP["k2i"] = k2i[~k2i.index.duplicated()]
    POOL.update(NP)   # one step: a failure above leaves the original pool untouched
    log(f"PC: pool {n0:,} -> {len(POOL['mass']):,} (+{len(kl):,} PubChem, K {k}) in {time.time() - t0:.0f}s")


# ---------------------------------------------------------------------------------------------
# index (verbatim)
# ---------------------------------------------------------------------------------------------
def _reps(L, rows):
    npk = np.diff(L["off"])[rows]
    df = pd.DataFrame({"row": rows, "p": L["row_p"][rows], "npk": npk, "tims": L["tims"][rows]})
    df = df.sort_values(["p", "tims", "npk", "row"], ascending=[True, False, False, True]).drop_duplicates("p")
    rep = df.row.values; rep_nm = L["nm"][rep]
    o = np.argsort(rep_nm, kind="mergesort"); rep = rep[o]
    roff, rmz, rit = pv.clean_store(rep, L["off"], L["mz"], L["it"], CFG.INT_FLOOR, CFG.MAX_PEAKS, CFG.INT_POWER, CFG.ENT_WEIGHT)
    return dict(rep=rep, rep_p=L["row_p"][rep], rep_nm=L["nm"][rep], roff=roff, rmz=rmz, rit=rit)


def build_index(L):
    ok = np.isfinite(L["nm"]) & (L["row_p"] >= 0)
    rows = np.where(ok)[0]
    o = np.argsort(L["nm"][rows], kind="mergesort")
    I = dict(lib_rows=rows[o], lib_nm=L["nm"][rows[o]])
    I["all"] = _reps(L, rows)
    I["pos"] = _reps(L, rows[L["pol"][rows] == 1])
    I["neg"] = _reps(L, rows[L["pol"][rows] == -1])
    log(f"index: {len(rows):,} library rows; representatives {len(I['all']['rep']):,}")
    return I


# ---------------------------------------------------------------------------------------------
# per-molecule channels (verbatim + E2 simulation exclusions)
# ---------------------------------------------------------------------------------------------
def clean(mz, it):
    return pv._clean(np.asarray(mz, np.float32), np.asarray(it, np.float32),
                     CFG.INT_FLOOR, CFG.MAX_PEAKS, CFG.INT_POWER, CFG.ENT_WEIGHT)


def analog_search(R, Q, target):
    lo = np.searchsorted(R["rep_nm"], target - CFG.ANALOG_WIN, "left")
    hi = np.searchsorted(R["rep_nm"], target + CFG.ANALOG_WIN, "right")
    asim = np.zeros(hi - lo, np.float32)
    if hi > lo and Q:
        shift = (target - R["rep_nm"][lo:hi]).astype(np.float32)
        for qm, qp in Q:
            asim = np.maximum(asim, pv.search_shift_pre(qm, qp, lo, hi, R["roff"], R["rmz"], R["rit"], CFG.MZ_TOL, shift))
    return R["rep_p"][lo:hi], asim


def top_analogs(p, s, excl_p=-1):
    if excl_p >= 0 and len(p):                       # E2: class-2 simulation: the true structure is not in the library
        k = p != excl_p; p, s = p[k], s[k]
    if len(p) == 0: return []
    df = pd.DataFrame({"p": p, "s": s}).groupby("p", sort=False).s.max().sort_values(ascending=False, kind="mergesort")
    return list(zip(df.index[:CFG.N_ANALOG].astype(int), df.values[:CFG.N_ANALOG].astype(float)))


def molecule_channels(L, I, specs, precs, pols, target, excl_rows=None, excl_p=-1):
    Q = [clean(a, b) for a, b in specs]
    keep = [i for i, (a, _) in enumerate(Q) if len(a)]
    Q = [Q[i] for i in keep]; precs = np.asarray(precs)[keep]; pols = np.asarray(pols)[keep]
    tol = target * CFG.PPM_WIN / 1e6
    lo = np.searchsorted(I["lib_nm"], target - tol, "left"); hi = np.searchsorted(I["lib_nm"], target + tol, "right")
    crow = I["lib_rows"][lo:hi]
    if excl_rows is not None and len(crow):          # E2: class-1 simulation: the query spectra are not in the library
        crow = crow[~np.isin(crow, excl_rows)]
    if excl_p >= 0 and len(crow):                    # E2: class-2 simulation
        crow = crow[L["row_p"][crow] != excl_p]
    u, inv = np.unique(L["row_p"][crow], return_inverse=True)
    M = np.zeros((max(len(Q), 1), len(u)), np.float32); MS = np.zeros_like(M)
    for j, (qm, qp) in enumerate(Q):
        if len(crow) == 0: break
        s = pv.search(qm, qp, crow, L["off"], L["mz"], L["it"], CFG.MZ_TOL, CFG.INT_FLOOR, CFG.MAX_PEAKS,
                      CFG.INT_POWER, CFG.ENT_WEIGHT)
        np.maximum.at(M[j], inv, s)
        sh = (precs[j] - L["prec"][crow]).astype(np.float32)
        s2 = pv.search_shift_rows(qm, qp, crow, L["off"], L["mz"], L["it"], CFG.MZ_TOL, CFG.INT_FLOOR, CFG.MAX_PEAKS,
                                  CFG.INT_POWER, CFG.ENT_WEIGHT, sh)
        np.maximum.at(MS[j], inv, s2)
    cnt = np.bincount(inv, minlength=len(u)).astype(np.float32)
    z = np.zeros(0, np.float32)
    lib = (u, M.max(0) if len(u) else z, M.mean(0) if len(u) else z, MS.max(0) if len(u) else z, cnt)
    p, s = analog_search(I["all"], Q, target)
    ana = top_analogs(p, s, excl_p)
    ps, ss = [], []
    for sign, name in ((1, "pos"), (-1, "neg")):
        QQ = [q for q, pl in zip(Q, pols) if pl == sign]
        if QQ:
            p, s = analog_search(I[name], QQ, target); ps.append(p); ss.append(s)
    anapol = top_analogs(np.concatenate(ps), np.concatenate(ss), excl_p) if ps else []
    return lib, ana, anapol


def parse_ce(v):
    try:
        a = np.abs(np.atleast_1d(np.asarray(v, float)))
        return float(a.mean()) if len(a) else 25.0
    except Exception:
        return 25.0


FAMILIES = ["timsTOF", "orbitrap", "tof", "lowres", "other"]   # M2: fp_molset.FAMILIES order


def family(inst):
    """Instrument family (same mapping as scripts/baseline/build_library.family)."""
    t = str(inst).lower()
    if "tims" in t: return "timsTOF"
    if "orbitrap" in t or "qft" in t or "itft" in t or "hybrid ft" in t or t.startswith("ft"): return "orbitrap"
    if "tof" in t: return "tof"
    if "qq" in t or "trap" in t or "it" == t: return "lowres"
    return "other"


# ---------------------------------------------------------------------------------------------
# E2: spectrum -> fingerprint model = our PeakFormer fpnet2 (replaces pv_fp / prvsiyan fp-models-v2)
# ---------------------------------------------------------------------------------------------
class FPModels:
    def __init__(self, paths, code_dir, dev=None):
        import torch
        if code_dir not in sys.path: sys.path.insert(0, code_dir)
        here = os.path.dirname(os.path.abspath(__file__))
        if here not in sys.path: sys.path.append(here)       # M2: fp_molset.py ships next to this file
        os.environ.setdefault("CASMI_ROOT", "/tmp/e2root")   # common.py creates <root>/data/work; inputs are read-only
        import fp_model2, common  # scripts/baseline (homeshwarrao/casmi26-baseline-artifacts/code)
        self.torch, self.F, self.C = torch, fp_model2, common
        self.dev = dev or ("cuda" if torch.cuda.is_available() else "cpu")
        self.molset = any(os.path.basename(p).startswith("molset") for p in paths)
        if self.molset:                                      # M2 MolSet-FP: one fingerprint from all spectra of a molecule
            assert len(paths) == 1, "MolSet runs alone"
            import fp_molset
            self.M = fp_molset
            self.models = [fp_molset.load_molset(paths[0], self.dev)]
        else:
            self.models = [fp_model2.load_model2(p, self.dev) for p in paths]
        self.fams = None
        log(f"E2 fp models: {len(self.models)} {'MolSet' if self.molset else 'PeakFormer'} on {self.dev}: "
            f"{[os.path.basename(p) for p in paths]}")

    def items(self, specs, precs, adducts, modes, ces, fams=None):
        """specs already electron-corrected; mirrors scripts/baseline/features.prepare_queries.
        fams: instrument family per spectrum (M2); the kept ones are stored in self.fams for logits()."""
        out, kf = [], []
        fams = fams if fams is not None else ["timsTOF"] * len(precs)
        for (mz, it), p, a, md, ce, fm in zip(specs, precs, adducts, modes, ces, fams):
            if a not in self.C.ADDUCTS: continue
            n, zc, d = self.C.ADDUCTS[a]
            if abs(zc) != 1: continue
            sm, si = self.C.preprocess(np.asarray(mz, np.float64), np.asarray(it, np.float64), float(p))
            if len(sm) < 3: continue
            out.append((sm, si, (float(p) * abs(zc) - d) / n, float(p), a, "positive" if md > 0 else "negative",
                        float(ce) if ce == ce else np.nan))
            kf.append(fm)
        self.fams = kf
        return out

    def logits(self, items):
        if not items: return None
        torch = self.torch
        if self.molset:   # probabilities of the molecule's first 8 spectra -> log-odds (same space as PeakFormer logits)
            pr = np.clip(self.M.predict_molecule(self.models[0], items, self.fams), 1e-6, 1 - 1e-6)
            return np.log(pr / (1 - pr)).astype(np.float32)
        with torch.no_grad():
            b = self.F.to_t(self.F.pack_rows(items), self.dev)
            z = [self.F.run_model(m, b).float().mean(0).cpu().numpy() for m in self.models]
        return np.mean(z, axis=0).astype(np.float32)


# ---------------------------------------------------------------------------------------------
# ranking features (verbatim blocks; E2: base passes model-space fingerprints)
# ---------------------------------------------------------------------------------------------
def _rel(v):
    v = np.asarray(v, np.float32)
    return [v, pv._rank_norm(v).astype(np.float32), v - (v.max() if len(v) else 0.0)]


def _analog_feats(cfp, ana):
    nc = len(cfp)
    if not ana: return np.zeros((nc, 5), np.float32)
    afp = pool_fps([p for p, _ in ana]).astype(np.float32); cf = cfp.astype(np.float32)
    inter = cf @ afp.T
    tan = inter / (cf.sum(1)[:, None] + afp.sum(1)[None, :] - inter + 1e-9)
    w = np.clip(np.array([s for _, s in ana], np.float32), 0, None)
    ap = (tan * (w ** 3)[None, :]).max(1)
    ap6 = (tan * (w ** 6)[None, :]).max(1)
    return np.column_stack(_rel(ap) + [ap6, np.full(nc, w[0])]).astype(np.float32)


def blk_base(r, cfp):
    ana = r["ana"]
    afp = pool_fps([p for p, _ in ana]) if ana else None
    sims = np.array([s for _, s in ana], np.float32)
    mfp = pool_mfps(r["cand"]) if r.get("zlog") is not None else None      # E2:
    return pv.rank_features(cfp, r["lib"], afp, sims, r["zlog"], r["frag"], model_fp=mfp)


def blk_mass(r, cfp):
    ppm = (POOL["mass"][r["cand"]] - r["target"]) / r["target"] * 1e6
    return np.column_stack([ppm, np.abs(ppm), np.abs(ppm + 1.5)]).astype(np.float32)


def blk_libx(r, cfp):
    cnt = np.log1p(r["lib_cnt"])
    return np.column_stack(_rel(r["lib_mean"]) + _rel(r["libsh"]) + [cnt, cnt - cnt.max()]).astype(np.float32)


def blk_anapol(r, cfp):
    return _analog_feats(cfp, r["anapol"])


def blk_fragx(r, cfp):
    return np.column_stack(_rel(r["frag_ad"]) + _rel(r["frag_mean"]) + [r["frag_pol"]]).astype(np.float32)


def blk_ffx(r, cfp):
    """M1 FragFormer (research/ttt_model_designs.md): mean listwise score over the query's spectra, list-relative."""
    v = r.get("ff")
    if v is None: v = np.zeros(len(r["cand"]), np.float32)
    v = np.asarray(v, np.float32)
    z = (v - v.mean()) / (v.std() + 1e-6) if len(v) else v
    return np.column_stack(_rel(v) + [z]).astype(np.float32)


BLOCKS = {"base": blk_base, "mass": blk_mass, "libx": blk_libx, "anapol": blk_anapol, "fragx": blk_fragx,
          "ffx": blk_ffx}


def features(r, blocks, use_fp):
    rr = r if use_fp else dict(r, zlog=None)
    cfp = pool_fps(r["cand"])
    return np.hstack([BLOCKS[b](rr, cfp) for b in blocks]).astype(np.float32)


# ---------------------------------------------------------------------------------------------
# per-molecule record (compute_channels body, one molecule; E2: sim exclusions + PeakFormer logits)
# ---------------------------------------------------------------------------------------------
def molecule_record(L, I, fpm, mid, raw_specs, precs, adducts, modes, ces, excl_rows=None, excl_p=-1, fams=None):
    """raw_specs: list of (mz, it) (already electron-corrected where needed); modes: +1 / -1 per spectrum."""
    specs = []
    for (a_, b_), p in zip(raw_specs, precs):
        a_ = np.asarray(a_, np.float32); b_ = np.asarray(b_, np.float32)
        k_ = a_ <= float(p) + 2.0
        a_, b_ = a_[k_], b_[k_]
        specs.append((a_, b_ / b_.max() if len(b_) and b_.max() > 0 else b_))
    precs = np.asarray(precs, np.float64); modes = np.asarray(modes, np.float64)
    nms = pv.neutral_mass(precs, np.asarray(adducts, dtype=object))
    nms = nms[np.isfinite(nms)]
    rec = dict(mid=mid, cand=np.zeros(0, np.int64))
    if not len(nms): return rec
    target = float(np.median(nms))
    lib, ana, anapol = molecule_channels(L, I, specs, precs, modes, target, excl_rows, excl_p)
    cand = pool_window(target, CFG.PPM_WIN)
    if len(cand) == 0: cand = pool_window(target, CFG.PPM_FALLBACK)
    zlog = fpm.logits(fpm.items(raw_specs, precs, adducts, modes, ces, fams)) if fpm is not None else None
    u, lmax, lmean, lsh, lcnt = lib
    pos = {int(x): i for i, x in enumerate(u)}
    ci = np.array([pos.get(int(c), -1) for c in cand], np.int64); has = ci >= 0
    rec.update(target=target, cand=cand, zlog=zlog, specs=specs, mode=float(np.mean(modes)), modes=modes,
               adducts=list(adducts), ana=ana, anapol=anapol)
    if FFM is not None:   # FragFormer inputs: first FF_SPEC spectra; electron offset re-added (prep_spectrum removes it)
        fq = []
        for k_, ((a_, b_), p) in enumerate(zip(raw_specs, precs)):
            if len(fq) >= FF_SPEC: break
            tims = fams is not None and fams[k_] == "timsTOF"; pos = modes[k_] > 0
            sh = ELECTRON if (tims and pos) else 0.0
            ce = float(ces[k_]) if ces is not None and np.isfinite(ces[k_]) else float("nan")
            fq.append((np.asarray(a_, np.float64) + sh, np.asarray(b_, np.float64), float(p) + sh,
                       "positive" if pos else "negative", str(adducts[k_]), "timsTOF" if tims else "other", ce, len(a_)))
        rec["ffq"] = fq
    for nm_, arr in (("lib", lmax), ("lib_mean", lmean), ("libsh", lsh), ("lib_cnt", lcnt)):
        v = np.zeros(len(cand), np.float32); v[has] = arr[ci[has]]; rec[nm_] = v
    return rec


def compute_frag(recs, workers):
    from multiprocessing import Pool as MPool
    live = [r for r in recs if len(r["cand"])]
    if not live: return
    uc = np.unique(np.concatenate([r["cand"] for r in live]))
    with MPool(workers) as mp:
        fr = mp.map(pv.frag_masses_safe, list(POOL["smiles"][uc]), chunksize=16)
    fmap = dict(zip(uc.tolist(), fr))
    for r in live:
        peaks = []
        for a_, b_ in r.pop("specs"):
            m2, i2 = pv._clean(a_, b_, CFG.INT_FLOOR, CFG.MAX_PEAKS, 1.0, False)
            peaks.append((np.asarray(m2, float), np.asarray(i2, float)))
        F1 = np.zeros((len(r["cand"]), max(len(peaks), 1)), np.float32); F2 = np.zeros_like(F1); F3 = np.zeros_like(F1)
        for j, c in enumerate(r["cand"]):
            fm = fmap[int(c)]
            for k, (x, y) in enumerate(peaks):
                F1[j, k] = pv.explain_score(fm, x, y, mode=r["mode"], tol=CFG.MZ_TOL)
                F2[j, k] = pv.explain_score_adduct(fm, x, y, r["adducts"][k], tol=CFG.MZ_TOL)
                F3[j, k] = pv.explain_score(fm, x, y, mode=r["modes"][k], tol=CFG.MZ_TOL)
        r["frag"] = F1.max(1); r["frag_ad"] = F2.max(1); r["frag_mean"] = F3.mean(1); r["frag_pol"] = F3.max(1)
    if FFM is not None: compute_ff(recs, workers)
    return len(uc)


# ---------------------------------------------------------------------------------------------
# M1 FragFormer scorer (kaggle_pkg/train_fragformer; enabled by env E2_FF=<fragformer.pt>)
# ---------------------------------------------------------------------------------------------
FFM = None
FF_SPEC = 3          # spectra per query scored
FF_MAXC = 400        # candidates per list scored (rest get the list minimum)


def setup_ff(path):
    global FFM
    import torch
    import torch.nn as nn
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import fragformer_data  # noqa: F401  (frag.py + fragformer_data.py ship next to this file)

    class FragFormer(nn.Module):   # = kaggle_pkg/train_fragformer/train-fragformer.py, dropout 0
        def __init__(s, d, layers, heads, NP4, NM, NC, NS):
            super().__init__()
            s.peak_in = nn.Sequential(nn.Linear(NP4 + NM, d), nn.GELU(), nn.Linear(d, d))
            s.cand_in = nn.Sequential(nn.Linear(NC, d), nn.GELU(), nn.Linear(d, d))
            s.spec_in = nn.Sequential(nn.Linear(NS, d), nn.GELU(), nn.Linear(d, d))
            s.cls = nn.Parameter(torch.zeros(1, 1, d))
            s.enc = nn.TransformerEncoder(nn.TransformerEncoderLayer(d, heads, 4 * d, 0.0, batch_first=True,
                                                                     norm_first=True, activation='gelu'), layers)
            s.head = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d), nn.GELU(), nn.Linear(d, 1))

        def forward(s, m, ct, pk, st, pm, cm):
            G, C, P, _ = m.shape
            x = torch.cat([m, pk[:, None].expand(G, C, P, pk.shape[-1])], -1)
            tok = s.peak_in(x).reshape(G * C, P, -1)
            extra = torch.stack([s.cand_in(ct).reshape(G * C, -1), s.spec_in(st)[:, None].expand(G, C, -1).reshape(G * C, -1)], 1)
            tok = torch.cat([s.cls.expand(G * C, 1, -1), extra, tok], 1)
            pad = torch.cat([torch.zeros(G * C, 3, dtype=torch.bool, device=m.device),
                             ~pm[:, None].expand(G, C, P).reshape(G * C, P)], 1)
            h = s.enc(tok, src_key_padding_mask=pad)[:, 0]
            return s.head(h).reshape(G, C).masked_fill(~cm, -1e4)

    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    ck = torch.load(path, map_location=dev, weights_only=False)
    c = ck['cfg']
    m = FragFormer(c['D_MODEL'], c['LAYERS'], c['HEADS'], c['NP4'], c['NM'], c['NC'], c['NS']).to(dev)
    m.load_state_dict(ck['model']); m.eval()
    if dev == 'cpu': torch.set_num_threads(os.cpu_count() or 4)
    FFM = dict(model=m, cfg=c, dev=dev,
               norm={k: (np.array(v[0], np.float32), np.array(v[1], np.float32)) for k, v in ck['norm'].items()})
    log(f"E2 FragFormer feature on {dev}: {os.path.basename(path)}")


def _ff_work(groups):
    import fragformer_data as FD
    recs, _, _ = FD.work_groups(groups)
    return recs


def compute_ff(recs, workers, pair_batch=256):   # CPU peak ~2.4 MB per pair in a batch
    """r['ff'] = FragFormer score per candidate, mean over the first FF_SPEC spectra (list minimum beyond FF_MAXC)."""
    import torch
    live = [r for r in recs if len(r["cand"]) and r.get("ffq")]
    groups = []
    for ri, r in enumerate(live):
        smis = list(POOL["smiles"][r["cand"][:FF_MAXC]])
        cands = [('', s, 9, 0, i + 1, float('nan'), '') for i, s in enumerate(smis)]
        for si, spec in enumerate(r["ffq"]):
            groups.append(dict(spec=spec, cands=cands, meta=dict(key=f'{ri}|{si}')))
    if not groups: return
    bs = max(1, min(40, len(groups) // max(workers * 4, 1)))
    batches = [groups[i:i + bs] for i in range(0, len(groups), bs)]
    if workers > 1:
        from multiprocessing import get_context
        with get_context('fork' if sys.platform.startswith('linux') else 'spawn').Pool(workers) as mp:
            parts = mp.map(_ff_work, batches)
    else:
        parts = [_ff_work(b) for b in batches]
    done = sorted([g for p in parts for g in p if g is not None], key=lambda g: len(g['cands']))
    M, c, nz = FFM["model"], FFM["cfg"], FFM["norm"]
    cl = lambda a: np.nan_to_num(np.asarray(a, np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    z = lambda a, k: (cl(a) - nz[k][0]) / nz[k][1]
    acc = {}
    P = c['MAXP']
    i = 0
    with torch.no_grad():
        while i < len(done):
            C = len(done[i]['cands']); G = max(1, pair_batch // max(C, 1))
            b = done[i:i + G]; C = max(len(g['cands']) for g in b); G = len(b); i += G
            m = np.zeros((G, C, P, c['NM']), np.float32); ct = np.zeros((G, C, c['NC']), np.float32)
            cm = np.zeros((G, C), bool)
            for j, g in enumerate(b):
                n = len(g['cands']); m[j, :n] = z(g['match'], 'match'); ct[j, :n] = z(g['ctok'], 'cand'); cm[j, :n] = True
            pk = np.stack([z(g['P'], 'peaks') for g in b]); st = np.stack([z(g['stok'], 'spec') for g in b])
            pm = np.arange(P)[None, :] < np.array([g['k'] for g in b])[:, None]
            T = lambda a, dt=torch.float32: torch.from_numpy(np.ascontiguousarray(a)).to(FFM["dev"], dt)
            sc = M(T(m), T(ct), T(pk), T(st), T(pm, torch.bool), T(cm, torch.bool)).float().cpu().numpy()
            for j, g in enumerate(b):
                ri = int(g['meta']['key'].split('|')[0]); n = len(g['cands'])
                a = acc.setdefault(ri, [np.zeros(n), 0]); a[0] += sc[j, :n]; a[1] += 1
    for ri, r in enumerate(live):
        nc = len(r["cand"])
        if ri in acc:
            v = acc[ri][0] / acc[ri][1]
            ff = np.full(nc, v.min(), np.float32); ff[:len(v)] = v
        else:
            ff = np.zeros(nc, np.float32)
        r["ff"] = ff
    for r in recs: r.pop("ffq", None)


# ---------------------------------------------------------------------------------------------
# rankers (verbatim settings; E2: rows from our generator)
# ---------------------------------------------------------------------------------------------
def _hgb(X, Y, W, seed, gbm):
    from sklearn.ensemble import HistGradientBoostingClassifier
    m = HistGradientBoostingClassifier(random_state=seed, **gbm); m.fit(X, Y, sample_weight=W)
    return m


def fit_from_rows(rows_paths, keep_groups=None):
    """-> (pv rankers on X / M, ours rankers on X_ours / S, ours blocks). rows_paths: list of npz shards."""
    zs = [np.load(p, allow_pickle=True) for p in rows_paths]
    def cat(k): return np.concatenate([z[k] for z in zs])
    X, Y, M, Xo, G = cat("X"), cat("Y"), cat("M"), cat("X_ours"), cat("Gk")
    if keep_groups is not None:
        k = np.isin(G, list(keep_groups)); X, Y, M, Xo = X[k], Y[k], M[k], Xo[k]
    blocks = [str(b) for b in zs[0]["blocks"]]
    pv_blocks = [str(b) for b in zs[0]["pv_blocks"]] if "pv_blocks" in zs[0].files else ["base"]
    if ("ffx" in blocks or "ffx" in pv_blocks) and FFM is None:
        raise RuntimeError("rows carry the FragFormer block: set E2_FF=<fragformer.pt>")
    pvr = [_hgb(X, Y, np.where(M == 0, w1, 1.0 - w1), sd, CFG.GBM) for w1 in PV_PRIORS for sd in PV_SEEDS]
    log(f"E2 pv-style ranker: {len(pvr)} GBMs on {X.shape[0]:,} rows x {X.shape[1]} features")
    ours = [_hgb(Xo, Y, np.where(M == 0, wA, 1.0 - wA), sd, RANK.GBM) for wA in RANK.W_A for sd in RANK.SEEDS]
    log(f"E2 no-fp ranker: {len(ours)} GBMs on {Xo.shape[0]:,} rows x {Xo.shape[1]} features")
    return pvr, ours, blocks, pv_blocks


def score_molecules(recs, rankers, blocks, use_fp):
    out = {}
    for r in recs:
        if not len(r["cand"]): continue
        Xm = features(r, blocks, use_fp)
        out[r["mid"]] = np.mean([m.predict_proba(Xm)[:, 1] for m in rankers], axis=0)
    return out


def blend_scores(a, b, wa):
    out = {}
    for mid in a:
        ra = 1.0 - pv._rank_norm(a[mid]); rb = 1.0 - pv._rank_norm(b[mid])
        out[mid] = wa * ra + (1.0 - wa) * rb + 1e-6 * a[mid]
    return out


def top_lists(recs, scores, k=40, pre=80):
    """eng_runner.py output format: {mid: {smiles, keys}} in score order, tautomer-canonical unique keys."""
    res = {}
    for r in recs:
        mid = r["mid"]
        if mid not in scores: continue
        order = np.argsort(-scores[mid], kind="mergesort")[:pre]
        smis, keys, seen = [], [], set()
        for c in r["cand"][order]:
            s = POOL["smiles"][c]; kk = canon_key(s)
            if kk is None or kk in seen: continue
            seen.add(kk); smis.append(s); keys.append(kk)
            if len(smis) >= k: break
        res[str(mid)] = dict(smiles=smis, keys=keys)
    return res


# ---------------------------------------------------------------------------------------------
# inference on a test file (E2 replacement of casmi_engine.main + eng_runner.py)
# ---------------------------------------------------------------------------------------------
def test_queries(te, efix_tims=False):
    """Yield (mid, raw_specs, precs, adducts, modes, ces) per molecule. efix_tims: holdout queries built from
    train rows still carry the enveda electron offset (timsTOF positive) -> subtract it like features.py."""
    for mid, sub in te.groupby("molecule_id", sort=True):
        specs, precs = [], []
        modes = np.where(sub.ionization_mode.astype(str).values == "positive", 1.0, -1.0)
        tims = np.array([isinstance(x, str) and x.lower().replace("-", "").replace(" ", "") == "timstof"
                         for x in sub.instrument_type.astype(str).values])
        for r, md, tm in zip(sub.itertuples(), modes, tims):
            fix = efix_tims and md > 0 and tm
            p = float(r.precursor_mz) - (ELECTRON if fix else 0.0)
            a_ = np.asarray(r.ms2_mzs, np.float64) - (ELECTRON if fix else 0.0)
            specs.append((a_, np.asarray(r.ms2_normalized_intensities, np.float64))); precs.append(p)
        ces = np.array([parse_ce(v) for v in sub.collision_energy_ev.values], np.float32)
        yield mid, specs, np.array(precs), list(sub.adduct.astype(str).values), modes, ces, \
            [family(x) for x in sub.instrument_type.values]


def pc_queries(fpm, te, efix_tims):
    """(mid, target neutral mass, PeakFormer logits) per molecule, the same way molecule_record computes them."""
    out = []
    for mid, raw_specs, precs, adducts, modes, ces, fams in test_queries(te, efix_tims):
        nms = pv.neutral_mass(np.asarray(precs, np.float64), np.asarray(adducts, dtype=object))
        nms = nms[np.isfinite(nms)]
        if not len(nms): continue
        out.append((mid, float(np.median(nms)), fpm.logits(fpm.items(raw_specs, precs, adducts, modes, ces, fams))))
    return out


def setup(train_path, pool_dir, fp_paths, code_dir, exclude_rows=None, te=None, efix_tims=False, workers=4):
    global POOL
    L = load_library(train_path, exclude_rows); log(f"library {len(L['prec']):,} spectra")
    POOL = load_pool(pool_dir, set(k for k in L["ik"] if k is not None))
    fpm = FPModels(fp_paths, code_dir) if fp_paths else None
    if os.environ.get("E2_PC") and te is not None and fpm is not None:   # PC: full-PubChem extension
        try:   # POOL is only replaced at the very end of pc_extend, so a failure leaves the original pool
            pc_extend(os.environ["E2_PC"], pc_queries(fpm, te, efix_tims), int(os.environ.get("E2_PC_K", "50")), workers,
                      os.path.join(pool_dir, "bits.npy"), int(os.environ.get("E2_PC_DUMP", "0")))
        except Exception as e:  # noqa: BLE001
            log(f"PC: extension failed, original pool kept: {type(e).__name__}: {e}")
    L["row_p"] = POOL["k2i"].reindex(L["ik"]).fillna(-1).values.astype(np.int64)
    I = build_index(L)
    if os.environ.get("E2_FF"): setup_ff(os.environ["E2_FF"])
    return L, I, fpm


def run_test(test_path, train_path, pool_dir, rows_paths, fp_paths, code_dir, workers=4, exclude_rows=None,
             efix_tims=False, limit=0, w_pv=0.88, keep_mids=None, keep_groups=None):
    te = pq.read_table(test_path).to_pandas()
    if keep_mids is not None: te = te[te.molecule_id.isin(keep_mids)]
    if limit:
        keep = sorted(te.molecule_id.unique())[:limit]; te = te[te.molecule_id.isin(keep)]
    L, I, fpm = setup(train_path, pool_dir, fp_paths, code_dir, exclude_rows, te=te, efix_tims=efix_tims, workers=workers)
    log(f"test: {len(te):,} spectra / {te.molecule_id.nunique():,} molecules")
    recs = []
    for gi, q in enumerate(test_queries(te, efix_tims)):
        recs.append(molecule_record(L, I, fpm, *q[:6], fams=q[6]))
        if gi % 50 == 0: log(f"  channels {gi}")
    del L, I
    nu = compute_frag(recs, workers); log(f"MetFrag-lite on {nu} candidates")
    pvr, ours, blocks, pv_blocks = fit_from_rows(rows_paths, keep_groups)
    s_ours = score_molecules(recs, ours, blocks, use_fp=False)
    s_pv = score_molecules(recs, pvr, pv_blocks, use_fp=True)
    bl = blend_scores(s_pv, s_ours, w_pv)
    return recs, dict(blend=bl, pv=s_pv, ours=s_ours)
