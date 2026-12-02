# Ablation A: score OUR holdout candidates (top-300 of the first stage) with the public fold-safe FPNet (model k for fold k).
# Leak-free by construction: molecule of identity-fold k is scored by fpnet_fold{k}.pt only (never saw fold k, nor the 250 NP groups).
# Inputs (private datasets): homeshwarrao/casmi26-ablation-a-input (cand_top300.parquet, mol_fold.csv),
#   homeshwarrao/casmi26-holdout (test.parquet, query_map.parquet), dmitriigluzdov/casmi26-fold-safe-fpnet,
#   ahmedberatozer/casmi26-v3-models (casmi code), ahmedberatozer/casmi26-v2-pool (fp recipe check), metric/rdkit-2026-3-3-wheel.
N_MOL = 0            # >0: smoke test on the first N molecules only
CHECK_N = 4000       # pool entries used to verify the fingerprint recipe against pool_fp.npy
import glob, hashlib, json, os, shutil, subprocess, sys, time
T0 = time.time()
def log(m): print(f'[{time.time()-T0:7.0f}s] {m}', flush=True)
def find(p, under=None):
    pat = f'/kaggle/input/**/{under}/{p}' if under else f'/kaggle/input/**/{p}'
    h = sorted(glob.glob(pat, recursive=True), key=len)
    if not h: raise FileNotFoundError(pat)
    return h[0]
try:
    import rdkit  # noqa
except ImportError:
    tag = f'cp{sys.version_info.major}{sys.version_info.minor}'
    subprocess.run([sys.executable, '-m', 'pip', 'install', '--no-deps', '--no-index', find(f'rdkit-2026.3.3-{tag}-*.whl')], check=True)
import numpy as np, pandas as pd, torch
from multiprocessing import Pool
log(f'torch {torch.__version__} cuda {torch.cuda.is_available()}')
OUT = '/kaggle/working'
# ---- code: casmi package from the public v3-models dataset --------------------------------------------------------------
PK = '/tmp/pk/casmi'; os.makedirs(PK, exist_ok=True)
for f in ('fpnet.py', 'chem.py', 'spectra.py'):
    shutil.copy(find(f'code/casmi/{f}', 'casmi26-v3-models'), f'{PK}/{f}')
open(f'{PK}/__init__.py', 'w').close()
sys.path.insert(0, '/tmp/pk')
from casmi import fpnet, chem            # noqa: E402
from casmi.spectra import merge_spectra  # noqa: E402
fold_dir = os.path.dirname(find('fpnet_fold0.pt', 'casmi26-fold-safe-fpnet'))
BITS = np.load(f'{fold_dir}/fp_bits.npy'); NB = len(BITS)
pool_bits_path = find('fp_bits.npy', 'casmi26-v2-pool')
same = bool(np.array_equal(BITS, np.load(pool_bits_path)))
log(f'fp_bits {NB} bits, identical to v2-pool fp_bits: {same}')
assert NB == 10226
CHECK = dict(fp_bits_identical_to_v2pool=same, fpnet_py_sha256=hashlib.sha256(open(f'{PK}/fpnet.py', 'rb').read()).hexdigest())

# ---- fingerprints (recipe: raw_fingerprint(standardize_smiles(smi))[BITS], packed) ---------------------------------------
def fp_worker(args):
    smi, std = args
    s = smi
    if std:
        s2 = chem.standardize_smiles(smi)
        if s2 is not None:
            s = s2
    fp = chem.raw_fingerprint(s)
    if fp is None:
        return None
    return np.packbits(fp[BITS])

def fps(smiles, std=True, workers=None):
    workers = workers or os.cpu_count() or 4
    with Pool(workers) as p:
        res = list(p.imap(fp_worker, ((s, std) for s in smiles), chunksize=256))
    ok = np.array([r is not None for r in res])
    out = np.zeros((len(res), (NB + 7) // 8), np.uint8)
    for i, r in enumerate(res):
        if r is not None: out[i] = r
    return out, ok

# recipe check against the public pool fingerprints
pm = pd.read_parquet(find('pool_meta.parquet', 'casmi26-v2-pool'), columns=['smiles', 'src'])
pfp = np.load(find('pool_fp.npy', 'casmi26-v2-pool'), mmap_mode='r')
rng = np.random.default_rng(0)
ids = np.sort(rng.choice(len(pm), min(CHECK_N, len(pm)), replace=False))
ref = np.asarray(pfp[ids])
for std in (False, True):
    got, ok = fps(pm.smiles.values[ids].tolist(), std)
    eq = (got == ref).all(1)
    CHECK[f'pool_recipe_std{int(std)}'] = dict(n=len(ids), exact_row_match=float(eq.mean()), fp_fail=int((~ok).sum()),
                                               bit_agree=float((np.unpackbits(got, axis=1) == np.unpackbits(ref, axis=1)).mean()),
                                               by_src={int(s): float(eq[(pm.src.values[ids] == s)].mean()) for s in np.unique(pm.src.values[ids])})
    log(f'pool recipe std={std}: {CHECK[f"pool_recipe_std{int(std)}"]}')
STD = CHECK['pool_recipe_std1']['exact_row_match'] >= CHECK['pool_recipe_std0']['exact_row_match']
CHECK['std_used'] = bool(STD)
json.dump(CHECK, open(f'{OUT}/recipe_check.json', 'w'), indent=1)

# ---- candidates ---------------------------------------------------------------------------------------------------------
ai = os.path.dirname(find('cand_top300.parquet', 'casmi26-ablation-a-input'))
C = pd.read_parquet(f'{ai}/cand_top300.parquet'); MF = pd.read_csv(f'{ai}/mol_fold.csv')
if N_MOL:
    keep = MF.molecule_id.values[:N_MOL]; MF = MF[MF.molecule_id.isin(keep)]; C = C[C.molecule_id.isin(keep)]
# guard: SMILES must correspond to the candidate's ik14 (a stale cand_id->smiles map once broke this for all db-tier rows)
from rdkit import Chem as _Chem
_smp = C.sample(min(3000, len(C)), random_state=0)
CHECK['smiles_ik14_match_sample'] = float(np.mean([(_Chem.MolToInchiKey(_Chem.MolFromSmiles(s))[:14] == k) if _Chem.MolFromSmiles(s) is not None else False
                                                  for s, k in zip(_smp.smiles, _smp.ik14)]))
_tr = C[C.is_truth]
CHECK['smiles_ik14_match_truth'] = float(np.mean([(_Chem.MolToInchiKey(_Chem.MolFromSmiles(s))[:14] == k) if _Chem.MolFromSmiles(s) is not None else False
                                                  for s, k in zip(_tr.smiles, _tr.ik14)]))
log(f"smiles<->ik14 consistency: sample {CHECK['smiles_ik14_match_sample']:.4f} truth {CHECK['smiles_ik14_match_truth']:.4f}")
json.dump(CHECK, open(f'{OUT}/recipe_check.json', 'w'), indent=1)
usmi = pd.unique(C.smiles.values); sidx = {s: i for i, s in enumerate(usmi)}
log(f'{len(C)} candidate rows, {len(usmi)} unique smiles; fingerprinting')
UFP, UOK = fps(usmi.tolist(), STD)
log(f'fingerprints done; failed {int((~UOK).sum())}')
C['u'] = C.smiles.map(sidx).astype(np.int64)
C['fp_ok'] = UOK[C.u.values]

# ---- queries -> model inputs --------------------------------------------------------------------------------------------
ho = os.path.dirname(find('test.parquet', 'casmi26-holdout'))
Q = pd.read_parquet(f'{ho}/test.parquet'); QM = pd.read_parquet(f'{ho}/query_map.parquet')
Q = Q.merge(QM[['spectrum_id', 'row']], on='spectrum_id').sort_values(['molecule_id', 'row']).reset_index(drop=True)
Q = Q[Q.molecule_id.isin(set(MF.molecule_id))].reset_index(drop=True)
ELECTRON = 0.000548580

def clean(mz, it, prec, floor=1e-3, topk=512):          # = casmi.spectra.clean_peaks (spec-cache build)
    mz = np.asarray(mz, np.float64); it = np.asarray(it, np.float64)
    k = (mz <= prec + 2.0) & (mz > 0); mz, it = mz[k], it[k]
    if len(mz) == 0 or it.max() <= 0: return np.zeros(0), np.zeros(0)
    it = it / it.max(); k = it >= floor; mz, it = mz[k], it[k]
    if len(mz) > topk:
        s = np.argsort(it)[len(mz) - topk:]; mz, it = mz[s], it[s]
    o = np.argsort(mz); return mz[o], it[o]

def spec_rows(fix):
    rows = []
    for r in Q.itertuples(index=False):
        prec = float(r.precursor_mz); mz = np.asarray(r.ms2_mzs, np.float64)
        if fix and r.ionization_mode == 'positive' and r.instrument_type == 'timsTOF':   # scripts/baseline/common.needs_electron_fix
            prec -= ELECTRON; mz = mz - ELECTRON
        ce = r.collision_energy_ev
        ce = np.asarray(ce, float) if ce is not None and len(ce) else np.zeros(0)
        cm, ci = clean(mz, r.ms2_normalized_intensities, prec)
        rows.append(dict(mol=r.molecule_id, mode=1 if r.ionization_mode == 'positive' else -1, adduct=r.adduct, prec=prec,
                         mz=cm, it=ci, ce=float(ce.mean()) if len(ce) else np.nan, ce_n=len(ce)))
    return rows

def make_item(grp):
    i = grp[0]
    if len(grp) == 1:
        mz, it, ce, nm = i['mz'], i['it'], i['ce'], max(1, i['ce_n'])
    else:
        mz, it = merge_spectra([(g['mz'], g['it']) for g in grp])
        ces = np.array([g['ce'] for g in grp]); ces = ces[~np.isnan(ces)]
        ce = float(ces.mean()) if len(ces) else np.nan; nm = int(sum(max(1, g['ce_n']) for g in grp))
    pm, pi = fpnet.prep_peaks(mz, it, i['prec'])
    return dict(mz=pm, it=pi, prec=float(i['prec']), adduct_ix=int(chem.adduct_index(i['adduct'])), ce=0.0 if np.isnan(ce) else float(ce),
                ce_known=0.0 if np.isnan(ce) else 1.0, n_merged=min(nm, 8), mode=float(i['mode']))

def groups(rows, kind):
    d = {}
    for r in rows:
        key = (r['mol'], r['mode']) if kind == 'mode' else (r['mol'], r['mode'], r['adduct']) if kind == 'madd' else (r['mol'], id(r))
        d.setdefault(key, []).append(r)
    return [(k[0], g[:8] if kind != 'single' else g) for k, g in d.items()]

VARIANTS = {'mode_fix': (True, 'mode'), 'single_fix': (True, 'single'), 'madd_fix': (True, 'madd'), 'mode_asis': (False, 'mode')}
RW = {True: spec_rows(True), False: spec_rows(False)}
log(f'{len(Q)} spectra of {Q.molecule_id.nunique()} molecules')

# ---- models: z per (variant, model k, molecule) --------------------------------------------------------------------------
dev = 'cuda' if torch.cuda.is_available() else 'cpu'
dtype = fpnet.autocast_dtype(dev)
mols = MF.molecule_id.values; mpos = {m: i for i, m in enumerate(mols)}
Z = {v: np.zeros((5, len(mols), NB), np.float32) for v in VARIANTS}
NGRP = {}
@torch.no_grad()
def run_model(model, items, bs=64):
    out = []
    for s in range(0, len(items), bs):
        a = fpnet.collate(items[s:s + bs], dev)
        with torch.autocast('cuda', dtype=dtype, enabled=dev == 'cuda'):
            out.append(model(*a)[0].float().cpu().numpy())
    return np.concatenate(out)
for k in range(5):
    model = fpnet.load_model(f'{fold_dir}/fpnet_fold{k}.pt', dev)
    assert model.nbits == NB
    for v, (fix, kind) in VARIANTS.items():
        G = groups(RW[fix], kind)
        z = run_model(model, [make_item(g) for _, g in G])
        gm = np.array([mpos[m] for m, _ in G])
        s = np.zeros((len(mols), NB), np.float32); n = np.zeros(len(mols))
        np.add.at(s, gm, z); np.add.at(n, gm, 1)
        Z[v][k] = s / np.maximum(n, 1)[:, None]; NGRP[v] = float(n.mean())
    log(f'model {k} done'); del model
fold = MF.fold_identity.values.astype(int)
Zp = Z['mode_fix'][fold, np.arange(len(mols))]             # fold-safe z, primary protocol
np.save(f'{OUT}/z_primary_f16.npy', Zp.astype(np.float16)); MF.to_csv(f'{OUT}/mol_fold_used.csv', index=False)

# ---- candidate scores ---------------------------------------------------------------------------------------------------
cols = {}
def zsel(v): return Z[v][fold, np.arange(len(mols))]                 # (mol, NB) with the left-out model
ZS = {v: torch.as_tensor(zsel(v), device=dev) for v in VARIANTS}
ZENS = {v: torch.as_tensor(Z[v].mean(0), device=dev) for v in ('mode_fix',)}   # 5-model mean (leaky except NP-excluded molecules)
for k in range(5): ZENS[f'm{k}'] = torch.as_tensor(Z['mode_fix'][k], device=dev)  # each single model, for cross-checks
P = {v: torch.sigmoid(ZS[v]) for v in ('mode_fix',)}
SPN = {v: torch.nn.functional.softplus(ZS[v]).sum(1) for v in ZS}
names = [f'dot_{v}' for v in ZS] + [f'dot_ens5'] + [f'dot_m{k}' for k in range(5)] + ['ll_mode_fix', 'cosp_mode_fix', 'tanp_mode_fix']
res = np.zeros((len(C), len(names)), np.float32)
order = np.argsort(C.molecule_id.map(mpos).values, kind='stable')
C = C.iloc[order].reset_index(drop=True); res = res[order]
mi = C.molecule_id.map(mpos).values; starts = np.r_[0, np.flatnonzero(np.diff(mi)) + 1, len(C)]
UF = torch.as_tensor(UFP)
shifts = torch.arange(7, -1, -1, dtype=torch.uint8)
for a, b in zip(starts[:-1], starts[1:]):
    m = int(mi[a]); u = C.u.values[a:b]
    bits = ((UF[u].unsqueeze(-1) >> shifts) & 1).reshape(len(u), -1)[:, :NB].float().to(dev)
    cols_m = [bits @ ZS[v][m] for v in ZS] + [bits @ ZENS['mode_fix'][m]] + [bits @ ZENS[f'm{k}'][m] for k in range(5)]
    dot = bits @ ZS['mode_fix'][m]
    cols_m.append(dot - SPN['mode_fix'][m])                              # sigmoid log-likelihood (== dot up to a per-molecule constant)
    p = P['mode_fix'][m]; fp_p = bits @ p
    cols_m.append(fp_p / (bits.norm(dim=1) * p.norm()).clamp(min=1e-9))  # cosine(bits, probs)
    cols_m.append(fp_p / (bits.sum(1) + p.sum() - fp_p).clamp(min=1e-9)) # soft Tanimoto
    res[a:b] = torch.stack(cols_m, 1).cpu().numpy()
out = C[['molecule_id', 'ik14', 'orig_rank', 'is_truth', 'fp_ok', 'fp_ll', 'fp_cos', 'model_score']].copy()
for j, n in enumerate(names): out[n] = res[:, j]
out.to_parquet(f'{OUT}/ablation_a_scores.parquet', index=False)
json.dump(dict(n_mol=len(mols), n_rows=len(out), groups_per_mol=NGRP, fp_failed_rows=int((~C.fp_ok).sum()), seconds=time.time() - T0,
               device=dev, names=names), open(f'{OUT}/run_info.json', 'w'), indent=1)
log('DONE')
