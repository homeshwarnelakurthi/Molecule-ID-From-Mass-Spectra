# Ablation C: LEAK-FREE retrain of the Apache-2.0 spectrum-structure scorer kit (sanpier/casmi-spectrum-model-v1, Saner Turhaner)
# on train.parquet minus our validation-holdout identities, then scoring of our holdout top-300 candidate lists.
# Kit code is copied unmodified from the private input dataset (sha256-checked); the only kit delta is the v80 wrapper's
# prepare.py alias fix ('normalized_smiles'). Holdout identities are removed (a) by train row index, (b) by the stored
# inchikey14 and (c) by the kit's OWN identity key (stereo-stripped tautomer-canonical InChIKey14) via a structure() wrapper,
# so neither the kit's training split nor its early-stopping validation split nor its full refit can contain them.
# Variants: strict = every holdout identity + class-3 neighbours removed (primary, the leak rule);
#           real   = only train_exclude_rows + class-2/3 identities (class-1 structures keep their non-query spectra, like the
#                    real test where class-1 structures are in train; same exclusion our own PeakFormer was trained with).
# ---- switches (the k16 / k80 kernels differ only here) --------------------------------------------------------------------
TAG = 'kit16'
EPOCHS = 16
HOLDOUT_HOURS = 1.0       # kit time budget for the validation-selected run (never expected to bind)
REFIT_HOURS = 1.0         # kit time budget for the full refit (train + kit-validation identities, holdout still excluded)
VARIANTS = ['strict', 'real']
SMOKE = 0                 # >0: smoke test (first SMOKE parquet batches, 2 epochs x 50 steps, 40 molecules)
# ---------------------------------------------------------------------------------------------------------------------------
import collections, glob, hashlib, json, os, shutil, subprocess, sys, time, threading
T0 = time.time()
def log(*a): print(f'[{time.time()-T0:7.0f}s]', *a, flush=True)
def heartbeat():
    while True:
        time.sleep(600); log('HEARTBEAT')
threading.Thread(target=heartbeat, daemon=True).start()
def find(p, must=None):
    h = sorted(glob.glob(f'/kaggle/input/**/{p}', recursive=True), key=len)
    if must: h = [x for x in h if must in x]
    if not h: raise FileNotFoundError(f'{p} {must}')
    return h[0]
try:
    import rdkit  # noqa
except ImportError:
    tag = f'cp{sys.version_info.major}{sys.version_info.minor}'
    subprocess.run([sys.executable, '-m', 'pip', 'install', '--no-deps', '--no-index', find(f'rdkit-2026.3.3-{tag}-*.whl')], check=True)
from rdkit import rdBase, RDLogger
RDLogger.DisableLog('rdApp.*')
import numpy as np, pandas as pd, pyarrow.parquet as pq
from multiprocessing import Pool
log('rdkit', rdBase.rdkitVersion, 'numpy', np.__version__, 'pandas', pd.__version__)
OUT = '/kaggle/working'
CHECK = dict(tag=TAG, epochs=EPOCHS, variants=VARIANTS, smoke=SMOKE, rdkit=rdBase.rdkitVersion)
def save_check(): json.dump(CHECK, open(f'{OUT}/checks_{TAG}.json', 'w'), indent=1, default=str)

# ---- 1. kit code (sha256 = the kit's own sha256.json) ----------------------------------------------------------------------
IN = os.path.dirname(find('cand_top300.parquet', 'ablation-c-input'))
KIT_SHA = {'features.py': 'a97ad9b3ab3711517864d56e497e1672cb29bb05683c72b52db9f9b0a17b1455',
           'inference.py': 'c43086b2150ab912f812ec152676422d592fae2b2b835458aabcfe32591fa04a',
           'model.py': '2547418857386d1c2513fd1ab6c70961e6a96e73d9d495bbfe3052197e69dc39',
           'prepare.py': '3cd819e73715e657e9b1d280ffc1a8de3210b106431f52d1756ce813b86d223b',
           'train.py': '6204c62462be4f686fa2e1d46d7d42b994c0087ee8e51fc84208e299d72081d2',
           'config.json': '563fb2a2a81ca48ea094f9ab78c157a48a6e9a5503e85e6ce8f0fb3615c1cc03'}
STAGE = '/tmp/kit'; os.makedirs(STAGE, exist_ok=True)
for f, h in KIT_SHA.items():
    assert hashlib.sha256(open(f'{IN}/{f}', 'rb').read()).hexdigest() == h, f'kit file changed: {f}'
    shutil.copy(f'{IN}/{f}', f'{STAGE}/{f}')
src = open(f'{STAGE}/prepare.py').read()
OLD, NEW = "'smiles':['smiles','canonical_smiles']", "'smiles':['smiles','canonical_smiles','normalized_smiles']"
assert OLD in src; open(f'{STAGE}/prepare.py', 'w').write(src.replace(OLD, NEW))
sys.path.insert(0, STAGE)
import features, prepare, train as kittrain        # noqa: E402
CFG0 = json.load(open(f'{STAGE}/config.json'))
assert CFG0['external_paths'] == [], CFG0['external_paths']
CHECK['kit_sha256_verified'] = True; CHECK['kit_config'] = CFG0

# ---- 2. holdout identities -------------------------------------------------------------------------------------------------
HO = os.path.dirname(find('solution_meta.csv', 'casmi26-holdout'))
SM = pd.read_csv(f'{HO}/solution_meta.csv'); HS = pd.read_csv(f'{HO}/holdout_structures.csv')
EXR = np.load(f'{HO}/train_exclude_rows.npy'); QM = pd.read_parquet(f'{HO}/query_map.parquet')
EXIK = set(open(f'{HO}/exclude_ik14_full.txt').read().split())
assert len(SM) == 1750 and SM.ik14.nunique() == 1750
assert set(QM.row.astype(np.int64)) <= set(EXR.astype(np.int64)), 'a holdout query row is not in train_exclude_rows'
TRP = next(p for p in sorted(glob.glob('/kaggle/input/**/train.parquet', recursive=True), key=len) if 'mass-spectra' in p.lower())
TR = pq.read_table(TRP, columns=['normalized_smiles', 'inchikey14']).to_pandas()
NTR = len(TR); log('train rows', NTR)
CHECK['train_exclude_rows'] = int(len(EXR)); CHECK['exclude_ik14_full'] = len(EXIK)

# ---- 3. kit structure() for every SMILES we will ever need (train, holdout truths, candidates), in parallel -----------------
C = pd.read_parquet(f'{IN}/cand_top300.parquet', columns=['molecule_id', 'ik14', 'smiles', 'is_truth', 'orig_rank', 'model_score'])
MF = pd.read_csv(f'{IN}/mol_fold.csv')
if SMOKE:
    keep = MF.molecule_id.values[:40]; MF = MF[MF.molecule_id.isin(keep)]; C = C[C.molecule_id.isin(keep)]
    TR = TR.iloc[:SMOKE * 8192]
def st_worker(s):
    try:
        return s, features.structure(s, 2048)
    except Exception:
        return s, None
need = pd.unique(pd.concat([TR.normalized_smiles.astype(str), HS.smiles.astype(str), C.smiles.astype(str)], ignore_index=True))
log('unique SMILES to featurise', len(need))
CACHE = {}
with Pool(os.cpu_count() or 4) as pool:
    for i, (s, r) in enumerate(pool.imap_unordered(st_worker, need, chunksize=128)):
        CACHE[s] = r
        if i % 100000 == 0: log(f'  structure {i}/{len(need)}')
log('structures done; failed', sum(v is None for v in CACHE.values()))
HS['kit_key'] = [CACHE[str(s)][0] if CACHE[str(s)] is not None else None for s in HS.smiles]
CHECK['holdout_kitkey_equals_ik14'] = float((HS.kit_key == HS.ik14).mean())
CHECK['holdout_kitkey_failed'] = int(HS.kit_key.isna().sum())
cls = SM.set_index('ik14').sim_class
HS['sim_class'] = HS.ik14.map(cls)
C1 = set(SM.ik14[SM.sim_class == 1]); C23 = set(SM.ik14[SM.sim_class != 1])
K1 = set(HS.kit_key[HS.sim_class == 1].dropna()); K23 = set(HS.kit_key[HS.sim_class != 1].dropna())
CHECK['class1_ik14_in_exclude_ik14_full'] = len(C1 & EXIK)
BLOCK = {'strict': set(SM.ik14) | K1 | K23 | EXIK, 'real': C23 | K23 | (EXIK - C1 - K1)}
TARGET = {'strict': set(SM.ik14) | K1 | K23, 'real': C23 | K23}      # identities that must have 0 training/validation overlap
log('holdout kit-key==ik14', CHECK['holdout_kitkey_equals_ik14'], 'block sizes', {k: len(v) for k, v in BLOCK.items()})
save_check()

# ---- 4. train each variant ------------------------------------------------------------------------------------------------
MISSING = object()
def make_struct(block, counter):
    def structure(smiles, nbits=2048):
        r = CACHE.get(smiles, MISSING)
        if r is MISSING:
            r = features.structure(smiles, nbits)
        if r is None:
            raise ValueError('Invalid structure')
        if r[0] in block:
            counter['blocked_smiles'] += 1
            raise ValueError('holdout identity blocked')
        return r
    return structure
def make_batches(drop):
    def batches(path):
        off = 0
        for i, b in enumerate(pq.ParquetFile(path).iter_batches(batch_size=8192)):
            f = b.to_pandas(); n = len(f)
            yield f[~drop[off:off + n]]
            off += n
            if SMOKE and i + 1 >= SMOKE: break
    return batches
MODELS = {}
ik_col = TR.inchikey14.astype(str).values
SESSION_H = 11.0          # Kaggle hard limit 12 h; outputs are lost if killed, so later variants are skipped if they may not fit
for v in VARIANTS:
    t = time.time()
    need_h = 0.7 + HOLDOUT_HOURS + REFIT_HOURS + 0.5
    if v != VARIANTS[0] and (t - T0) / 3600 + need_h > SESSION_H:
        log(f'SKIP variant {v}: elapsed {(t - T0) / 3600:.2f} h + worst case {need_h:.1f} h > {SESSION_H} h'); CHECK[f'variant_{v}'] = 'skipped (time)'; continue
    drop = np.zeros(NTR if not SMOKE else len(TR), bool)
    exr = EXR[EXR < len(drop)]; drop[exr] = True
    drop |= np.isin(ik_col[:len(drop)], list(BLOCK[v]))
    cnt = collections.Counter()
    prepare.structure = make_struct(BLOCK[v], cnt); prepare.batches = make_batches(drop)
    cfg = dict(CFG0)
    cfg.update(train_path=TRP, work=f'/tmp/cache_{v}', output=f'{OUT}/{TAG}_{v}', epochs=2 if SMOKE else EPOCHS,
               holdout_hours=HOLDOUT_HOURS, refit_hours=REFIT_HOURS, external_paths=[])
    if SMOKE: cfg.update(steps_per_epoch=50, max_validation_molecules=200)
    assert cfg['external_paths'] == []
    log(f'== {v}: dropping {int(drop.sum())} train rows by row index / stored ik14 before prepare')
    audit = prepare.prepare(cfg)
    mol = pd.read_parquet(f"{cfg['work']}/molecules.parquet", columns=['key', 'split'])
    ck = dict(rows_dropped_pre=int(drop.sum()), smiles_blocked_by_kit_key=int(cnt['blocked_smiles']), prepared_spectra=audit['spectra'],
              prepared_identities=audit['molecules'], kit_validation_identities=audit['validation_identities'], rejected=audit['rejected'],
              external_paths=cfg['external_paths'])
    keys = set(mol.key); keys_tr = set(mol.key[mol.split == 'train']); keys_va = set(mol.key[mol.split == 'validation'])
    for nm, S in (('holdout_ik14_all', set(SM.ik14)), ('holdout_ik14_class23', C23), ('holdout_ik14_class1', C1),
                  ('holdout_kitkey_class23', K23), ('holdout_kitkey_class1', K1), ('exclude_ik14_full', EXIK)):
        ck[f'overlap_train_{nm}'] = len(keys_tr & S); ck[f'overlap_kitval_{nm}'] = len(keys_va & S)
    bad = keys & TARGET[v]
    ck['overlap_target_total'] = len(bad)
    assert not bad, f'LEAK {v}: {sorted(bad)[:10]}'
    if v == 'strict': assert not (keys & EXIK)
    CHECK[f'variant_{v}'] = ck; save_check(); log(v, json.dumps(ck))
    res = kittrain.run(cfg)
    o = cfg['output']
    json.dump(cfg, open(f'{o}/config.json', 'w'), indent=1)
    json.dump(res, open(f'{o}/training_result.json', 'w'), indent=1)
    shutil.copy(f"{cfg['work']}/data_audit.json", f'{o}/data_audit.json')
    shutil.rmtree(cfg['work'], ignore_errors=True)
    CHECK[f'variant_{v}']['train_result'] = res; CHECK[f'variant_{v}']['seconds'] = time.time() - t; save_check()
    log(v, 'TRAINED', json.dumps(res))
    MODELS[f'{TAG}_{v}_final'] = (o, 'final_model.pt'); MODELS[f'{TAG}_{v}_best'] = (o, 'best_validation_model.pt')

# ---- 5. score holdout candidates ------------------------------------------------------------------------------------------
import torch                                           # noqa: E402
from model import SpectrumCandidateModel              # noqa: E402
from inference import Scorer                           # noqa: E402
dev = 'cuda' if torch.cuda.is_available() else 'cpu'
Q = pd.read_parquet(f'{HO}/test.parquet')
Q = Q[Q.molecule_id.isin(set(MF.molecule_id))].reset_index(drop=True)
mols = MF.molecule_id.values; mpos = {m: i for i, m in enumerate(mols)}
REC = []; RECM = []; SPECS = collections.defaultdict(list); nskip = 0
for r in Q.itertuples(index=False):
    try:
        p, n = features.peaks(r.ms2_mzs, r.ms2_normalized_intensities, r.precursor_mz, CFG0['max_peaks'])
        m, a = features.metadata(r.precursor_mz, r.adduct, r.ionization_mode, r.collision_energy_ev)
    except (ValueError, TypeError):
        nskip += 1; continue
    REC.append((p, n, m, a)); RECM.append(mpos[r.molecule_id])
    SPECS[r.molecule_id].append(dict(mzs=r.ms2_mzs, intensities=r.ms2_normalized_intensities, precursor_mz=r.precursor_mz, adduct=r.adduct,
                                     ionization_mode=r.ionization_mode, collision_energy=r.collision_energy_ev))
RECM = np.array(RECM); CHECK['spectra_scored'] = len(REC); CHECK['spectra_skipped'] = nskip
log('spectra', len(REC), 'skipped', nskip)
X = [torch.as_tensor(np.array([q[j] for q in REC])) for j in range(4)]
usmi = pd.unique(C.smiles.astype(str)); uidx = {s: i for i, s in enumerate(usmi)}
UOK = np.array([CACHE.get(s) is not None for s in usmi])
UFP = np.zeros((len(usmi), 2048), np.uint8)
for i, s in enumerate(usmi):
    if UOK[i]: UFP[i] = CACHE[s][-1]
ukey = np.array([CACHE[s][0] if UOK[i] else '' for i, s in enumerate(usmi)])
C['u'] = C.smiles.astype(str).map(uidx).values
CHECK['cand_fp_failed_rows'] = int((~UOK[C.u.values]).sum())
CHECK['cand_kitkey_equals_ik14'] = float((ukey[C.u.values] == C.ik14.values).mean())
C = C.sort_values(['molecule_id', 'orig_rank']).reset_index(drop=True)
mi = C.molecule_id.map(mpos).values; order = np.argsort(mi, kind='stable'); C = C.iloc[order].reset_index(drop=True); mi = mi[order]
starts = np.r_[0, np.flatnonzero(np.diff(mi)) + 1, len(C)]
out = C[['molecule_id', 'ik14', 'orig_rank', 'is_truth', 'model_score']].copy()
@torch.inference_mode()
def score_model(path):
    model = SpectrumCandidateModel(CFG0).to(dev)
    model.load_state_dict(torch.load(path, map_location=dev, weights_only=True)['state_dict']); model.eval()
    Z = []; P = []
    for s in range(0, len(REC), 256):
        z, p = model.encode_spectra(X[0][s:s + 256].float().to(dev), X[1][s:s + 256].long().to(dev), X[2][s:s + 256].float().to(dev), X[3][s:s + 256].long().to(dev))
        Z.append(z.float().cpu()); P.append(p.float().cpu())
    Z = torch.cat(Z).numpy(); P = torch.cat(P).numpy()
    zm = np.zeros((len(mols), Z.shape[1]), np.float32); pm = np.zeros((len(mols), P.shape[1]), np.float32); nm = np.zeros(len(mols))
    np.add.at(zm, RECM, Z); np.add.at(pm, RECM, P); np.add.at(nm, RECM, 1)
    zm /= np.maximum(nm, 1)[:, None]; pm /= np.maximum(nm, 1)[:, None]
    E = []
    for s in range(0, len(usmi), 8192):
        E.append(model.encode_molecules(torch.as_tensor(UFP[s:s + 8192], device=dev).float()).cpu())
    E = torch.cat(E).numpy()
    res = np.full(len(C), np.nan, np.float32)
    for a, b in zip(starts[:-1], starts[1:]):
        m = int(mi[a]); u = C.u.values[a:b]
        if nm[m] == 0: continue
        sc = E[u] @ zm[m] / CFG0['temperature'] + CFG0['fp_score_weight'] * (UFP[u].astype(np.float32) @ pm[m]) / CFG0['fp_bits']
        sc[~UOK[u]] = np.nan
        res[a:b] = sc
    return res, nm
for name, (o, ck) in MODELS.items():
    res, nm = score_model(f'{o}/{ck}')
    out[name] = res
    # parity with the kit's own inference API on 3 molecules
    sc = Scorer(o, checkpoint=ck, device=dev); par = []
    for m in [x for x in mols if x in SPECS][:3]:
        if len(SPECS[m]) != int(nm[mpos[m]]): continue
        rows = (C.molecule_id == m).to_numpy()
        ref = sc.score_candidates(SPECS[m], C.smiles.astype(str).values[rows].tolist())
        ok = np.isfinite(ref)
        par.append(float(np.max(np.abs(ref[ok] - res[rows][ok]))) if ok.any() else 0.0)
    CHECK[f'parity_maxabs_{name}'] = par; assert max(par) < 1e-2, par
    log(name, 'scored; parity max abs diff', par)
out.to_parquet(f'{OUT}/scores_{TAG}.parquet', index=False)

# ---- 6. quick look (full evaluation in the eval kernel) -------------------------------------------------------------------
W = {1: .28, 2: .20, 3: .52}
cls_m = MF.set_index('molecule_id').sim_class
def wmrr(col):
    S = out[['molecule_id', col, 'is_truth']].copy(); S[col] = S[col].fillna(-1e9)
    t = S[S.is_truth].set_index('molecule_id')[col]
    better = (S[col].values > t.reindex(S.molecule_id).values).astype(int)
    r = pd.Series(better).groupby(S.molecule_id.values).sum().reindex(t.index) + 1
    rr = pd.Series(np.where(r <= 25, 1 / r, 0), index=t.index).reindex(cls_m.index).fillna(0)
    return sum(W[c] * rr[cls_m == c].mean() for c in W)
QUICK = {c: wmrr(c) for c in ['model_score'] + list(MODELS)}
CHECK['quick_wmrr_top300'] = QUICK; log('quick wMRR', json.dumps(QUICK))
CHECK['seconds'] = time.time() - T0; save_check()
for o in {o for o, _ in MODELS.values()}:
    p = f'{o}/last_validation_model.pt'
    if os.path.exists(p): os.remove(p)
log('DONE')
