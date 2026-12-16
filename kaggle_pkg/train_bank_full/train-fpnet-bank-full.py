# Train the engine's spectrum->fingerprint model (FPNet, engine fingerprint space) on ALL training rows.
# Output fpnet_bank_full.pt is a drop-in for the exp356 engine FP bank (fpnet.ModelBank / fpnet.load_model format).
# Model class, batching and candidate-window sampling come from the engine package already used at inference
# (attached models dataset, casmi/fpnet.py + casmi/traindata.py); the training loop and objective are written here.
# ---- switches --------------------------------------------------------------------------------------------------------
DRY_RUN = False          # True: ~300 steps, print speed and the projected step count, write nothing
RESUME = True            # continue from ckpt_train.pt inside an attached 'fpnet-bank-full' kernel output, if present
TRAIN_HOURS = 7.4        # training budget (capped by what is left of the session)
SESSION_HOURS = 8.6      # Kaggle GPU session limit is 9 h; keep margin for output upload
D_MODEL, LAYERS, HEADS = 512, 8, 8      # FPNet defaults
BS, K_NEG = 192, 63      # spectra per step, hard negatives per spectrum (pool entries within +-10 ppm)
LR, WD, WARMUP = 3e-4, 0.01, 2000
MERGE_P, AUG = 0.3, True # same-structure spectrum merging and peak/intensity/ppm augmentation (traindata.Data.item)
W_BCE, W_EL = 0.5, 0.1   # loss = window softmax CE on f.z + W_BCE * per-bit BCE + W_EL * element-count MSE
N_VAL_STRUCT = 1500      # structures held out only to monitor training (window MRR@25)
SEED = 0
CKPT_MINUTES = 20
# ----------------------------------------------------------------------------------------------------------------------
import glob, os, shutil, subprocess, sys, time, math, threading, queue
T0 = time.time()
def log(m): print(f'[{time.time()-T0:7.0f}s] {m}', flush=True)
LOCAL = os.environ.get('BANK_LOCAL_TEST')   # local CPU smoke test: path to a dir with casmi/ and work/
# overrides for runs outside Kaggle (e.g. a Colab GPU with the same /kaggle/input layout)
TRAIN_HOURS = float(os.environ.get('BANK_TRAIN_HOURS', TRAIN_HOURS))
SESSION_HOURS = float(os.environ.get('BANK_SESSION_HOURS', SESSION_HOURS))
BS = int(os.environ.get('BANK_BS', BS))
CKPT_MINUTES = float(os.environ.get('BANK_CKPT_MINUTES', CKPT_MINUTES))


def find(p):
    h = sorted(glob.glob(f'/kaggle/input/**/{p}', recursive=True), key=len)
    if not h: raise FileNotFoundError(p)
    return h[0]


if LOCAL:
    V4CODE, WORK, OUT = LOCAL, os.path.join(LOCAL, 'work'), os.path.join(LOCAL, 'out')
    TRAIN_HOURS, SESSION_HOURS, DRY_RUN, RESUME = float(os.environ.get('BANK_HOURS', '0.01')), 1.0, False, False
    D_MODEL, LAYERS, HEADS, BS, K_NEG, N_VAL_STRUCT, WARMUP = 32, 2, 4, 16, 7, 5, 5
    os.makedirs(OUT, exist_ok=True); os.chdir(LOCAL)
else:
    try:
        import rdkit  # noqa
    except ImportError:
        tag = f'cp{sys.version_info.major}{sys.version_info.minor}'
        subprocess.run([sys.executable, '-m', 'pip', 'install', '--no-deps', '--no-index',
                        find(f'rdkit-2026.3.3-{tag}-*.whl')], check=True)
    subprocess.run(['nvidia-smi'], check=False)
    V4CODE = os.path.dirname(os.path.dirname(find('casmi26-v4b-models/**/casmi/engine.py')))
    POOL_DIR = os.path.dirname(find('pool_meta.parquet'))
    COMP = os.path.dirname(next(p for p in sorted(glob.glob('/kaggle/input/**/train.parquet', recursive=True), key=len)
                                if 'mass-spectra' in p.lower()))
    WD_ = '/kaggle/temp/bank' if os.path.isdir('/kaggle/temp') else '/tmp/bank'
    os.makedirs(f'{WD_}/work', exist_ok=True); os.chdir(WD_)
    WORK, OUT = f'{WD_}/work', '/kaggle/working'
    for f in ['pool_meta.parquet', 'pool_fp.npy', 'fp_bits.npy', 'train_structs.parquet', 'split.parquet']:
        if os.path.exists(os.path.join(POOL_DIR, f)) and not os.path.exists(f'work/{f}'):
            os.symlink(os.path.join(POOL_DIR, f), f'work/{f}')
sys.path.insert(0, V4CODE)

import numpy as np, pandas as pd, torch, torch.nn.functional as F
from casmi import fpnet
from casmi.traindata import Data

if not LOCAL:
    from casmi.build import build_spec_cache
    build_spec_cache(os.path.join(COMP, 'train.parquet'), 'work')
    log('spectrum cache built')
if not os.path.exists('work/split.parquet'):     # every structure is training data (no holdout folds)
    pd.DataFrame({'sid': np.zeros(0, np.int64), 'fold': np.zeros(0, object)}).to_parquet('work/split.parquet')

dev = 'cuda' if torch.cuda.is_available() else 'cpu'
torch.manual_seed(SEED); np.random.seed(SEED)
D = Data(dev, K=K_NEG, seed=SEED, holdout_folds=())
# monitoring split: a few random structures leave training
rng = np.random.default_rng(SEED + 7)
tr_sid = np.unique(D.sid[D.tr])
val_sid = set(rng.choice(tr_sid, size=min(N_VAL_STRUCT, max(1, len(tr_sid) // 10)), replace=False).tolist())
is_val = np.array([s in val_sid for s in D.sid], bool)
val_ids = np.where(is_val & np.isin(np.arange(len(D.sid)), D.tr))[0]
D.tr = D.tr[~is_val[D.tr]]
key = D.sid * 2 + (D.mode > 0)
D.tr_groups = np.array([D.key2g[k] for k in np.unique(key[D.tr])])
val_ids = rng.choice(val_ids, size=min(3000, len(val_ids)), replace=False)
log(f'train spectra {len(D.tr):,} groups {len(D.tr_groups):,} | monitor spectra {len(val_ids):,} | nbits {D.nbits} | {dev}')

model = fpnet.FPNet(D.nbits, d=D_MODEL, layers=LAYERS, heads=HEADS).to(dev)
log(f'FPNet params {sum(p.numel() for p in model.parameters())/1e6:.1f}M')
opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WD)
amp = fpnet.autocast_dtype(dev)
scaler = torch.amp.GradScaler('cuda', enabled=(dev == 'cuda' and amp == torch.float16))
step, total_steps, best = 0, None, -1.0

if RESUME and not LOCAL:
    ck = sorted((p for p in glob.glob('/kaggle/input/**/ckpt_train.pt', recursive=True) if 'fpnet-bank-full' in p), key=len)
    if ck:
        st = torch.load(ck[0], map_location='cpu', weights_only=False)
        model.load_state_dict(st['model']); opt.load_state_dict(st['opt'])
        step, total_steps, best = st['step'], st['total_steps'], st.get('best', -1.0)
        log(f'resumed from {ck[0]} at step {step}/{total_steps}')


def lr_at(s):
    if s < WARMUP: return LR * (s + 1) / WARMUP
    if not total_steps: return LR
    p = min(1.0, (s - WARMUP) / max(1, total_steps - WARMUP))
    return LR * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * p)))


def monitor():
    model.eval(); rr = []
    with torch.no_grad():
        for s in range(0, len(val_ids), 128):
            ids = val_ids[s:s + 128]
            items = [D.item(int(i), 0.0, False) for i in ids]
            with torch.autocast('cuda', dtype=amp, enabled=dev == 'cuda'):
                z = model(*fpnet.collate(items, dev))[0].float()
            for r, i in enumerate(ids):
                pid = D.sid2pid[D.sid[i]]; m = D.pmass[pid]; tol = m * 10e-6
                lo = np.searchsorted(D.pmass, m - tol, 'left'); hi = np.searchsorted(D.pmass, m + tol, 'right')
                sc = fpnet.unpack_gpu(D.PFP[lo:hi], D.nbits) @ z[r]
                rank = int((sc > sc[pid - lo]).sum().item()) + 1
                rr.append(1.0 / rank if rank <= 25 else 0.0)
    model.train()
    return float(np.mean(rr)) if rr else 0.0


def save(final=False):
    tmp = f'{OUT}/ckpt_train.tmp'
    torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), step=step, total_steps=total_steps, best=best), tmp)
    os.replace(tmp, f'{OUT}/ckpt_train.pt')
    fpnet.save_ckpt(f'{OUT}/fpnet_bank_full.pt', model, step,
                    extra=dict(trained_on='all training rows', objective='window CE + BCE + element MSE'))
    log(f'saved step {step}{" (final)" if final else ""}')


# producer thread: CPU batch building overlaps GPU steps (one thread -> D.rng stays single-threaded)
Q = queue.Queue(maxsize=6); STOP = threading.Event()
def producer():
    while not STOP.is_set():
        ids = D.sample_ids(BS)
        Q.put(D.batch(ids, MERGE_P, AUG))
threading.Thread(target=producer, daemon=True).start()

budget = min(TRAIN_HOURS, SESSION_HOURS - (time.time() - T0) / 3600) * 3600
t_start, t_ck, calib_at, run_loss = time.time(), time.time(), step + 300, 0.0
model.train()
while True:
    inp, pos, cand = Q.get()
    for g in opt.param_groups: g['lr'] = lr_at(step)
    with torch.autocast('cuda', dtype=amp, enabled=dev == 'cuda'):
        z, el = model(*inp)
    z = z.float(); el = el.float()
    fp = fpnet.unpack_gpu(D.PFP[cand], D.nbits)                  # (B, 1+K, nbits), candidate 0 = true structure
    sc = torch.einsum('bkn,bn->bk', fp, z)
    loss = (F.cross_entropy(sc, torch.zeros(len(sc), dtype=torch.long, device=dev))
            + W_BCE * F.binary_cross_entropy_with_logits(z, fp[:, 0])
            + W_EL * F.mse_loss(el, D.elem[pos]))
    opt.zero_grad(set_to_none=True)
    scaler.scale(loss).backward(); scaler.unscale_(opt)
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    scaler.step(opt); scaler.update()
    step += 1; run_loss = 0.98 * run_loss + 0.02 * loss.item() if step > 1 else loss.item()
    el_t = time.time() - t_start
    if total_steps is None and step >= calib_at:      # fix the cosine schedule length from measured speed
        total_steps = step + int((budget - el_t) / (el_t / (step - (calib_at - 300))) * 0.97)
        log(f'speed {(step - (calib_at - 300)) / el_t:.2f} steps/s -> total_steps {total_steps:,}')
        if DRY_RUN:
            STOP.set(); log('DRY_RUN: no weights written'); sys.exit(0)
    if step % 500 == 0 or LOCAL:
        log(f'step {step:,}/{total_steps or "?"} loss {run_loss:.4f} lr {lr_at(step):.2e}')
    if time.time() - t_ck > CKPT_MINUTES * 60:
        mrr = monitor(); best = max(best, mrr); log(f'monitor window MRR@25 {mrr:.4f}'); save(); t_ck = time.time()
    if (total_steps and step >= total_steps) or el_t > budget:
        break
STOP.set()
mrr = monitor(); log(f'final monitor window MRR@25 {mrr:.4f}')
save(final=True)
log('done'); print(os.listdir(OUT))
