# M1 FragFormer: learned fragmentation scorer for same-formula isomers (research/ttt_model_designs.md, M1).
# Input: per-(spectrum, candidate) peak-annotation arrays from kernels casmi26-fragformer-data-s0/-s1/-s2 (training groups:
# true structure + up to 31 same-formula decoys, holdout structures excluded) and -ho (holdout molecules x top-100
# candidates of the holdout ranker). Objective: listwise softmax over each group. Gate G1 on the holdout: same-formula AUC
# and MRR per class, against (a) explained-intensity physics proxy from the same annotation and (b) the holdout ranker.
# ---- switches --------------------------------------------------------------------------------------------------------
DRY_RUN = False          # True: ~200 steps, print speed and projections, write nothing
TRAIN_HOURS = 3.0        # training budget (capped by the session)
SESSION_HOURS = 8.6
D_MODEL, LAYERS, HEADS, DROPOUT = 128, 4, 4, 0.1
BS = 64                  # groups per step (each up to 32 candidates)
LR, WD, WARMUP = 3e-4, 0.01, 1000
VAL_FRAC = 0.05          # training groups held out (by structure) to monitor
EVAL_EVERY_MIN = 20
SEED = 0
CAND_TOK_DROP = 0.3      # probability of zeroing the candidate-descriptor token in training (anti-shortcut)
# ----------------------------------------------------------------------------------------------------------------------
import glob, json, math, os, sys, time, hashlib
import numpy as np
T0 = time.time()
def log(m): print(f'[{time.time()-T0:7.0f}s] {m}', flush=True)

LOCAL = os.environ.get('FF_LOCAL')       # local smoke test: dir holding out_fragformer_s0_tiny / out_fragformer_ho_tiny
if LOCAL:
    TRAIN_GLOB = os.path.join(LOCAL, 'out_fragformer_s0_tiny', '**', 'chunk_*.npz')
    HO_GLOB = os.path.join(LOCAL, 'out_fragformer_ho_tiny', '**', 'ho_*.npz')
    OUT = os.environ.get('FF_OUT', os.path.join(LOCAL, 'out_fragformer_train_local'))
    TRAIN_HOURS, D_MODEL, LAYERS, BS, WARMUP, EVAL_EVERY_MIN = float(os.environ.get('FF_HOURS', '0.01')), 32, 2, 8, 10, 0.2
else:
    TRAIN_GLOB, HO_GLOB, OUT = '/kaggle/input/**/chunk_*.npz', '/kaggle/input/**/ho_*.npz', '/kaggle/working'
os.makedirs(OUT, exist_ok=True)

import torch, torch.nn as nn, torch.nn.functional as F
dev = 'cuda' if torch.cuda.is_available() else 'cpu'
torch.manual_seed(SEED); rng = np.random.default_rng(SEED)
log(f'device {dev} torch {torch.__version__}')

# ---------------------------------------------------------------- data
def load(pattern):
    files = sorted(glob.glob(pattern, recursive=True))
    assert files, pattern
    parts = {k: [] for k in ['spec_tok', 'peaks', 'peak_n', 'g_ik14', 'g_key', 'g_lib', 'g_formula', 'g_ncand',
                             'cand_tok', 'match', 'c_label', 'c_src', 'c_score', 'c_formula', 'c_ik14', 'c_smiles']}
    for f in files:
        z = np.load(f, allow_pickle=False)
        for k in parts: parts[k].append(z[k])
    d = {k: np.concatenate(v) for k, v in parts.items()}
    d['g_start'] = np.concatenate([[0], np.cumsum(d['g_ncand'].astype(np.int64))[:-1]])
    assert d['g_start'][-1] + d['g_ncand'][-1] == len(d['c_label'])
    log(f'loaded {len(files)} files {pattern}: groups {len(d["g_ncand"]):,} candidates {len(d["c_label"]):,}')
    return d

TR = load(TRAIN_GLOB)
HO = load(HO_GLOB)
NM = TR['match'].shape[2]; NP4 = TR['peaks'].shape[2]; NC = TR['cand_tok'].shape[1]; NS = TR['spec_tok'].shape[1]
MAXP = TR['peaks'].shape[1]

def clean(a):
    a = np.nan_to_num(a.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    return a

# normalisation stats from a training sample (stored in the checkpoint)
_s = rng.choice(len(TR['c_label']), size=min(20000, len(TR['c_label'])), replace=False)
def stats(x):
    x = clean(x).reshape(-1, x.shape[-1]); mu = x.mean(0); sd = x.std(0); sd[sd < 1e-6] = 1.0
    return mu.astype(np.float32), sd.astype(np.float32)
NORM = dict(match=stats(TR['match'][_s]), cand=stats(TR['cand_tok'][_s]), spec=stats(TR['spec_tok']),
            peaks=stats(TR['peaks']))

# split training groups by structure
def h01(s): return int(hashlib.md5(s.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
is_val = np.array([h01(s) < VAL_FRAC for s in TR['g_ik14']])
tr_g, va_g = np.where(~is_val)[0], np.where(is_val)[0]
log(f'train groups {len(tr_g):,}  val groups {len(va_g):,}')

def batch(D, gids, maxc=None, cand_drop=0.0):
    """Tensors for groups gids: candidates padded to C per group. Returns dict and (G, C) masks/labels."""
    nc = D['g_ncand'][gids].astype(np.int64)
    C = int(nc.max()) if maxc is None else int(maxc)
    G = len(gids)
    idx = np.full((G, C), -1, np.int64)
    for i, (g, n) in enumerate(zip(gids, nc)):
        n = min(n, C); idx[i, :n] = D['g_start'][g] + np.arange(n)
    cm = idx >= 0; flat = np.where(cm, idx, 0)
    m = (clean(D['match'][flat]) - NORM['match'][0]) / NORM['match'][1]               # G,C,P,NM
    ct = (clean(D['cand_tok'][flat]) - NORM['cand'][0]) / NORM['cand'][1]             # G,C,NC
    if cand_drop > 0:
        ct = ct * (rng.random((G, C, 1)) >= cand_drop)
    pk = (clean(D['peaks'][gids]) - NORM['peaks'][0]) / NORM['peaks'][1]              # G,P,4
    st = (clean(D['spec_tok'][gids]) - NORM['spec'][0]) / NORM['spec'][1]             # G,NS
    pm = np.arange(MAXP)[None, :] < D['peak_n'][gids][:, None].astype(np.int64)       # G,P
    y = np.where(cm, D['c_label'][flat], 0).astype(np.float32)
    T = lambda a, dt=torch.float32: torch.from_numpy(np.ascontiguousarray(a)).to(dev, dt)
    return dict(m=T(m), ct=T(ct), pk=T(pk), st=T(st), pm=T(pm, torch.bool), cm=T(cm, torch.bool), y=T(y)), flat, cm

# ---------------------------------------------------------------- model
class FragFormer(nn.Module):
    def __init__(s, d=D_MODEL, layers=LAYERS, heads=HEADS, drop=DROPOUT):
        super().__init__()
        s.peak_in = nn.Sequential(nn.Linear(NP4 + NM, d), nn.GELU(), nn.Linear(d, d))
        s.cand_in = nn.Sequential(nn.Linear(NC, d), nn.GELU(), nn.Linear(d, d))
        s.spec_in = nn.Sequential(nn.Linear(NS, d), nn.GELU(), nn.Linear(d, d))
        s.cls = nn.Parameter(torch.zeros(1, 1, d))
        s.enc = nn.TransformerEncoder(nn.TransformerEncoderLayer(d, heads, 4 * d, drop, batch_first=True,
                                                                 norm_first=True, activation='gelu'), layers)
        s.head = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d), nn.GELU(), nn.Linear(d, 1))

    def forward(s, m, ct, pk, st, pm, cm):
        G, C, P, _ = m.shape
        x = torch.cat([m, pk[:, None].expand(G, C, P, pk.shape[-1])], -1)               # G,C,P,NM+4
        tok = s.peak_in(x).reshape(G * C, P, -1)
        extra = torch.stack([s.cand_in(ct).reshape(G * C, -1), s.spec_in(st)[:, None].expand(G, C, -1).reshape(G * C, -1)], 1)
        tok = torch.cat([s.cls.expand(G * C, 1, -1), extra, tok], 1)
        pad = torch.cat([torch.zeros(G * C, 3, dtype=torch.bool, device=m.device),
                         ~pm[:, None].expand(G, C, P).reshape(G * C, P)], 1)
        h = s.enc(tok, src_key_padding_mask=pad)[:, 0]
        return s.head(h).reshape(G, C).masked_fill(~cm, -1e4)

model = FragFormer().to(dev)
log(f'FragFormer params {sum(p.numel() for p in model.parameters())/1e6:.2f}M')
opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WD)
amp = dev == 'cuda'
scaler = torch.amp.GradScaler('cuda', enabled=amp)

def loss_fn(sc, y, cm):
    tgt = y / y.sum(1, keepdim=True).clamp(min=1)
    return -(tgt * F.log_softmax(sc.float(), 1)).sum(1).mean()

@torch.no_grad()
def score(D, gids, bs=None):
    model.eval(); out = np.full(len(D['c_label']), np.nan, np.float32)
    bs = bs or max(1, BS // 2)
    for i in range(0, len(gids), bs):
        b, flat, cm = batch(D, gids[i:i + bs])
        with torch.autocast('cuda', enabled=amp):
            sc = model(b['m'], b['ct'], b['pk'], b['st'], b['pm'], b['cm']).float().cpu().numpy()
        out[flat[cm]] = sc[cm]
    model.train(); return out

def group_metrics(D, sc, gids):
    """Mean over groups of AUC(true vs decoys) and MRR (rank of true among the group's candidates)."""
    auc, rr = [], []
    for g in gids:
        s0, n = D['g_start'][g], D['g_ncand'][g]
        s, y = sc[s0:s0 + n], D['c_label'][s0:s0 + n]
        if y.sum() < 1 or (y == 0).sum() < 1 or np.isnan(s).any(): continue
        t = s[y == 1].max(); dec = s[y == 0]
        auc.append(((t > dec).sum() + 0.5 * (t == dec).sum()) / len(dec))
        r = 1 + (dec > t).sum(); rr.append(1.0 / r if r <= 25 else 0.0)
    return float(np.mean(auc)) if auc else float('nan'), float(np.mean(rr)) if rr else float('nan')

def src_auc(D, sc, gids, src):
    """AUC of the true structure against decoys of one source only (shortcut check: 1 = training-library decoys)."""
    a = []
    for g in gids:
        s0, n = D['g_start'][g], D['g_ncand'][g]
        s, y, cs = sc[s0:s0 + n], D['c_label'][s0:s0 + n], D['c_src'][s0:s0 + n]
        dec = s[(y == 0) & (cs == src)]
        if y.sum() < 1 or len(dec) == 0 or np.isnan(s).any(): continue
        t = s[y == 1].max(); a.append(((t > dec).sum() + 0.5 * (t == dec).sum()) / len(dec))
    return float(np.mean(a)) if a else float('nan'), len(a)

def proxy(D):
    """Physics proxy from the same annotation: intensity-weighted explained fraction (matched2) per candidate."""
    inten = clean(D['peaks'][:, :, 1]) ** 2                                         # sqrt intensity -> intensity
    w = inten / np.clip(inten.sum(1, keepdims=True), 1e-9, None)
    cg = np.repeat(np.arange(len(D['g_ncand'])), D['g_ncand'].astype(np.int64))
    return (clean(D['match'][:, :, 0]) * w[cg]).sum(1).astype(np.float32)

# ---------------------------------------------------------------- train
budget = min(TRAIN_HOURS, SESSION_HOURS - (time.time() - T0) / 3600) * 3600
step, best, t_ev, t_start, total, run = 0, -1.0, time.time(), time.time(), None, None
hist = []
def lr_at(s):
    if s < WARMUP: return LR * (s + 1) / WARMUP
    if not total: return LR
    p = min(1.0, (s - WARMUP) / max(1, total - WARMUP)); return LR * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * p)))

def evaluate(tag):
    sv = score(TR, va_g)
    auc, mrr = group_metrics(TR, sv, va_g)
    a_tr = src_auc(TR, sv, va_g, 1); a_db = [src_auc(TR, sv, va_g, k) for k in (2, 3, 4)]
    log(f'{tag} val AUC {auc:.4f} MRR {mrr:.4f} | AUC vs train-lib decoys {a_tr[0]:.4f} (n {a_tr[1]}) '
        f'vs COCONUT {a_db[0][0]:.4f} LOTUS {a_db[1][0]:.4f} PubChem {a_db[2][0]:.4f}')
    return auc, mrr

def save(tag='fragformer.pt'):
    torch.save(dict(model=model.state_dict(), norm={k: [v[0].tolist(), v[1].tolist()] for k, v in NORM.items()},
                    cfg=dict(D_MODEL=D_MODEL, LAYERS=LAYERS, HEADS=HEADS, NM=NM, NP4=NP4, NC=NC, NS=NS, MAXP=MAXP),
                    step=step, hist=hist), os.path.join(OUT, tag))

pa, pm_ = group_metrics(TR, proxy(TR), va_g)
log(f'physics proxy (explained intensity) val AUC {pa:.4f} MRR {pm_:.4f}')
model.train()
while True:
    gids = rng.choice(tr_g, size=min(BS, len(tr_g)), replace=False)
    b, _, _ = batch(TR, gids, cand_drop=CAND_TOK_DROP)
    for g in opt.param_groups: g['lr'] = lr_at(step)
    with torch.autocast('cuda', enabled=amp):
        sc = model(b['m'], b['ct'], b['pk'], b['st'], b['pm'], b['cm'])
    loss = loss_fn(sc, b['y'], b['cm'])
    opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.unscale_(opt)
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); scaler.step(opt); scaler.update()
    step += 1; run = loss.item() if run is None else 0.98 * run + 0.02 * loss.item()
    el = time.time() - t_start
    if total is None and step == 200:
        total = int(budget / (el / 200) * 0.95)
        log(f'speed {200/el:.2f} steps/s -> total_steps {total:,} ({total*BS/max(1,len(tr_g)):.1f} epochs)')
        if DRY_RUN: log('DRY_RUN: no weights written'); sys.exit(0)
    if step % 500 == 0 or LOCAL: log(f'step {step:,}/{total or "?"} loss {run:.4f} lr {lr_at(step):.2e}')
    if time.time() - t_ev > EVAL_EVERY_MIN * 60:
        auc, mrr = evaluate(f'step {step}'); hist.append((step, auc, mrr))
        if auc > best: best = auc; save()
        save('fragformer_last.pt'); t_ev = time.time()
    if (total and step >= total) or el > budget: break
auc, mrr = evaluate('final'); hist.append((step, auc, mrr))
if auc > best: best = auc; save()
save('fragformer_last.pt')
model.load_state_dict(torch.load(os.path.join(OUT, 'fragformer.pt'), map_location=dev, weights_only=False)['model'])

# ---------------------------------------------------------------- gate G1 on the holdout
sh = score(HO, np.arange(len(HO['g_ncand'])))
px = proxy(HO)
import pandas as pd
cg = np.repeat(np.arange(len(HO['g_ncand'])), HO['g_ncand'].astype(np.int64))
mol = np.array([k.split('|')[0] for k in HO['g_key']])
df = pd.DataFrame(dict(mol=mol[cg], cls=HO['g_lib'][cg], ik14=HO['c_ik14'], smiles=HO['c_smiles'],
                       same=HO['c_formula'] == HO['g_formula'][cg], label=HO['c_label'], ranker=HO['c_score'],
                       ff=sh, proxy=px))
cand = df.groupby(['mol', 'ik14'], as_index=False).agg(cls=('cls', 'first'), smiles=('smiles', 'first'),
                                                        same=('same', 'first'), label=('label', 'max'),
                                                        ranker=('ranker', 'first'), ff=('ff', 'mean'), proxy=('proxy', 'mean'))
cand.to_parquet(os.path.join(OUT, 'fragformer_holdout_scores.parquet'))   # every holdout candidate, for stage-2 / FR use

def per_mol(d, col):
    out = {}
    for m, g in d.groupby('mol'):
        g = g[g.same]
        if g.label.sum() < 1 or (g.label == 0).sum() < 1: continue
        t = g[col][g.label == 1].max(); dec = g[col][g.label == 0].values
        auc = ((t > dec).sum() + 0.5 * (t == dec).sum()) / len(dec)
        r = 1 + (dec > t).sum()
        out[m] = (g.cls.iloc[0], auc, 1.0 / r if r <= 25 else 0.0)
    return out

res = {c: per_mol(cand, c) for c in ['ff', 'proxy', 'ranker']}
mols = sorted(set(res['ff']) & set(res['proxy']) & set(res['ranker']))
rep = {'val_hist': hist, 'groups_train': int(len(tr_g)), 'steps': step}
for cls in sorted(set(res['ff'][m][0] for m in mols)):
    ms = [m for m in mols if res['ff'][m][0] == cls]
    A = {c: np.array([res[c][m][1] for m in ms]) for c in res}
    R = {c: np.array([res[c][m][2] for m in ms]) for c in res}
    bt = rng.integers(0, len(ms), size=(2000, len(ms)))
    def ci(x): v = x[bt].mean(1); return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
    rep[f'class_{cls}'] = dict(n=len(ms), **{f'auc_{c}': float(A[c].mean()) for c in A}, **{f'mrr_{c}': float(R[c].mean()) for c in R},
                               d_auc_ff_minus_proxy=[float((A['ff'] - A['proxy']).mean())] + ci(A['ff'] - A['proxy']),
                               d_auc_ff_minus_ranker=[float((A['ff'] - A['ranker']).mean())] + ci(A['ff'] - A['ranker']),
                               d_mrr_ff_minus_ranker=[float((R['ff'] - R['ranker']).mean())] + ci(R['ff'] - R['ranker']))
    log(f'G1 class {cls} n {len(ms)}: same-formula AUC ff {A["ff"].mean():.4f} proxy {A["proxy"].mean():.4f} '
        f'ranker {A["ranker"].mean():.4f} | d(ff-proxy) {rep[f"class_{cls}"]["d_auc_ff_minus_proxy"]}')
json.dump(rep, open(os.path.join(OUT, 'g1_report.json'), 'w'), indent=1)
log('done'); print(sorted(os.listdir(OUT)))
