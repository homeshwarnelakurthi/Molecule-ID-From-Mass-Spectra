"""Peak-transformer spectrum -> Morgan-2048 fingerprint model (GPU).

Each peak is a token: sinusoidal encoding of exact m/z and of the neutral loss (precursor - m/z), plus intensity.
Extra tokens: [CLS], precursor neutral mass (sinusoidal), adduct, polarity, collision energy.

Train (Kaggle GPU):  python -I fp_model2.py train --tag holdout --epochs 30 --out /kaggle/working
Timing dry run:      python -I fp_model2.py train --tag holdout --dry-run 200 --out /tmp
                     (trains 200 steps, prints it/s, projected epoch / full-run time, val + checkpoint cost; exits)
Virtual epochs:      --epoch-steps N -> validate / save best every N optimizer steps; --epochs counts these units.
                     Data is streamed as consecutive passes (one pass = up to --cap spectra per structure, shuffled).
Checkpoint/resume:   <out>/ckpt.pt (model + optimizer + GradScaler + RNG + step / pass position + best) is written every
                     --ckpt-minutes, at every (virtual) epoch end and when the --max-hours guard fires (checked every
                     step).  --resume <file|dir|auto> continues from it ('auto' = <out>/ckpt.pt if present).
Weights:             fpnet2_last.pt (every epoch) and fpnet2.pt (best val Tanimoto) = {'cfg', 'sd'} as before.
Reproducibility:     seeds (torch, numpy) come from --seed; CUDA kernels and fp16 autocast are not bit-deterministic.
Inference:           load_model2(path) / predict_spectra(model, rows)   (used by fp_features.py --model-type 2)
"""
import argparse
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as Fn

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ADDUCTS, ADDUCT_ID, WORK  # noqa: E402

NBITS = 2048
MAXP = 64


def ion_prec(M, adduct):
    n, z, d = ADDUCTS[adduct]
    return (n * M + d) / abs(z)


class Sinus(nn.Module):
    """Sinusoidal encoding of a mass with wavelengths 1e-3 .. 1e4 Da (resolves ~mDa differences)."""
    def __init__(self, dim, lo=-3.0, hi=4.0):
        super().__init__()
        wl = 10 ** torch.linspace(lo, hi, dim // 2)
        self.register_buffer('freq', 2 * math.pi / wl)

    def forward(self, x):
        a = x.unsqueeze(-1) * self.freq
        return torch.cat([a.sin(), a.cos()], -1)


class PeakFormer(nn.Module):
    def __init__(self, d=384, layers=6, heads=8, sin=128, drop=0.1, nbits=NBITS):
        super().__init__()
        self.sin = Sinus(sin)
        self.peak = nn.Sequential(nn.Linear(2 * sin + 1, d), nn.GELU(), nn.Linear(d, d))
        self.prec = nn.Sequential(nn.Linear(sin, d), nn.GELU(), nn.Linear(d, d))
        self.adduct = nn.Embedding(len(ADDUCT_ID) + 1, d)
        self.mode = nn.Embedding(2, d)
        self.ce = nn.Embedding(13, d)
        self.cls = nn.Parameter(torch.zeros(1, 1, d))
        enc = nn.TransformerEncoderLayer(d, heads, 4 * d, drop, activation='gelu', batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(enc, layers, enable_nested_tensor=False)  # norm_first: no nested tensors
        self.head = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 2 * d), nn.GELU(), nn.Dropout(drop), nn.Linear(2 * d, nbits))

    def forward(self, mz, it, prec, M, add, mode, ce):
        # mz, it: [B, P] (0-padded);  prec, M: [B];  add, mode, ce: [B] long
        mask = it > 0
        loss = (prec.unsqueeze(1) - mz).clamp(min=0)
        x = self.peak(torch.cat([self.sin(mz), self.sin(loss), it.unsqueeze(-1)], -1))
        meta = (self.prec(self.sin(M)) + self.adduct(add) + self.mode(mode) + self.ce(ce)).unsqueeze(1)
        B = mz.shape[0]
        x = torch.cat([self.cls.expand(B, -1, -1) + meta, x], 1)
        pad = torch.cat([torch.zeros(B, 1, dtype=torch.bool, device=mz.device), ~mask], 1)
        h = self.enc(x, src_key_padding_mask=pad)
        return self.head(h[:, 0])


def pack_rows(rows):
    """rows: iterable of (mz, it, M, prec, adduct, mode, ce) -> dict of numpy arrays."""
    rows = list(rows)
    B = len(rows)
    mz = np.zeros((B, MAXP), np.float32); it = np.zeros((B, MAXP), np.float32)
    M = np.zeros(B, np.float32); prec = np.zeros(B, np.float32)
    add = np.zeros(B, np.int64); mode = np.zeros(B, np.int64); ce = np.full(B, 12, np.int64)
    for i, (m, w, Mi, p, a, md, c) in enumerate(rows):
        k = min(len(m), MAXP)
        if len(m) > MAXP:
            idx = np.argsort(-w)[:MAXP]
            m, w = m[idx], w[idx]
        mz[i, :k], it[i, :k] = m[:k], w[:k]
        M[i], prec[i] = Mi, p
        add[i] = ADDUCT_ID.get(a, len(ADDUCT_ID)); mode[i] = int(md == 'negative')
        ce[i] = 12 if (c is None or c != c) else int(min(max(c // 10, 0), 11))
    return dict(mz=mz, it=it, M=M, prec=prec, add=add, mode=mode, ce=ce)


def to_t(b, dev):
    return {k: torch.from_numpy(v).to(dev) for k, v in b.items()}


def run_model(model, b):
    return model(b['mz'], b['it'], b['prec'], b['M'], b['add'], b['mode'], b['ce'])


# ---------------------------------------------------------------- training
def build_arrays(tag):
    d = WORK / tag
    meta = pd.read_parquet(d / 'lib_meta.parquet', columns=['struct_id', 'M_obs', 'adduct', 'mode', 'ce'])
    z = np.load(d / 'lib_spec.npz')
    MZ, IT, OFF = z['mz'], z['it'], z['off']
    N = len(meta)
    lens = np.diff(OFF)
    mz = np.zeros((N, MAXP), np.float32); it = np.zeros((N, MAXP), np.float32)
    col = np.arange(MAXP)
    pos = OFF[:-1, None] + col[None, :]
    valid = col[None, :] < lens[:, None]
    mz[valid] = MZ[pos[valid]]; it[valid] = IT[pos[valid]]
    M = meta.M_obs.to_numpy(np.float32)
    add = meta.adduct.map(lambda a: ADDUCT_ID.get(a, len(ADDUCT_ID))).to_numpy(np.int64)
    prec = np.array([ion_prec(m, a) for m, a in zip(meta.M_obs.to_numpy(), meta.adduct.to_numpy())], np.float32)
    mode = (meta['mode'] == 'negative').to_numpy(np.int64)
    c = meta.ce.to_numpy()
    ce = np.where(np.isnan(c), 12, np.clip(np.nan_to_num(c) // 10, 0, 11)).astype(np.int64)
    return dict(mz=mz, it=it, M=M, prec=prec, add=add, mode=mode, ce=ce), meta.struct_id.to_numpy(np.int64)


def struct_fps(tag):
    from build_candidates import fp_chunk
    st = pd.read_parquet(WORK / tag / 'structs.parquet', columns=['struct_id', 'smiles'])
    fp, ok = fp_chunk(st.smiles.tolist())
    out = np.zeros((st.struct_id.max() + 1, NBITS // 8), np.uint8)
    out[st.struct_id.to_numpy()[ok]] = fp[ok]
    return out, ok.mean()


def _save_atomic(obj, path):
    path = Path(path)
    tmp = path.with_name(path.name + '.tmp')
    torch.save(obj, tmp)
    os.replace(tmp, path)


def _resolve_resume(r, out):
    if not r:
        return None
    if r == 'auto':
        p = Path(out) / 'ckpt.pt'
        return p if p.exists() else None
    p = Path(r)
    if p.is_dir():
        hits = sorted(p.rglob('ckpt.pt'), key=lambda q: len(str(q)))
        if not hits:
            raise FileNotFoundError(f'no ckpt.pt under {p}')
        p = hits[0]
    if not p.exists():
        raise FileNotFoundError(p)
    return p


@torch.no_grad()
def evaluate(model, G, FP, sid_t, va_idx, dev):
    model.eval(); P = []
    vi = torch.from_numpy(va_idx).to(dev)
    with torch.autocast(device_type='cuda', dtype=torch.float16, enabled=dev == 'cuda'):
        for b0 in range(0, len(vi), 2048):
            bi = vi[b0:b0 + 2048]
            P.append(torch.sigmoid(run_model(model, {k: v[bi] for k, v in G.items()}).float()))
    P = torch.cat(P); Y = FP[sid_t[vi]].float()
    vbce = Fn.binary_cross_entropy(P.clamp(1e-6, 1 - 1e-6), Y).item()
    pb = (P > 0.5).float()
    tani = ((pb * Y).sum(1) / ((pb + Y) > 0).float().sum(1).clamp(min=1)).mean().item()
    # retrieval proxy: rank of true fp among 2000 val fps by log-likelihood
    top1 = float('nan')
    if len(Y) >= 2000:
        lp, lq = torch.log(P[:2000].clamp(1e-4, 1 - 1e-4)), torch.log1p(-P[:2000].clamp(1e-4, 1 - 1e-4))
        ll = lp @ Y[:2000].T + lq @ (1 - Y[:2000]).T
        top1 = (ll.argmax(1) == torch.arange(2000, device=dev)).float().mean().item()
    model.train()
    return vbce, tani, top1


def train(a):
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    if dev == 'cuda':
        torch.backends.cuda.matmul.allow_tf32 = True     # no-op on T4 (no TF32), helps on A100/L4
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
    torch.manual_seed(a.seed); rng = np.random.default_rng(a.seed)
    t0 = time.time()
    deadline = t0 + a.max_hours * 3600 - a.reserve_min * 60     # stop training here; leaves time for the final save
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    X, sid = build_arrays(a.tag)
    fps, okrate = struct_fps(a.tag)
    print(f'{len(sid)} spectra, {len(np.unique(sid))} structures, fp ok {okrate:.4f} ({time.time() - t0:.0f}s)', flush=True)
    G = {k: torch.from_numpy(np.require(v, requirements="W")).to(dev) for k, v in X.items()}
    FP = torch.from_numpy(np.unpackbits(fps, axis=1)).to(dev)   # [S, 2048] uint8
    sid_t = torch.from_numpy(sid).to(dev)
    us = np.unique(sid)
    val_s = rng.choice(us, size=min(3000, len(us) // 5), replace=False)
    is_val = np.isin(sid, val_s)
    va_idx = rng.choice(np.where(is_val)[0], size=min(20000, is_val.sum()), replace=False)
    tr = pd.DataFrame({'i': np.where(~is_val)[0], 's': sid[~is_val]})
    if a.limit:
        tr = tr.sample(n=min(a.limit, len(tr)), random_state=0)
        va_idx = va_idx[:2000]

    ck_path = _resolve_resume(a.resume, out)
    ck = torch.load(ck_path, map_location=dev, weights_only=False) if ck_path else None
    if ck is not None:                      # architecture always comes from the checkpoint
        a.dim, a.layers = ck['cfg']['d'], ck['cfg']['layers']
    model = PeakFormer(d=a.dim, layers=a.layers).to(dev)
    cfg = dict(d=a.dim, layers=a.layers)
    print('params', sum(p.numel() for p in model.parameters()) / 1e6, 'M', f'device {dev}', flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
    scaler = torch.amp.GradScaler(enabled=dev == 'cuda')
    pass_n = int(min(len(tr), tr.groupby('s').size().clip(upper=a.cap).sum()))
    steps_pass = math.ceil(pass_n / a.bs)
    ep_steps = a.epoch_steps or steps_pass
    total = ep_steps * a.epochs
    print(f'data pass: {pass_n} samples = {steps_pass} steps @ bs {a.bs}; epoch = {ep_steps} steps; '
          f'{a.epochs} epochs = {total} steps = {total * a.bs / max(pass_n, 1):.2f} passes', flush=True)

    def new_pass():
        idx = tr.sample(frac=1, random_state=int(rng.integers(1e9))).groupby('s').head(a.cap).i.to_numpy()
        return torch.from_numpy(rng.permutation(idx)).to(dev)

    step, pos, n_pass, best, perm = 0, 0, 0, -1.0, None
    if ck is not None:
        model.load_state_dict(ck['sd']); opt.load_state_dict(ck['opt'])
        if ck.get('scaler') and dev == 'cuda':
            scaler.load_state_dict(ck['scaler'])
        step, pos, n_pass, best = ck['step'], ck['pos'], ck['n_pass'], ck['best']
        perm = ck['perm'].to(dev) if ck.get('perm') is not None else None
        rng.bit_generator.state = ck['np_rng']
        torch.set_rng_state(ck['torch_rng'])
        if dev == 'cuda' and ck.get('cuda_rng') is not None:
            torch.cuda.set_rng_state(ck['cuda_rng'])
        if ck.get('n_spectra') not in (None, len(sid)):
            print(f'WARNING: checkpoint was trained on {ck["n_spectra"]} spectra, data now has {len(sid)}', flush=True)
        if ck.get('total') != total:
            print(f'NOTE: schedule total {ck.get("total")} -> {total} steps (cosine LR re-stretched)', flush=True)
        print(f'resumed from {ck_path}: step {step} (epoch {step / ep_steps:.2f}), pass {n_pass} pos {pos}, '
              f'best {best:.4f}', flush=True)
        del ck

    def checkpoint(tag):
        ts = time.time()
        st = {'cfg': cfg, 'sd': model.state_dict(), 'opt': opt.state_dict(), 'scaler': scaler.state_dict(),
              'step': step, 'pos': pos, 'n_pass': n_pass, 'best': best, 'total': total,
              'perm': perm.cpu() if perm is not None else None, 'np_rng': rng.bit_generator.state,
              'torch_rng': torch.get_rng_state(), 'cuda_rng': torch.cuda.get_rng_state() if dev == 'cuda' else None,
              'n_spectra': len(sid), 'args': vars(a)}
        _save_atomic(st, out / 'ckpt.pt')
        print(f'   [ckpt {tag}] step {step} -> {out / "ckpt.pt"} ({time.time() - ts:.1f}s)', flush=True)
        return time.time()

    def end_epoch(train_loss):
        nonlocal best
        vbce, tani, top1 = evaluate(model, G, FP, sid_t, va_idx, dev)
        print(f'== epoch {step / ep_steps:.2f} (step {step}/{total}): train {train_loss:.4f} val BCE {vbce:.4f} '
              f'Tanimoto {tani:.3f} retr@1/2000 {top1:.3f} ({(time.time() - t0) / 60:.1f} min)', flush=True)
        state = {'cfg': cfg, 'sd': model.state_dict()}
        _save_atomic(state, out / 'fpnet2_last.pt')
        if tani > best:
            best = tani
            _save_atomic(state, out / 'fpnet2.pt')

    model.train()
    first_logs = {1, 10, 50}
    loss_acc = torch.zeros((), device=dev); n_acc = 0
    ep_loss = torch.zeros((), device=dev); ep_n = 0
    t_log, s_log = time.time(), step
    t_ck = time.time()
    s_start = step
    t_meas, s_meas = None, None
    warm = min(20, max(a.dry_run // 4, 1))
    stop = None
    while step < total:
        if perm is None or pos >= len(perm):
            perm = new_pass(); pos = 0; n_pass += 1
        bi = perm[pos:pos + a.bs]; pos += a.bs
        lr = a.lr * min(1, (step + 1) / 1000) * 0.5 * (1 + math.cos(math.pi * min(step / total, 1)))
        for g in opt.param_groups:
            g['lr'] = lr
        b = {k: v[bi] for k, v in G.items()}           # GPU gather, no per-row Python work
        # augmentation: random intensity jitter + random peak dropout
        if a.aug:
            keep = (torch.rand_like(b['it']) > 0.1).float()
            b['it'] = b['it'] * keep * (1 + 0.1 * torch.randn_like(b['it'])).clamp(min=0.5)
        y = FP[sid_t[bi]].float()
        with torch.autocast(device_type='cuda', dtype=torch.float16, enabled=dev == 'cuda'):
            logit = run_model(model, b)
        loss = Fn.binary_cross_entropy_with_logits(logit.float(), y)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt); nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt); scaler.update()
        ld = loss.detach()
        loss_acc += ld; ep_loss += ld; n_acc += 1; ep_n += 1; step += 1   # no per-step .item() -> no GPU sync
        if a.dry_run and t_meas is None and step - s_start == warm:
            if dev == 'cuda':
                torch.cuda.synchronize()
            t_meas, s_meas = time.time(), step                # exclude warm-up / cudnn autotune steps
        if (a.log_every and step % a.log_every == 0) or step - s_start in first_logs:
            run_loss = loss_acc.item() / max(n_acc, 1); loss_acc.zero_(); n_acc = 0
            now = time.time(); sps = (step - s_log) / max(now - t_log, 1e-9); t_log, s_log = now, step
            left_ep = ep_steps - (step % ep_steps or ep_steps)
            print(f'step {step}/{total} ep {step / ep_steps:.2f} loss {run_loss:.4f} lr {lr:.2e} {sps:.2f} it/s '
                  f'epoch ETA {left_ep / sps / 60:.1f} min, run ETA {(total - step) / sps / 60:.0f} min '
                  f'({(now - t0) / 60:.1f} min elapsed)', flush=True)
        if a.dry_run and step - s_start >= a.dry_run:
            stop = 'dry'; break
        if step % ep_steps == 0 or step == total:
            end_epoch(ep_loss.item() / max(ep_n, 1)); ep_loss.zero_(); ep_n = 0
            t_ck = checkpoint('epoch')
            t_log, s_log = time.time(), step                  # don't count validation in it/s
        elif a.ckpt_minutes and time.time() - t_ck > a.ckpt_minutes * 60:
            t_ck = checkpoint('periodic')
            t_log, s_log = time.time(), step
        if step < total and time.time() > deadline:
            stop = 'time'; break

    if stop == 'dry':
        if dev == 'cuda':
            torch.cuda.synchronize()
        if s_meas is None or step == s_meas:
            t_meas, s_meas = t0, s_start
        n = step - s_meas
        sps = n / (time.time() - t_meas)
        tv = time.time(); evaluate(model, G, FP, sid_t, va_idx, dev); tv = time.time() - tv
        tc = time.time(); checkpoint('dry'); tc = time.time() - tc
        mem = torch.cuda.max_memory_allocated() / 2 ** 30 if dev == 'cuda' else float('nan')
        h_tr = total / sps / 3600
        h_all = h_tr + (total / ep_steps) * (tv + tc) / 3600
        budget = a.max_hours * 3600 - a.reserve_min * 60
        print(f'DRY RUN: {sps:.3f} it/s ({1000 / sps:.0f} ms/step, {sps * a.bs:.0f} samples/s) over {n} steps; '
              f'peak GPU mem {mem:.2f} GiB', flush=True)
        print(f'DRY RUN: validation {tv:.1f}s, checkpoint {tc:.1f}s; data pass {steps_pass} steps = '
              f'{steps_pass / sps / 60:.1f} min; epoch {ep_steps} steps = {ep_steps / sps / 60:.1f} min', flush=True)
        print(f'DRY RUN: {a.epochs} epochs x {ep_steps} = {total} steps -> {h_tr:.2f} h training, '
              f'{h_all:.2f} h incl. val+ckpt; in the {a.max_hours} h budget fit {int(sps * budget)} steps '
              f'(= {sps * budget * a.bs / pass_n:.1f} data passes)', flush=True)
        print(f'DRYRUN_RESULT d={a.dim} layers={a.layers} bs={a.bs} sps={sps:.4f} steps_pass={steps_pass} '
              f'pass_n={pass_n} val_s={tv:.1f} ckpt_s={tc:.1f} mem_gib={mem:.2f} hours_total={h_all:.2f} '
              f'load_s={t_meas - t0:.0f}', flush=True)
        return
    if stop == 'time':
        print(f'time guard: stopping at step {step} ({(time.time() - t0) / 3600:.2f} h)', flush=True)
        if ep_n:                                               # partial epoch: validate so best can update
            end_epoch(ep_loss.item() / ep_n)
        checkpoint('time-guard')
    print('best val Tanimoto', best, flush=True)


# ---------------------------------------------------------------- inference
def load_model2(path, dev='cpu'):
    s = torch.load(path, map_location=dev)
    m = PeakFormer(**s['cfg'])
    m.load_state_dict(s['sd']); m.eval()
    return m.to(dev)


@torch.no_grad()
def predict_spectra(model, rows, bs=512):
    rows = list(rows)
    dev = next(model.parameters()).device
    out = []
    for i in range(0, len(rows), bs):
        out.append(torch.sigmoid(run_model(model, to_t(pack_rows(rows[i:i + bs]), dev))).cpu().numpy())
    return np.concatenate(out) if out else np.zeros((0, NBITS), np.float32)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['train'])
    ap.add_argument('--tag', default='holdout')
    ap.add_argument('--epochs', type=int, default=30, help='number of (virtual) epochs; total steps = epochs * epoch steps')
    ap.add_argument('--epoch-steps', type=int, default=0, help='virtual epoch length in steps (0 = one data pass)')
    ap.add_argument('--bs', type=int, default=512)
    ap.add_argument('--lr', type=float, default=5e-4)
    ap.add_argument('--dim', type=int, default=384)
    ap.add_argument('--layers', type=int, default=6)
    ap.add_argument('--cap', type=int, default=8)
    ap.add_argument('--aug', type=int, default=1)
    ap.add_argument('--max-hours', type=float, default=7.5, help='wall-clock budget from process start (checked every step)')
    ap.add_argument('--reserve-min', type=float, default=3.0, help='minutes kept free before --max-hours for final val/save')
    ap.add_argument('--ckpt-minutes', type=float, default=20.0, help='periodic ckpt.pt interval (0 = epoch ends only)')
    ap.add_argument('--resume', default='', help="ckpt.pt path, a directory to search for ckpt.pt, or 'auto' (<out>/ckpt.pt)")
    ap.add_argument('--dry-run', type=int, default=0, help='train N steps, print it/s and projected times, then exit')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--limit', type=int, default=0, help='smoke test: use only N training spectra')
    ap.add_argument('--out', default='.')
    ap.add_argument('--log-every', type=int, default=100, help='print loss and it/s every N steps (0 = off)')
    train(ap.parse_args())
