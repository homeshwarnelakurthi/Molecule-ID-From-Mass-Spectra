"""PeakFormer spectrum -> Morgan-2048 fingerprint model trained with a candidate-contrastive retrieval loss.

Ablation of fp_model2.py (identical architecture / data pipeline / train-validation split / optimiser / schedule /
augmentation / number of steps).  The ONLY change is the loss:

    loss = BCE(z, fp_true) + w_ce * CE( softmax over [true, K same-mass negatives] of  score_c = fp_c . z )

score_c = sum_j fp_c[j] * z[j] with z = the model's logits.  This is exactly the fingerprint log-likelihood used at
inference (fp_features.py fp_ll = sum_j fp_j log p_j + (1-fp_j) log(1-p_j) = fp . z - sum_j softplus(z_j); the second
term is the same for every candidate and cancels in the softmax), so the retrieval loss optimises the ranking score
that the pipeline already uses.  Negatives: K structures of the TRAINING structure set (validation structures never
enter the negative pool) whose neutral formula mass is within +-ppm of the true structure's (at least +-K mass-sorted
neighbours when the window is sparser), sampled afresh each step on the GPU.  Negatives with a fingerprint identical to
the true one are masked.  Same recipe as the public FPNet (CE over true + hard negatives, weight 1, plus BCE weight 1),
without its element-count head (our architecture is kept unchanged).

Outputs (in --out): fpnet3_ret.pt (best validation retrieval top-1 among [true + 63 negatives]), fpnet3_ret_last.pt,
fpnet3_ret_tani.pt (best validation Tanimoto), ckpt.pt (resume).  Same {'cfg','sd'} format -> load_model2 works.

Train:  python -I fp_model3.py train --tag holdout --seed 0 --epochs 30 --dim 384 --layers 6 --bs 512 --cap 8 --out DIR
"""
import argparse
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as Fn

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import WORK  # noqa: E402
from fp_model2 import (NBITS, PeakFormer, build_arrays, struct_fps, run_model, _save_atomic, _resolve_resume,  # noqa: E402
                       evaluate, load_model2, predict_spectra)  # noqa: F401


class NegSampler:
    """Same-mass negative sampler over a pool of structure ids, entirely on the GPU."""

    def __init__(self, pool_ids, smass, ppm, K, dev):
        m = smass[pool_ids]
        o = np.argsort(m, kind='stable')
        self.ids = torch.from_numpy(pool_ids[o].astype(np.int64)).to(dev)
        self.m = torch.from_numpy(m[o].astype(np.float64)).to(dev)
        self.sm = torch.from_numpy(smass.astype(np.float64)).to(dev)
        self.ppm, self.K, self.n = ppm, K, len(o)

    def __call__(self, true_sid, gen):
        K = self.K
        m = self.sm[true_sid]
        tol = m * (self.ppm * 1e-6)
        lo = torch.searchsorted(self.m, m - tol)
        hi = torch.searchsorted(self.m, m + tol, right=True)
        c = torch.searchsorted(self.m, m)
        sparse = (hi - lo) < 2 * K                       # too few isomers in the ppm window -> nearest-in-mass neighbours
        lo = torch.where(sparse, (c - K).clamp(min=0), lo)
        hi = torch.where(sparse, (c + K).clamp(max=self.n), hi)
        w = (hi - lo).clamp(min=1)
        u = torch.rand(len(true_sid), K, device=true_sid.device, generator=gen)
        idx = lo.unsqueeze(1) + (u * w.unsqueeze(1)).long().clamp(max=self.n)
        return self.ids[idx.clamp(max=self.n - 1)]


def retr_scores(z, FP, true_sid, neg):
    """z [B, NBITS] logits (float32); returns scores [B, 1+K] (true first) with invalid negatives = -inf."""
    cand = torch.cat([true_sid.unsqueeze(1), neg], 1)
    Fc = FP[cand]                                                   # [B, 1+K, NBITS] uint8
    sc = torch.einsum('bkn,bn->bk', Fc.float(), z)
    bad = (cand == true_sid.unsqueeze(1)) | (Fc == Fc[:, :1]).all(-1)
    bad[:, 0] = False
    return sc.masked_fill(bad, float('-inf'))


@torch.no_grad()
def val_retrieval(model, G, FP, sid_t, va_idx, sampler, dev, n=4000, seed=123):
    """Validation retrieval proxy: rank of the true structure among K same-mass structures of the FULL library."""
    model.eval()
    gen = torch.Generator(device=dev); gen.manual_seed(seed)
    vi = torch.from_numpy(va_idx[:n]).to(dev)
    ranks, ces = [], []
    with torch.autocast(device_type='cuda', dtype=torch.float16, enabled=dev == 'cuda'):
        for b0 in range(0, len(vi), 1024):
            bi = vi[b0:b0 + 1024]
            z = run_model(model, {k: v[bi] for k, v in G.items()}).float()
            s = sid_t[bi]
            sc = retr_scores(z, FP, s, sampler(s, gen))
            ranks.append(1 + (sc[:, 1:] > sc[:, :1]).sum(1))
            ces.append(Fn.cross_entropy(sc, torch.zeros(len(s), dtype=torch.long, device=dev), reduction='none'))
    r = torch.cat(ranks).float(); ce = torch.cat(ces)
    model.train()
    return (r == 1).float().mean().item(), (1 / r).mean().item(), ce.mean().item()


def train(a):
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    if dev == 'cuda':
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
    torch.manual_seed(a.seed); rng = np.random.default_rng(a.seed)
    t0 = time.time()
    deadline = t0 + a.max_hours * 3600 - a.reserve_min * 60
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    X, sid = build_arrays(a.tag)
    fps, okrate = struct_fps(a.tag)
    print(f'{len(sid)} spectra, {len(np.unique(sid))} structures, fp ok {okrate:.4f} ({time.time() - t0:.0f}s)', flush=True)
    G = {k: torch.from_numpy(np.require(v, requirements="W")).to(dev) for k, v in X.items()}
    FP = torch.from_numpy(np.unpackbits(fps, axis=1)).to(dev)   # [S, 2048] uint8
    sid_t = torch.from_numpy(sid).to(dev)
    # --- split: IDENTICAL rng call sequence to fp_model2.train (same seed -> same validation structures / rows)
    us = np.unique(sid)
    val_s = rng.choice(us, size=min(3000, len(us) // 5), replace=False)
    is_val = np.isin(sid, val_s)
    va_idx = rng.choice(np.where(is_val)[0], size=min(20000, is_val.sum()), replace=False)
    tr = pd.DataFrame({'i': np.where(~is_val)[0], 's': sid[~is_val]})
    if a.limit:
        tr = tr.sample(n=min(a.limit, len(tr)), random_state=0)
        va_idx = va_idx[:2000]
    # --- negative pools.  train: TRAINING structures only (val structures are never pushed down).  val: whole library.
    st = pd.read_parquet(WORK / a.tag / 'structs.parquet', columns=['struct_id', 'M_formula'])
    smass = np.full(int(st.struct_id.max()) + 1, np.nan)
    smass[st.struct_id.to_numpy()] = st.M_formula.to_numpy()
    ok_m = np.isfinite(smass)
    tr_structs = np.unique(tr.s.to_numpy()); tr_structs = tr_structs[ok_m[tr_structs]]
    all_structs = np.unique(sid); all_structs = all_structs[ok_m[all_structs]]
    smass = np.nan_to_num(smass, nan=0.0)
    samp_tr = NegSampler(tr_structs, smass, a.ppm, a.K, dev)
    samp_va = NegSampler(all_structs, smass, a.ppm, a.K, dev)
    gen = torch.Generator(device=dev); gen.manual_seed(a.seed + 1000)   # separate stream: global torch RNG untouched
    print(f'negatives: K={a.K} ppm={a.ppm} train pool {len(tr_structs)} structs, val pool {len(all_structs)}; '
          f'w_ce={a.w_ce}', flush=True)

    ck_path = _resolve_resume(a.resume, out)
    ck = torch.load(ck_path, map_location=dev, weights_only=False) if ck_path else None
    if ck is not None:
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

    step, pos, n_pass, best, best_r, perm = 0, 0, 0, -1.0, -1.0, None
    if ck is not None:
        model.load_state_dict(ck['sd']); opt.load_state_dict(ck['opt'])
        if ck.get('scaler') and dev == 'cuda':
            scaler.load_state_dict(ck['scaler'])
        step, pos, n_pass, best = ck['step'], ck['pos'], ck['n_pass'], ck['best']
        best_r = ck.get('best_r', -1.0)
        perm = ck['perm'].to(dev) if ck.get('perm') is not None else None
        rng.bit_generator.state = ck['np_rng']
        torch.set_rng_state(ck['torch_rng'])
        if dev == 'cuda' and ck.get('cuda_rng') is not None:
            torch.cuda.set_rng_state(ck['cuda_rng'])
        if ck.get('gen') is not None:
            gen.set_state(ck['gen'].cpu())
        print(f'resumed from {ck_path}: step {step}, pass {n_pass} pos {pos}, best {best:.4f}', flush=True)
        del ck

    def checkpoint(tag):
        ts = time.time()
        st_ = {'cfg': cfg, 'sd': model.state_dict(), 'opt': opt.state_dict(), 'scaler': scaler.state_dict(),
               'step': step, 'pos': pos, 'n_pass': n_pass, 'best': best, 'best_r': best_r, 'total': total,
               'perm': perm.cpu() if perm is not None else None, 'np_rng': rng.bit_generator.state,
               'torch_rng': torch.get_rng_state(), 'cuda_rng': torch.cuda.get_rng_state() if dev == 'cuda' else None,
               'gen': gen.get_state(), 'n_spectra': len(sid), 'args': vars(a)}
        _save_atomic(st_, out / 'ckpt.pt')
        print(f'   [ckpt {tag}] step {step} -> {out / "ckpt.pt"} ({time.time() - ts:.1f}s)', flush=True)
        return time.time()

    def end_epoch(tl, tbce, tce):
        nonlocal best, best_r
        vbce, tani, _ = evaluate(model, G, FP, sid_t, va_idx, dev)
        r1, mrr, vce = val_retrieval(model, G, FP, sid_t, va_idx, samp_va, dev)
        print(f'== epoch {step / ep_steps:.2f} (step {step}/{total}): train {tl:.4f} (bce {tbce:.4f} ce {tce:.4f}) '
              f'val BCE {vbce:.4f} Tanimoto {tani:.3f} | val retr top1/{a.K + 1} {r1:.3f} MRR {mrr:.3f} CE {vce:.3f} '
              f'({(time.time() - t0) / 60:.1f} min)', flush=True)
        state = {'cfg': cfg, 'sd': model.state_dict()}
        _save_atomic(state, out / 'fpnet3_ret_last.pt')
        if r1 > best_r:
            best_r = r1
            _save_atomic(state, out / 'fpnet3_ret.pt')
        if tani > best:
            best = tani
            _save_atomic(state, out / 'fpnet3_ret_tani.pt')

    model.train()
    first_logs = {1, 10, 50}
    acc = torch.zeros(3, device=dev); n_acc = 0
    ep = torch.zeros(3, device=dev); ep_n = 0
    t_log, s_log = time.time(), step
    t_ck = time.time()
    s_start = step
    t_meas, s_meas = None, None
    warm = min(20, max(a.dry_run // 4, 1))
    stop = None
    tgt = torch.zeros(a.bs, dtype=torch.long, device=dev)
    while step < total:
        if perm is None or pos >= len(perm):
            perm = new_pass(); pos = 0; n_pass += 1
        bi = perm[pos:pos + a.bs]; pos += a.bs
        lr = a.lr * min(1, (step + 1) / 1000) * 0.5 * (1 + math.cos(math.pi * min(step / total, 1)))
        for g in opt.param_groups:
            g['lr'] = lr
        b = {k: v[bi] for k, v in G.items()}
        if a.aug:
            keep = (torch.rand_like(b['it']) > 0.1).float()
            b['it'] = b['it'] * keep * (1 + 0.1 * torch.randn_like(b['it'])).clamp(min=0.5)
        s = sid_t[bi]
        y = FP[s].float()
        with torch.autocast(device_type='cuda', dtype=torch.float16, enabled=dev == 'cuda'):
            logit = run_model(model, b)
        z = logit.float()
        l_bce = Fn.binary_cross_entropy_with_logits(z, y)
        if a.w_ce > 0:
            sc = retr_scores(z, FP, s, samp_tr(s, gen))
            l_ce = Fn.cross_entropy(sc, tgt[:len(s)])
        else:
            l_ce = torch.zeros((), device=dev)
        loss = a.w_bce * l_bce + a.w_ce * l_ce
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt); nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt); scaler.update()
        v = torch.stack([loss.detach(), l_bce.detach(), l_ce.detach()])
        acc += v; ep += v; n_acc += 1; ep_n += 1; step += 1
        if a.dry_run and t_meas is None and step - s_start == warm:
            if dev == 'cuda':
                torch.cuda.synchronize()
            t_meas, s_meas = time.time(), step
        if (a.log_every and step % a.log_every == 0) or step - s_start in first_logs:
            r = (acc / max(n_acc, 1)).tolist(); acc.zero_(); n_acc = 0
            now = time.time(); sps = (step - s_log) / max(now - t_log, 1e-9); t_log, s_log = now, step
            left_ep = ep_steps - (step % ep_steps or ep_steps)
            print(f'step {step}/{total} ep {step / ep_steps:.2f} loss {r[0]:.4f} bce {r[1]:.4f} ce {r[2]:.4f} lr {lr:.2e} '
                  f'{sps:.2f} it/s epoch ETA {left_ep / sps / 60:.1f} min, run ETA {(total - step) / sps / 60:.0f} min '
                  f'({(now - t0) / 60:.1f} min elapsed)', flush=True)
        if a.dry_run and step - s_start >= a.dry_run:
            stop = 'dry'; break
        if step % ep_steps == 0 or step == total:
            r = (ep / max(ep_n, 1)).tolist()
            end_epoch(*r); ep.zero_(); ep_n = 0
            t_ck = checkpoint('epoch')
            t_log, s_log = time.time(), step
        elif a.ckpt_minutes and time.time() - t_ck > a.ckpt_minutes * 60:
            t_ck = checkpoint('periodic')
            t_log, s_log = time.time(), step
        if step < total and time.time() > deadline:
            stop = 'time'; break

    if stop == 'dry':
        if dev == 'cuda':
            torch.cuda.synchronize()
        sps = (step - s_meas) / (time.time() - t_meas)
        print(f'DRY RUN: {sps:.3f} it/s; {total} steps -> {total / sps / 3600:.2f} h', flush=True)
        return
    if stop == 'time':
        print(f'time guard: stopping at step {step} ({(time.time() - t0) / 3600:.2f} h)', flush=True)
        if ep_n:
            end_epoch(*(ep / ep_n).tolist())
        checkpoint('time-guard')
    print(f'best val Tanimoto {best:.4f}; best val retr top1 {best_r:.4f}', flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['train'])
    ap.add_argument('--tag', default='holdout')
    ap.add_argument('--epochs', type=int, default=30)
    ap.add_argument('--epoch-steps', type=int, default=0)
    ap.add_argument('--bs', type=int, default=512)
    ap.add_argument('--lr', type=float, default=5e-4)
    ap.add_argument('--dim', type=int, default=384)
    ap.add_argument('--layers', type=int, default=6)
    ap.add_argument('--cap', type=int, default=8)
    ap.add_argument('--aug', type=int, default=1)
    ap.add_argument('--K', type=int, default=63, help='hard negatives per spectrum')
    ap.add_argument('--ppm', type=float, default=10.0, help='negative mass window (+-ppm of the true formula mass)')
    ap.add_argument('--w-ce', type=float, default=1.0, help='retrieval CE weight (0 = pure BCE, reproduces fp_model2 loss)')
    ap.add_argument('--w-bce', type=float, default=1.0)
    ap.add_argument('--max-hours', type=float, default=7.5)
    ap.add_argument('--reserve-min', type=float, default=3.0)
    ap.add_argument('--ckpt-minutes', type=float, default=20.0)
    ap.add_argument('--resume', default='')
    ap.add_argument('--dry-run', type=int, default=0)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--out', default='.')
    ap.add_argument('--log-every', type=int, default=100)
    train(ap.parse_args())
