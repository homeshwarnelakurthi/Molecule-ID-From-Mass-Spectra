"""PeakFormer spectrum -> Morgan-2048 fingerprint training on TPU (PyTorch/XLA).

TPU variant of fp_model2.py (same architecture, data, loss and output format; fp_model2.py itself is untouched).
Weights are saved as {'cfg', 'sd'} with the exact PeakFormer state_dict keys, so fp_model2.load_model2() /
predict_spectra() load them on CPU unchanged.

What differs from the GPU trainer (all to keep XLA graphs static / avoid recompiles and host syncs):
  * PeakFormerTPU = PeakFormer with a plain attention forward (no nn.TransformerEncoder fast path / nested tensors);
    it reads the very same parameters (enc.layers.i.self_attn.in_proj_weight, ...), so the state_dict is identical.
  * Fixed shapes: every step is a full batch (the remainder of a data pass is dropped), the permutation lives on the
    host and only the [bs] index vector is sent to the device; validation runs in fixed 2048-row chunks.
  * Own AdamW (same maths as torch.optim.AdamW, weight decay on all params) with lr / bias corrections fed as a
    device tensor -> one compiled training graph for the whole run.
  * bf16 autocast (no GradScaler needed), no .item() inside the step (loss is read every --log-every steps).
  * --spmd 1: data parallel over all TPU chips with torch_xla SPMD (batch sharded on dim 0, params replicated);
    --bs is the GLOBAL batch.

Train:    python -I fp_model2_tpu.py train --tag holdout --epochs 30 --out /kaggle/working [--spmd 1]
Dry run:  python -I fp_model2_tpu.py train --tag holdout --dry-run 200 --out /tmp/x
          (times N steps after warm-up/compile, prints it/s, projections, #compiles, and a TPU-vs-CPU check:
           sinusoid features + predictions of the saved weights reloaded with fp_model2.load_model2 on CPU)
Resume:   <out>/ckpt_tpu.pt every --ckpt-minutes, at epoch ends and when the --max-hours guard fires;
          --resume <file|dir|auto>.
Outputs:  fpnet2_tpu_last.pt (every epoch), fpnet2_tpu.pt (best val Tanimoto) = {'cfg', 'sd'}.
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
from common import WORK  # noqa: E402
from fp_model2 import NBITS, PeakFormer, build_arrays, struct_fps, _save_atomic  # noqa: E402

os.environ.setdefault('PJRT_DEVICE', 'TPU')
CKPT = 'ckpt_tpu.pt'


class PeakFormerTPU(PeakFormer):
    """Same parameters / state_dict as PeakFormer; encoder computed with explicit attention (XLA friendly)."""

    @staticmethod
    def _attn(mha, x, bias, training):
        B, T, D = x.shape
        H = mha.num_heads; hd = D // H
        qkv = Fn.linear(x, mha.in_proj_weight, mha.in_proj_bias).view(B, T, 3, H, hd).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]                                  # [B, H, T, hd]
        s = torch.matmul(q * hd ** -0.5, k.transpose(-1, -2))            # [B, H, T, T]
        p = torch.softmax(s.float() + bias, -1)
        p = Fn.dropout(p, mha.dropout, training).to(v.dtype)
        o = torch.matmul(p, v).transpose(1, 2).reshape(B, T, D)
        return mha.out_proj(o)

    def forward(self, mz, it, prec, M, add, mode, ce):
        mask = it > 0
        loss = (prec.unsqueeze(1) - mz).clamp(min=0)
        x = self.peak(torch.cat([self.sin(mz), self.sin(loss), it.unsqueeze(-1)], -1))
        meta = (self.prec(self.sin(M)) + self.adduct(add) + self.mode(mode) + self.ce(ce)).unsqueeze(1)
        B = mz.shape[0]
        x = torch.cat([self.cls.expand(B, -1, -1) + meta, x], 1)
        pad = torch.cat([torch.zeros(B, 1, dtype=torch.bool, device=mz.device), ~mask], 1)
        bias = (pad.float() * -1e9)[:, None, None, :]                    # additive key-padding mask (CLS never padded)
        for L in self.enc.layers:                                         # norm_first TransformerEncoderLayer maths
            x = x + L.dropout1(self._attn(L.self_attn, L.norm1(x), bias, self.training))
            x = x + L.dropout2(L.linear2(L.dropout(L.activation(L.linear1(L.norm2(x))))))
        return self.head(x[:, 0])


def run_model(model, b):
    return model(b['mz'], b['it'], b['prec'], b['M'], b['add'], b['mode'], b['ce'])


class AdamWX:
    """torch.optim.AdamW maths (decoupled wd on every param); hyper-params come in as one device tensor."""

    def __init__(self, params, wd=0.01, b1=0.9, b2=0.999, eps=1e-8):
        self.params = [p for p in params if p.requires_grad]
        self.wd, self.b1, self.b2, self.eps = wd, b1, b2, eps
        self.m = [torch.zeros_like(p) for p in self.params]
        self.v = [torch.zeros_like(p) for p in self.params]

    @torch.no_grad()
    def step(self, hp):                       # hp = [lr, 1 - b1^t, 1 - b2^t] on device
        lr, bc1, bc2 = hp[0], hp[1], hp[2]
        for p, m, v in zip(self.params, self.m, self.v):
            g = p.grad
            p.mul_(1 - lr * self.wd)
            m.mul_(self.b1).add_(g, alpha=1 - self.b1)
            v.mul_(self.b2).addcmul_(g, g, value=1 - self.b2)
            p.sub_(lr * (m / bc1) / ((v / bc2).sqrt() + self.eps))

    def state_dict(self):
        return {'m': [t.detach().cpu() for t in self.m], 'v': [t.detach().cpu() for t in self.v]}

    def load_state_dict(self, st, dev):
        for t, s in zip(self.m, st['m']):
            t.copy_(s.to(dev))
        for t, s in zip(self.v, st['v']):
            t.copy_(s.to(dev))


def _resolve_resume(r, out):
    if not r:
        return None
    if r == 'auto':
        p = Path(out) / CKPT
        return p if p.exists() else None
    p = Path(r)
    if p.is_dir():
        hits = sorted(p.rglob(CKPT), key=lambda q: len(str(q)))
        if not hits:
            raise FileNotFoundError(f'no {CKPT} under {p}')
        p = hits[0]
    if not p.exists():
        raise FileNotFoundError(p)
    return p


def load_data(tag, cache):
    """build_arrays + struct_fps, optionally cached as one .npz (struct_fps = ~1 min of RDKit)."""
    cp = WORK / tag / 'tpu_arrays.npz'
    if cache and cp.exists():
        z = np.load(cp)
        X = {k: z[k] for k in ['mz', 'it', 'M', 'prec', 'add', 'mode', 'ce']}
        return X, z['sid'], z['fps'], float(z['okrate'])
    X, sid = build_arrays(tag)
    fps, okrate = struct_fps(tag)
    if cache:
        np.savez(cp, sid=sid, fps=fps, okrate=okrate, **X)
    return X, sid, fps, okrate


def train(a):
    import torch_xla
    import torch_xla.core.xla_model as xm
    import torch_xla.debug.metrics as met
    sync = getattr(torch_xla, 'sync', None) or xm.mark_step
    mesh = xs = None
    if a.spmd:
        import torch_xla.runtime as xr
        import torch_xla.distributed.spmd as xs
        xr.use_spmd()
        n_dev = xr.global_runtime_device_count()
        mesh = xs.Mesh(np.arange(n_dev), (n_dev,), ('data',))
        assert a.bs % n_dev == 0, f'--bs {a.bs} must be divisible by {n_dev} devices'
    dev = torch_xla.device() if hasattr(torch_xla, 'device') else xm.xla_device()
    try:
        import torch_xla.runtime as xr
        ndev, hw = xr.global_runtime_device_count(), xr.device_type()
    except Exception as e:
        ndev, hw = -1, repr(e)
    print(f'torch {torch.__version__} torch_xla {torch_xla.__version__} device {dev} '
          f'hw {hw} devices {ndev} spmd {a.spmd}', flush=True)

    def shard(t):
        if a.spmd:
            xs.mark_sharding(t, mesh, ('data',) + (None,) * (t.dim() - 1))
        return t

    use_ac = bool(a.bf16)
    torch.manual_seed(a.seed); rng = np.random.default_rng(a.seed); xm.set_rng_state(a.seed)
    t0 = time.time()
    deadline = t0 + a.max_hours * 3600 - a.reserve_min * 60
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    X, sid, fps, okrate = load_data(a.tag, a.cache)
    print(f'{len(sid)} spectra, {len(np.unique(sid))} structures, fp ok {okrate:.4f} ({time.time() - t0:.0f}s)', flush=True)
    G = {k: torch.from_numpy(np.require(v, requirements='W')).to(dev) for k, v in X.items()}
    FP = torch.from_numpy(np.unpackbits(fps, axis=1)).to(dev)            # [S, 2048] uint8
    sid_t = torch.from_numpy(sid).to(dev)
    us = np.unique(sid)
    val_s = rng.choice(us, size=min(3000, len(us) // 5), replace=False)
    is_val = np.isin(sid, val_s)
    va_idx = rng.choice(np.where(is_val)[0], size=min(20000, is_val.sum()), replace=False)
    tr = pd.DataFrame({'i': np.where(~is_val)[0], 's': sid[~is_val]})
    if a.limit:
        tr = tr.sample(n=min(a.limit, len(tr)), random_state=0)
        va_idx = va_idx[:2000]
    sync()

    ck_path = _resolve_resume(a.resume, out)
    ck = torch.load(ck_path, map_location='cpu', weights_only=False) if ck_path else None
    if ck is not None:
        a.dim, a.layers = ck['cfg']['d'], ck['cfg']['layers']
    model = PeakFormerTPU(d=a.dim, layers=a.layers)
    cfg = dict(d=a.dim, layers=a.layers)
    if ck is not None:
        model.load_state_dict(ck['sd'])
    model = model.to(dev)
    print('params', sum(p.numel() for p in model.parameters()) / 1e6, 'M', flush=True)
    opt = AdamWX(model.parameters(), wd=0.01)
    pass_n = int(min(len(tr), tr.groupby('s').size().clip(upper=a.cap).sum()))
    steps_pass = max(pass_n // a.bs, 1)                                   # full batches only (static shapes)
    ep_steps = a.epoch_steps or steps_pass
    total = ep_steps * a.epochs
    print(f'data pass: {pass_n} samples = {steps_pass} full steps @ bs {a.bs}; epoch = {ep_steps} steps; '
          f'{a.epochs} epochs = {total} steps = {total * a.bs / max(pass_n, 1):.2f} passes', flush=True)

    def new_pass():
        idx = tr.sample(frac=1, random_state=int(rng.integers(1e9))).groupby('s').head(a.cap).i.to_numpy()
        return rng.permutation(idx).astype(np.int32)

    step, pos, n_pass, best, perm = 0, 0, 0, -1.0, None
    if ck is not None:
        opt.load_state_dict(ck['opt'], dev)
        step, pos, n_pass, best = ck['step'], ck['pos'], ck['n_pass'], ck['best']
        perm = ck['perm']
        rng.bit_generator.state = ck['np_rng']
        torch.set_rng_state(ck['torch_rng'])
        if ck.get('xla_rng') is not None:
            xm.set_rng_state(int(ck['xla_rng']))
        if ck.get('n_spectra') not in (None, len(sid)):
            print(f'WARNING: checkpoint was trained on {ck["n_spectra"]} spectra, data now has {len(sid)}', flush=True)
        if ck.get('total') != total:
            print(f'NOTE: schedule total {ck.get("total")} -> {total} steps (cosine LR re-stretched)', flush=True)
        print(f'resumed from {ck_path}: step {step} (epoch {step / ep_steps:.2f}), pass {n_pass} pos {pos}, '
              f'best {best:.4f}', flush=True)
        del ck
    sync()

    def cpu_sd():
        return {k: v.detach().cpu() for k, v in model.state_dict().items()}

    @torch.no_grad()
    def predict_idx(idx, chunk=2048):
        """sigmoid outputs for rows idx (numpy), fixed-size chunks -> at most one eval graph."""
        model.eval(); P = []
        for b0 in range(0, len(idx), chunk):
            bi = idx[b0:b0 + chunk]; n = len(bi)
            if n < chunk:
                bi = np.concatenate([bi, np.full(chunk - n, bi[0], bi.dtype)])
            bt = shard(torch.from_numpy(bi.astype(np.int32)).to(dev))
            b = {k: shard(v[bt]) for k, v in G.items()}
            with torch.autocast('xla', dtype=torch.bfloat16, enabled=use_ac):
                p = torch.sigmoid(run_model(model, b).float())
            sync()
            P.append(p.cpu()[:n])
        model.train()
        return torch.cat(P)

    def evaluate():
        P = predict_idx(va_idx)
        Y = torch.from_numpy(np.unpackbits(fps[sid[va_idx]], axis=1)).float()
        vbce = Fn.binary_cross_entropy(P.clamp(1e-6, 1 - 1e-6), Y).item()
        pb = (P > 0.5).float()
        tani = ((pb * Y).sum(1) / ((pb + Y) > 0).float().sum(1).clamp(min=1)).mean().item()
        top1 = float('nan')
        if len(Y) >= 2000:
            lp, lq = torch.log(P[:2000].clamp(1e-4, 1 - 1e-4)), torch.log1p(-P[:2000].clamp(1e-4, 1 - 1e-4))
            ll = lp @ Y[:2000].T + lq @ (1 - Y[:2000]).T
            top1 = (ll.argmax(1) == torch.arange(2000)).float().mean().item()
        return vbce, tani, top1

    def checkpoint(tag):
        ts = time.time()
        st = {'cfg': cfg, 'sd': cpu_sd(), 'opt': opt.state_dict(),
              'step': step, 'pos': pos, 'n_pass': n_pass, 'best': best, 'total': total,
              'perm': perm, 'np_rng': rng.bit_generator.state, 'torch_rng': torch.get_rng_state(),
              'xla_rng': xm.get_rng_state(), 'n_spectra': len(sid), 'args': vars(a)}
        _save_atomic(st, out / CKPT)
        print(f'   [ckpt {tag}] step {step} -> {out / CKPT} ({time.time() - ts:.1f}s)', flush=True)
        return time.time()

    def end_epoch(train_loss):
        nonlocal best
        vbce, tani, top1 = evaluate()
        print(f'== epoch {step / ep_steps:.2f} (step {step}/{total}): train {train_loss:.4f} val BCE {vbce:.4f} '
              f'Tanimoto {tani:.3f} retr@1/2000 {top1:.3f} ({(time.time() - t0) / 60:.1f} min)', flush=True)
        state = {'cfg': cfg, 'sd': cpu_sd()}
        _save_atomic(state, out / 'fpnet2_tpu_last.pt')
        if tani > best:
            best = tani
            _save_atomic(state, out / 'fpnet2_tpu.pt')

    def compiles():
        try:
            d = met.metric_data('CompileTime')
            return int(d[0]) if d else 0
        except Exception:
            return -1

    model.train()
    first_logs = {1, 10, 50}
    loss_acc = torch.zeros((), device=dev); n_acc = 0
    ep_loss = torch.zeros((), device=dev); ep_n = 0
    t_log, s_log = time.time(), step
    t_ck = time.time()
    s_start = step
    t_meas, s_meas, c_meas = None, None, None
    warm = min(20, max(a.dry_run // 4, 1))
    stop = None
    t_first = None
    while step < total:
        if perm is None or pos + a.bs > len(perm):
            perm = new_pass(); pos = 0; n_pass += 1
        bt = shard(torch.from_numpy(perm[pos:pos + a.bs]).to(dev)); pos += a.bs
        lr = a.lr * min(1, (step + 1) / 1000) * 0.5 * (1 + math.cos(math.pi * min(step / total, 1)))
        hp = torch.tensor([lr, 1 - opt.b1 ** (step + 1), 1 - opt.b2 ** (step + 1)], dtype=torch.float32).to(dev)
        b = {k: shard(v[bt]) for k, v in G.items()}
        if a.aug:
            keep = (torch.rand_like(b['it']) > 0.1).float()
            b['it'] = b['it'] * keep * (1 + 0.1 * torch.randn_like(b['it'])).clamp(min=0.5)
        y = shard(FP[sid_t[bt]].float())
        with torch.autocast('xla', dtype=torch.bfloat16, enabled=use_ac):
            logit = run_model(model, b)
        loss = Fn.binary_cross_entropy_with_logits(logit.float(), y)
        for p in opt.params:
            p.grad = None
        loss.backward()
        nn.utils.clip_grad_norm_(opt.params, 1.0)
        opt.step(hp)
        ld = loss.detach()
        loss_acc += ld; ep_loss += ld; n_acc += 1; ep_n += 1; step += 1
        sync()
        if t_first is None:
            xm.wait_device_ops(); t_first = time.time()
            print(f'first step done (graph compile + run) {t_first - t0:.0f}s after start; compiles {compiles()}',
                  flush=True)
        if a.dry_run and t_meas is None and step - s_start == warm:
            xm.wait_device_ops()
            t_meas, s_meas, c_meas = time.time(), step, compiles()
        if (a.log_every and step % a.log_every == 0) or step - s_start in first_logs:
            run_loss = loss_acc.item() / max(n_acc, 1); loss_acc.zero_(); n_acc = 0
            now = time.time(); sps = (step - s_log) / max(now - t_log, 1e-9); t_log, s_log = now, step
            left_ep = ep_steps - (step % ep_steps or ep_steps)
            print(f'step {step}/{total} ep {step / ep_steps:.2f} loss {run_loss:.4f} lr {lr:.2e} {sps:.2f} it/s '
                  f'epoch ETA {left_ep / sps / 60:.1f} min, run ETA {(total - step) / sps / 60:.0f} min '
                  f'({(now - t0) / 60:.1f} min elapsed, compiles {compiles()})', flush=True)
        if a.dry_run and step - s_start >= a.dry_run:
            stop = 'dry'; break
        if step % ep_steps == 0 or step == total:
            end_epoch(ep_loss.item() / max(ep_n, 1)); ep_loss.zero_(); ep_n = 0
            t_ck = checkpoint('epoch')
            t_log, s_log = time.time(), step
        elif a.ckpt_minutes and time.time() - t_ck > a.ckpt_minutes * 60:
            t_ck = checkpoint('periodic')
            t_log, s_log = time.time(), step
        if step < total and time.time() > deadline:
            stop = 'time'; break

    if stop == 'dry':
        xm.wait_device_ops()
        if s_meas is None or step == s_meas:
            t_meas, s_meas, c_meas = t0, s_start, 0
        n = step - s_meas
        sps = n / (time.time() - t_meas)
        c_after = compiles()
        tv = time.time(); vbce, tani, top1 = evaluate(); tv = time.time() - tv
        tv2 = time.time(); evaluate(); tv2 = time.time() - tv2                 # 2nd call: compiled
        tc = time.time(); checkpoint('dry'); tc = time.time() - tc
        h_tr = total / sps / 3600
        h_all = h_tr + (total / ep_steps) * (tv2 + tc) / 3600
        budget = a.max_hours * 3600 - a.reserve_min * 60
        print(f'DRY RUN: {sps:.3f} it/s ({1000 / sps:.0f} ms/step, {sps * a.bs:.0f} samples/s) over {n} steps; '
              f'compiles before timing {c_meas}, after {c_after} (should be equal: no recompiles in steady state)',
              flush=True)
        print(f'DRY RUN: validation {tv:.1f}s first (compile) / {tv2:.1f}s steady, checkpoint {tc:.1f}s; '
              f'val after {n + warm} steps: BCE {vbce:.4f} Tanimoto {tani:.3f}', flush=True)
        print(f'DRY RUN: data pass {steps_pass} steps = {steps_pass / sps / 60:.1f} min; epoch {ep_steps} steps = '
              f'{ep_steps / sps / 60:.1f} min', flush=True)
        print(f'DRY RUN: {a.epochs} epochs x {ep_steps} = {total} steps -> {h_tr:.2f} h training, '
              f'{h_all:.2f} h incl. val+ckpt; in the {a.max_hours} h budget fit {int(sps * budget)} steps '
              f'(= {sps * budget * a.bs / pass_n:.1f} data passes)', flush=True)
        # ---- portability check: TPU sinusoid features + predictions vs CPU PeakFormer via fp_model2.load_model2
        try:
            from fp_model2 import load_model2
            wpath = out / 'fpnet2_tpu_dry.pt'
            _save_atomic({'cfg': cfg, 'sd': cpu_sd()}, wpath)
            m_cpu = load_model2(wpath, 'cpu')
            idx = va_idx[:256]
            mz_np = X['mz'][idx]
            with torch.no_grad():
                f_tpu = model.sin(torch.from_numpy(mz_np).to(dev)); sync(); f_tpu = f_tpu.cpu()
                f_cpu = m_cpu.sin(torch.from_numpy(mz_np))
            dmax = (f_tpu - f_cpu).abs().amax(dim=(0, 1))                  # per feature
            h = dmax.shape[0] // 2
            print('CHECK sinus |TPU-CPU| max per wavelength band (sin part, 8 bands lo->hi wavelength): '
                  + ' '.join(f'{x:.2e}' for x in dmax[:h].view(8, -1).amax(1).tolist()), flush=True)
            P_tpu = predict_idx(idx)
            b_cpu = {k: torch.from_numpy(X[k][idx]) for k in X}
            with torch.no_grad():
                P_cpu = torch.sigmoid(m_cpu(b_cpu['mz'], b_cpu['it'], b_cpu['prec'], b_cpu['M'], b_cpu['add'],
                                            b_cpu['mode'], b_cpu['ce']))
            d = (P_tpu - P_cpu).abs()
            agree = ((P_tpu > 0.5) == (P_cpu > 0.5)).float().mean().item()
            print(f'CHECK load_model2 CPU vs TPU(bf16) probs: mean |d| {d.mean():.2e} max |d| {d.max():.2e} '
                  f'bit agreement {agree:.4f}', flush=True)
        except Exception as e:  # never fail the dry run on the diagnostic
            print(f'CHECK failed: {e!r}', flush=True)
        print(f'DRYRUN_RESULT d={a.dim} layers={a.layers} bs={a.bs} spmd={a.spmd} sps={sps:.4f} '
              f'steps_pass={steps_pass} pass_n={pass_n} val_s={tv2:.1f} ckpt_s={tc:.1f} hours_total={h_all:.2f} '
              f'load_s={t_meas - t0:.0f} compiles={c_after}', flush=True)
        return
    if stop == 'time':
        print(f'time guard: stopping at step {step} ({(time.time() - t0) / 3600:.2f} h)', flush=True)
        if ep_n:
            end_epoch(ep_loss.item() / ep_n)
        checkpoint('time-guard')
    print('best val Tanimoto', best, flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['train'])
    ap.add_argument('--tag', default='holdout')
    ap.add_argument('--epochs', type=int, default=30)
    ap.add_argument('--epoch-steps', type=int, default=0, help='virtual epoch length in steps (0 = one data pass)')
    ap.add_argument('--bs', type=int, default=512, help='global batch size')
    ap.add_argument('--lr', type=float, default=5e-4)
    ap.add_argument('--dim', type=int, default=384)
    ap.add_argument('--layers', type=int, default=6)
    ap.add_argument('--cap', type=int, default=8)
    ap.add_argument('--aug', type=int, default=1)
    ap.add_argument('--bf16', type=int, default=1, help='bf16 autocast on the TPU')
    ap.add_argument('--spmd', type=int, default=0, help='1 = data parallel over all chips (SPMD)')
    ap.add_argument('--cache', type=int, default=1, help='cache arrays + fingerprints as <work>/<tag>/tpu_arrays.npz')
    ap.add_argument('--max-hours', type=float, default=7.5)
    ap.add_argument('--reserve-min', type=float, default=3.0)
    ap.add_argument('--ckpt-minutes', type=float, default=20.0)
    ap.add_argument('--resume', default='', help=f"{CKPT} path, a directory to search, or 'auto' (<out>/{CKPT})")
    ap.add_argument('--dry-run', type=int, default=0)
    ap.add_argument('--seed', type=int, default=1, help='differs from the GPU run (seed 0)')
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--out', default='.')
    ap.add_argument('--log-every', type=int, default=100)
    train(ap.parse_args())
