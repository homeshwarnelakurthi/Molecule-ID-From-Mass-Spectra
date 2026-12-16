"""MolSet-FP (M2): one Morgan-2048 fingerprint from ALL spectra of a molecule (GPU).

Each spectrum is encoded by the fpnet2 PeakFormer (initialised from fpnet2.pt); an instrument-family embedding is added,
then 2 cross-spectrum attention layers mix the (up to 8) spectra of one structure and the mean is decoded by the fpnet2
head. Zero-initialised residual branches make the model at step 0 equal to "fpnet2 head on the mean spectrum embedding".
Extra heads: element counts (log1p, MSE) and an NP-pathway multi-label (SMARTS rules below, BCE).

Training data: the same holdout-excluded library as fpnet2 (build_library.py --tag holdout --exclude ...), the same
validation structures as fpnet2 seed 0 (identical first RNG call), so the fpnet2 init never saw them.
Each step: --bs structures; per structure a random subset of 1..8 of its spectra.
Augmentation: fpnet2's peak dropout + intensity jitter; for non-timsTOF spectra (p=0.5) the empty peak slots are filled
with random noise peaks at 1-3 % relative intensity (the library keeps peaks >= 1 %, so lower noise would be removed
anyway), then L2-renormalised; every spectrum gets a +-0.55 mDa mass jitter (electron-offset uncertainty).

Train:   python -I fp_molset.py train --tag holdout --init fpnet2.pt --out /kaggle/working
Dry run: python -I fp_molset.py train --tag holdout --init fpnet2.pt --dry-run 200 --out /tmp
Outputs: molset.pt (best val molecule Tanimoto) / molset_last.pt = {'cfg', 'sd'}; ckpt.pt (resume).
Inference: load_molset(path) / predict_molecule(model, rows)   rows = fp_model2-style tuples of one molecule.
"""
import argparse
import math
import os
import re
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
from fp_model2 import NBITS, MAXP, PeakFormer, build_arrays, pack_rows, to_t, _save_atomic, _resolve_resume  # noqa: E402

KMAX = 8
FAMILIES = ['timsTOF', 'orbitrap', 'tof', 'lowres', 'other']
ELEMENTS = ['C', 'H', 'N', 'O', 'S', 'P', 'F', 'Cl', 'Br', 'I']
PATHWAYS = ['flavonoid', 'terpenoid', 'alkaloid', 'phenylpropanoid', 'polyketide', 'glycoside', 'fatty_acid', 'peptide']
ELECTRON_JITTER = 0.00055

# ------------------------------------------------------------------ labels
_SMARTS = {
    'flav2': '[#8]1~[#6]2~[#6]~[#6]~[#6]~[#6]~[#6]~2~[#6]~[#6]~[#6]~1-[#6]1~[#6]~[#6]~[#6]~[#6]~[#6]~1',
    'flav3': '[#8]1~[#6]2~[#6]~[#6]~[#6]~[#6]~[#6]~2~[#6]~[#6](-[#6]2~[#6]~[#6]~[#6]~[#6]~[#6]~2)~[#6]~1',
    'sugar': '[#8;!R]-[C;R]1-[#8;R]-[C;R]-[C;R](-[#8])-[C;R](-[#8])-[C;R]-1',
    'furanose': '[#8;!R]-[C;R]1-[#8;R]-[C;R]-[C;R](-[#8])-[C;R]-1-[#8]',
    'ring_n': '[NX3;R;!$(N-[#6,#16]=[#8,#16,#7]);!$(N-a);!$(N-[#7,#8,#16])]',   # basic aliphatic ring amine
    'dipep': '[#7]-[#6;X4]-[#6](=[#8])-[#7]-[#6;X4]-[#6](=[#8])',
    'cinnamoyl': 'c-[#6;X3]=[#6;X3]-[#6;X3]=[#8]',
    'coumarin': '[#8]=[#6]1~[#6]~[#6]~[#6]2~[#6]~[#6]~[#6]~[#6]~[#6]~2~[#8]~1',
    'c6c3': 'c1ccccc1-[CH2,CH1]-[#6]-[#6]',
    'fa_chain': '[CH2][CH2][CH2][CH2][CH2][CH2][CH2]',
    'acid_ester': '[#6]-[#6](=[#8])-[#8]',
    'resorcinol': '[OX2H]-c1cc(-[OX2H])ccc1',
    'aryl_ketone': 'c-[#6](=[#8])-[#6]',
}


def _labels_chunk(smiles):
    from rdkit import Chem, RDLogger
    RDLogger.DisableLog('rdApp.*')
    pats = {k: Chem.MolFromSmarts(v) for k, v in _SMARTS.items()}
    out = np.zeros((len(smiles), len(PATHWAYS)), np.uint8)
    for i, s in enumerate(smiles):
        m = Chem.MolFromSmiles(s) if isinstance(s, str) else None
        if m is None:
            continue
        h = {k: m.HasSubstructMatch(p) for k, p in pats.items()}
        nC = sum(a.GetAtomicNum() == 6 for a in m.GetAtoms())
        nN = sum(a.GetAtomicNum() == 7 for a in m.GetAtoms())
        nO = sum(a.GetAtomicNum() == 8 for a in m.GetAtoms())
        nar = sum(a.GetIsAromatic() for a in m.GetAtoms())
        ri = m.GetRingInfo()
        big_lactone = any(len(r) >= 12 for r in ri.AtomRings()) and h['acid_ester']
        flav = h['flav2'] or h['flav3']
        pep = len(m.GetSubstructMatches(pats['dipep'])) >= 1
        out[i, 0] = flav
        out[i, 1] = (nN == 0 and ri.NumRings() >= 1 and nC >= 10 and min(nC % 5, 5 - nC % 5) <= 0
                     and nar <= 0.3 * m.GetNumAtoms() and nO <= 0.5 * nC)
        out[i, 2] = h['ring_n'] and not pep
        out[i, 3] = (h['cinnamoyl'] or h['coumarin'] or h['c6c3']) and not flav
        out[i, 4] = (big_lactone or (h['resorcinol'] and h['aryl_ketone'])) and not flav
        out[i, 5] = h['sugar'] or h['furanose']
        out[i, 6] = h['fa_chain'] and h['acid_ester'] and nN == 0
        out[i, 7] = pep
    return out


_FORM = re.compile(r'([A-Z][a-z]?)(\d*)')


def element_counts(formulas):
    out = np.zeros((len(formulas), len(ELEMENTS)), np.float32)
    idx = {e: i for i, e in enumerate(ELEMENTS)}
    for r, f in enumerate(formulas):
        if not isinstance(f, str):
            continue
        for el, n in _FORM.findall(f.split('+')[0].split('-')[0] if f and f[-1] in '+-' else f):
            if el in idx:
                out[r, idx[el]] += int(n) if n else 1
    return np.log1p(out)


def struct_tables(tag, sids, workers=None):
    """Morgan-2048 (packed), log1p element counts and pathway labels for the given struct ids (rows indexed by id)."""
    from build_candidates import fp_chunk
    st = pd.read_parquet(WORK / tag / 'structs.parquet', columns=['struct_id', 'smiles', 'formula'])
    S = int(st.struct_id.max()) + 1
    st = st[st.struct_id.isin(set(np.asarray(sids).tolist()))]
    ids = st.struct_id.to_numpy()
    el = np.zeros((S, len(ELEMENTS)), np.float32); pw = np.zeros((S, len(PATHWAYS)), np.uint8)
    fp = np.zeros((S, NBITS // 8), np.uint8)
    el[ids] = element_counts(st.formula.tolist())
    sm = st.smiles.tolist()
    chunks = [sm[i:i + 5000] for i in range(0, len(sm), 5000)]
    workers = workers or os.cpu_count() or 1
    if workers > 1 and len(chunks) > 1:
        from multiprocessing import get_context
        with get_context('spawn').Pool(workers) as pool:
            parts = pool.map(_labels_chunk, chunks)
            fparts = pool.map(fp_chunk, chunks)
    else:
        parts = [_labels_chunk(c) for c in chunks]
        fparts = [fp_chunk(c) for c in chunks]
    if parts:
        pw[ids] = np.concatenate(parts)
        f, ok = np.concatenate([x[0] for x in fparts]), np.concatenate([x[1] for x in fparts])
        fp[ids[ok]] = f[ok]
        okrate = ok.mean()
    else:
        okrate = float('nan')
    return fp, el, pw, okrate


# ------------------------------------------------------------------ model
class MolSet(nn.Module):
    def __init__(self, d=384, layers=6, set_layers=2, heads=8, drop=0.1):
        super().__init__()
        self.enc = PeakFormer(d=d, layers=layers, heads=heads, drop=drop)
        self.fam = nn.Embedding(len(FAMILIES), d)
        nn.init.zeros_(self.fam.weight)
        lay = nn.TransformerEncoderLayer(d, heads, 4 * d, drop, activation='gelu', batch_first=True, norm_first=True)
        self.mix = nn.TransformerEncoder(lay, set_layers, enable_nested_tensor=False)
        for L in self.mix.layers:                      # residual branches start at 0 -> identity at init
            nn.init.zeros_(L.self_attn.out_proj.weight); nn.init.zeros_(L.self_attn.out_proj.bias)
            nn.init.zeros_(L.linear2.weight); nn.init.zeros_(L.linear2.bias)
        self.el_head = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, len(ELEMENTS)))
        self.pw_head = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, len(PATHWAYS)))

    def encode(self, mz, it, prec, M, add, mode, ce):
        e = self.enc
        mask = it > 0
        loss = (prec.unsqueeze(1) - mz).clamp(min=0)
        x = e.peak(torch.cat([e.sin(mz), e.sin(loss), it.unsqueeze(-1)], -1))
        meta = (e.prec(e.sin(M)) + e.adduct(add) + e.mode(mode) + e.ce(ce)).unsqueeze(1)
        B = mz.shape[0]
        x = torch.cat([e.cls.expand(B, -1, -1) + meta, x], 1)
        pad = torch.cat([torch.zeros(B, 1, dtype=torch.bool, device=mz.device), ~mask], 1)
        return e.enc(x, src_key_padding_mask=pad)[:, 0]

    def forward(self, b, slot_valid):
        """b: flat spectra of the valid slots (fp_model2 batch dict + 'fam'); slot_valid: [B, KMAX] bool."""
        h = self.encode(b['mz'], b['it'], b['prec'], b['M'], b['add'], b['mode'], b['ce']) + self.fam(b['fam'])
        B = slot_valid.shape[0]
        H = h.new_zeros(B, KMAX, h.shape[-1])
        H[slot_valid] = h
        H = self.mix(H, src_key_padding_mask=~slot_valid)
        w = slot_valid.unsqueeze(-1).to(H.dtype)
        z = (H * w).sum(1) / w.sum(1).clamp(min=1)
        return self.enc.head(z), self.el_head(z), self.pw_head(z)


def gather(G, idx):
    return {k: v[idx] for k, v in G.items()}


# ------------------------------------------------------------------ training
def train(a):
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    if dev == 'cuda':
        torch.backends.cudnn.benchmark = True
    torch.manual_seed(a.seed); rng = np.random.default_rng(a.seed)
    t0 = time.time()
    deadline = t0 + a.max_hours * 3600 - a.reserve_min * 60
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    X, sid = build_arrays(a.tag)
    fam_name = pd.read_parquet(WORK / a.tag / 'lib_meta.parquet', columns=['family']).family.to_numpy()
    X['fam'] = np.array([FAMILIES.index(f) if f in FAMILIES else 4 for f in fam_name], np.int64)
    us = np.unique(sid)
    val_s = rng.choice(us, size=min(3000, len(us) // 5), replace=False)   # == fpnet2 seed-0 val structures
    if a.limit:                                    # smoke test: a few structures only (val set kept small)
        keep_s = np.concatenate([val_s[:200], rng.choice(np.setdiff1d(us, val_s), size=min(a.limit, len(us)), replace=False)])
        m = np.isin(sid, keep_s)
        X = {k: v[m] for k, v in X.items()}; sid = sid[m]; val_s = val_s[:200]
    fps, EL, PW, okrate = struct_tables(a.tag, np.unique(sid), workers=a.workers)
    print(f'{len(sid)} spectra, {len(np.unique(sid))} structures, fp ok {okrate:.4f}, pathway prevalence '
          + ' '.join(f'{p}={PW[np.unique(sid)][:, i].mean():.3f}' for i, p in enumerate(PATHWAYS))
          + f' ({time.time() - t0:.0f}s)', flush=True)

    G = {k: torch.from_numpy(np.require(v, requirements='W')).to(dev) for k, v in X.items()}
    FP = torch.from_numpy(np.unpackbits(fps, axis=1)).to(dev)
    ELt = torch.from_numpy(EL).to(dev); PWt = torch.from_numpy(PW.astype(np.float32)).to(dev)
    tims = (G['fam'] == 0)

    # structures -> CSR of spectrum indices
    order0 = np.argsort(sid, kind='stable')
    s_sorted = sid[order0]
    uniq, first, counts = np.unique(s_sorted, return_index=True, return_counts=True)
    S_off = torch.from_numpy(first).to(dev); S_cnt = torch.from_numpy(counts).to(dev)
    S_sid = torch.from_numpy(uniq).to(dev)
    is_val_s = np.isin(uniq, val_s)
    tr_u = np.where(~is_val_s)[0]; va_u = np.where(is_val_s)[0]
    print(f'train structures {len(tr_u)}, val structures {len(va_u)}', flush=True)

    def shuffled_order():
        r = rng.random(len(sid))
        return torch.from_numpy(order0[np.lexsort((r[order0], s_sorted))]).to(dev)

    ORD = shuffled_order()
    ORD0 = torch.from_numpy(order0).to(dev)        # fixed order for validation

    ck_path = _resolve_resume(a.resume, out)
    ck = torch.load(ck_path, map_location=dev, weights_only=False) if ck_path else None
    init = torch.load(a.init, map_location='cpu', weights_only=False) if (a.init and ck is None) else None
    d, L = (ck['cfg']['d'], ck['cfg']['layers']) if ck is not None else \
        ((init['cfg']['d'], init['cfg']['layers']) if init is not None else (a.dim, a.layers))
    model = MolSet(d=d, layers=L, set_layers=a.set_layers).to(dev)
    cfg = dict(d=d, layers=L, set_layers=a.set_layers)
    if init is not None:
        model.enc.load_state_dict(init['sd'])
        print(f'encoder + fingerprint head initialised from {a.init}', flush=True)
    base = None
    if init is not None:                           # frozen copy of the init for the step-0 comparison
        base = PeakFormer(**init['cfg']).to(dev); base.load_state_dict(init['sd']); base.eval()
    print('params', sum(p.numel() for p in model.parameters()) / 1e6, 'M', f'device {dev}', flush=True)
    new_p = [p for n, p in model.named_parameters() if not n.startswith('enc.')]
    old_p = [p for n, p in model.named_parameters() if n.startswith('enc.')]
    opt = torch.optim.AdamW([{'params': old_p, 'lr_mult': 1.0}, {'params': new_p, 'lr_mult': a.new_lr_mult}],
                            lr=a.lr, weight_decay=0.01)
    scaler = torch.amp.GradScaler(enabled=dev == 'cuda')
    steps_ep = math.ceil(len(tr_u) / a.bs)
    total = steps_ep * a.epochs
    print(f'epoch = {len(tr_u)} structures = {steps_ep} steps @ bs {a.bs}; {a.epochs} epochs = {total} steps', flush=True)

    def make_batch(su, train_mode=True, k_fixed=None):
        """su: [B] indices into uniq -> (flat batch dict, slot_valid [B,KMAX], struct ids [B])."""
        n = S_cnt[su]
        if k_fixed is None:
            k = 1 + (torch.rand(len(su), device=dev) * n.clamp(max=KMAX)).long()
        else:
            k = n.clamp(max=k_fixed)
        r0 = (torch.rand(len(su), device=dev) * n).long() if train_mode else torch.zeros_like(n)
        j = torch.arange(KMAX, device=dev)
        valid = j[None, :] < k[:, None]
        pos = S_off[su][:, None] + (r0[:, None] + j[None, :]) % n[:, None]
        idx = (ORD if train_mode else ORD0)[pos[valid]]
        b = gather(G, idx)
        if train_mode and a.aug:
            keep = (torch.rand_like(b['it']) > 0.1).float()
            b['it'] = b['it'] * keep * (1 + 0.1 * torch.randn_like(b['it'])).clamp(min=0.5)
            # timsTOF-like noise in empty slots of non-timsTOF spectra
            noisy = (~tims[idx]) & (torch.rand(len(idx), device=dev) < 0.5)
            empty = (b['it'] == 0) & noisy[:, None]
            frac = torch.rand(len(idx), 1, device=dev)
            add = empty & (torch.rand_like(b['it']) < frac)
            hi = (b['prec'] - 0.5).clamp(min=31.0)[:, None]
            nmz = 30.0 + torch.rand_like(b['mz']) * (hi - 30.0)
            nit = b['it'].amax(1, keepdim=True) * torch.sqrt(0.01 + 0.02 * torch.rand_like(b['it']))
            b['mz'] = torch.where(add, nmz, b['mz']); b['it'] = torch.where(add, nit, b['it'])
            b['it'] = b['it'] / b['it'].norm(dim=1, keepdim=True).clamp(min=1e-12)
            # +-0.55 mDa mass jitter per spectrum
            sh = (torch.rand(len(idx), device=dev) * 2 - 1) * ELECTRON_JITTER
            b['mz'] = torch.where(b['it'] > 0, b['mz'] + sh[:, None], b['mz'])
            b['prec'] = b['prec'] + sh; b['M'] = b['M'] + sh
        return b, valid, S_sid[su]

    @torch.no_grad()
    def evaluate():
        model.eval()
        res = {}
        for name, kf in (('all', KMAX), ('one', 1)):
            P, Y = [], []
            for b0 in range(0, len(va_u), 256):
                su = torch.from_numpy(va_u[b0:b0 + 256]).to(dev)
                b, valid, s = make_batch(su, train_mode=False, k_fixed=kf)
                with torch.autocast(device_type='cuda', dtype=torch.float16, enabled=dev == 'cuda'):
                    lg, _, _ = model(b, valid)
                P.append(torch.sigmoid(lg.float())); Y.append(FP[s].float())
            res[name] = _metrics(torch.cat(P), torch.cat(Y), dev)
        model.train()
        return res

    @torch.no_grad()
    def evaluate_base():
        """fpnet2 init: mean of per-spectrum probabilities over the same <= 8 spectra (and 1 spectrum)."""
        res = {}
        for name, kf in (('all', KMAX), ('one', 1)):
            P, Y = [], []
            for b0 in range(0, len(va_u), 256):
                su = torch.from_numpy(va_u[b0:b0 + 256]).to(dev)
                b, valid, s = make_batch(su, train_mode=False, k_fixed=kf)
                with torch.autocast(device_type='cuda', dtype=torch.float16, enabled=dev == 'cuda'):
                    p = torch.sigmoid(base(b['mz'], b['it'], b['prec'], b['M'], b['add'], b['mode'], b['ce']).float())
                Pm = p.new_zeros(valid.shape[0], KMAX, p.shape[-1]); Pm[valid] = p
                P.append(Pm.sum(1) / valid.sum(1, keepdim=True).clamp(min=1)); Y.append(FP[s].float())
            res[name] = _metrics(torch.cat(P), torch.cat(Y), dev)
        return res

    step, ep_pos, n_ep, best, perm = 0, 0, 0, -1.0, None
    if ck is not None:
        model.load_state_dict(ck['sd']); opt.load_state_dict(ck['opt'])
        if ck.get('scaler') and dev == 'cuda':
            scaler.load_state_dict(ck['scaler'])
        step, ep_pos, n_ep, best = ck['step'], ck['ep_pos'], ck['n_ep'], ck['best']
        perm = ck['perm'].to(dev) if ck.get('perm') is not None else None
        rng.bit_generator.state = ck['np_rng']; torch.set_rng_state(ck['torch_rng'])
        if dev == 'cuda' and ck.get('cuda_rng') is not None:
            torch.cuda.set_rng_state(ck['cuda_rng'])
        print(f'resumed from {ck_path}: step {step} (epoch {step / steps_ep:.2f}), best {best:.4f}', flush=True)
        del ck
    elif base is not None:
        rb = evaluate_base(); rm = evaluate()
        print(f'== step 0 BASELINE fpnet2 init, mean over spectra: all {_fmt(rb["all"])} | one {_fmt(rb["one"])}', flush=True)
        print(f'== step 0 MolSet (init):                          all {_fmt(rm["all"])} | one {_fmt(rm["one"])}', flush=True)

    def checkpoint(tag):
        ts = time.time()
        st = {'cfg': cfg, 'sd': model.state_dict(), 'opt': opt.state_dict(), 'scaler': scaler.state_dict(),
              'step': step, 'ep_pos': ep_pos, 'n_ep': n_ep, 'best': best, 'total': total,
              'perm': perm.cpu() if perm is not None else None, 'np_rng': rng.bit_generator.state,
              'torch_rng': torch.get_rng_state(), 'cuda_rng': torch.cuda.get_rng_state() if dev == 'cuda' else None,
              'args': vars(a)}
        _save_atomic(st, out / 'ckpt.pt')
        print(f'   [ckpt {tag}] step {step} ({time.time() - ts:.1f}s)', flush=True)
        return time.time()

    def end_epoch(train_loss):
        nonlocal best
        r = evaluate()
        print(f'== epoch {step / steps_ep:.2f} (step {step}/{total}): train {train_loss:.4f} | val all {_fmt(r["all"])} '
              f'| one {_fmt(r["one"])} ({(time.time() - t0) / 60:.1f} min)', flush=True)
        state = {'cfg': cfg, 'sd': model.state_dict()}
        _save_atomic(state, out / 'molset_last.pt')
        if r['all'][1] > best:
            best = r['all'][1]
            _save_atomic(state, out / 'molset.pt')

    model.train()
    loss_acc = torch.zeros((), device=dev); n_acc = 0; ep_loss = torch.zeros((), device=dev); ep_n = 0
    t_log, s_log, t_ck, s_start = time.time(), step, time.time(), step
    t_meas = s_meas = None; warm = min(20, max(a.dry_run // 4, 1)); stop = None
    while step < total:
        if perm is None or ep_pos >= len(perm):
            perm = torch.from_numpy(rng.permutation(tr_u)).to(dev); ep_pos = 0; n_ep += 1
            ORD = shuffled_order()
        su = perm[ep_pos:ep_pos + a.bs]; ep_pos += a.bs
        warmf = min(1, (step + 1) / a.warmup)
        cos = 0.5 * (1 + math.cos(math.pi * min(step / total, 1)))
        for g in opt.param_groups:
            g['lr'] = a.lr * g['lr_mult'] * warmf * (0.05 + 0.95 * cos)
        b, valid, s = make_batch(su)
        with torch.autocast(device_type='cuda', dtype=torch.float16, enabled=dev == 'cuda'):
            lg, el, pw = model(b, valid)
        loss = (Fn.binary_cross_entropy_with_logits(lg.float(), FP[s].float())
                + a.w_el * Fn.mse_loss(el.float(), ELt[s])
                + a.w_pw * Fn.binary_cross_entropy_with_logits(pw.float(), PWt[s]))
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward(); scaler.unscale_(opt); nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt); scaler.update()
        ld = loss.detach(); loss_acc += ld; ep_loss += ld; n_acc += 1; ep_n += 1; step += 1
        if a.dry_run and t_meas is None and step - s_start == warm:
            if dev == 'cuda':
                torch.cuda.synchronize()
            t_meas, s_meas = time.time(), step
        if (a.log_every and step % a.log_every == 0) or step - s_start in (1, 10):
            now = time.time(); sps = (step - s_log) / max(now - t_log, 1e-9); t_log, s_log = now, step
            print(f'step {step}/{total} ep {step / steps_ep:.2f} loss {loss_acc.item() / max(n_acc, 1):.4f} '
                  f'{sps:.2f} it/s run ETA {(total - step) / max(sps, 1e-9) / 60:.0f} min '
                  f'({(now - t0) / 60:.1f} min elapsed)', flush=True)
            loss_acc.zero_(); n_acc = 0
        if a.dry_run and step - s_start >= a.dry_run:
            stop = 'dry'; break
        if step % steps_ep == 0 or step == total:
            end_epoch(ep_loss.item() / max(ep_n, 1)); ep_loss.zero_(); ep_n = 0
            t_ck = checkpoint('epoch'); t_log, s_log = time.time(), step
        elif a.ckpt_minutes and time.time() - t_ck > a.ckpt_minutes * 60:
            t_ck = checkpoint('periodic'); t_log, s_log = time.time(), step
        if step < total and time.time() > deadline:
            stop = 'time'; break

    if stop == 'dry':
        if dev == 'cuda':
            torch.cuda.synchronize()
        if s_meas is None or step == s_meas:
            t_meas, s_meas = t0, s_start
        sps = (step - s_meas) / (time.time() - t_meas)
        tv = time.time(); evaluate(); tv = time.time() - tv
        mem = torch.cuda.max_memory_allocated() / 2 ** 30 if dev == 'cuda' else float('nan')
        budget = a.max_hours * 3600 - a.reserve_min * 60 - (t_meas - t0)
        print(f'DRYRUN_RESULT sps={sps:.3f} ms_step={1000 / sps:.0f} steps_epoch={steps_ep} '
              f'epoch_min={steps_ep / sps / 60:.1f} epochs_in_budget={sps * budget / steps_ep:.1f} '
              f'val_s={tv:.1f} mem_gib={mem:.2f} load_s={t_meas - t0:.0f}', flush=True)
        return
    if stop == 'time':
        print(f'time guard: stopping at step {step} ({(time.time() - t0) / 3600:.2f} h)', flush=True)
        if ep_n:
            end_epoch(ep_loss.item() / ep_n)
        checkpoint('time-guard')
    print('best val molecule Tanimoto (all spectra)', best, flush=True)


def _metrics(P, Y, dev):
    vbce = Fn.binary_cross_entropy(P.clamp(1e-6, 1 - 1e-6), Y).item()
    pb = (P > 0.5).float()
    tani = ((pb * Y).sum(1) / ((pb + Y) > 0).float().sum(1).clamp(min=1)).mean().item()
    top1 = float('nan')
    n = min(2000, len(Y))
    if n >= 100:
        lp, lq = torch.log(P[:n].clamp(1e-4, 1 - 1e-4)), torch.log1p(-P[:n].clamp(1e-4, 1 - 1e-4))
        ll = lp @ Y[:n].T + lq @ (1 - Y[:n]).T
        top1 = (ll.argmax(1) == torch.arange(n, device=P.device)).float().mean().item()
    return vbce, tani, top1


def _fmt(r):
    return f'BCE {r[0]:.4f} Tanimoto {r[1]:.4f} retr@1/{2000} {r[2]:.3f}'


# ------------------------------------------------------------------ inference
def load_molset(path, dev='cpu'):
    s = torch.load(path, map_location=dev, weights_only=False)
    m = MolSet(**s['cfg']); m.load_state_dict(s['sd']); m.eval()
    return m.to(dev)


@torch.no_grad()
def predict_molecule(model, rows, families=None):
    """rows: fp_model2-style tuples (mz, it, M, prec, adduct, mode, ce) of ONE molecule (first 8 used);
    families: instrument family per row (default timsTOF). Returns fingerprint probabilities [2048]."""
    rows = list(rows)[:KMAX]
    dev = next(model.parameters()).device
    b = to_t(pack_rows(rows), dev)
    fam = [FAMILIES.index(f) if f in FAMILIES else 4 for f in (families or ['timsTOF'] * len(rows))][:len(rows)]
    b['fam'] = torch.tensor(fam, dtype=torch.long, device=dev)
    valid = torch.zeros(1, KMAX, dtype=torch.bool, device=dev); valid[0, :len(rows)] = True
    lg, _, _ = model(b, valid)
    return torch.sigmoid(lg[0]).cpu().numpy()


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['train'])
    ap.add_argument('--tag', default='holdout')
    ap.add_argument('--init', default='', help='fpnet2.pt to initialise the encoder + fingerprint head')
    ap.add_argument('--epochs', type=int, default=12)
    ap.add_argument('--bs', type=int, default=128, help='structures per step')
    ap.add_argument('--lr', type=float, default=1e-4)
    ap.add_argument('--new-lr-mult', type=float, default=3.0, help='LR multiplier for the new (non-encoder) layers')
    ap.add_argument('--warmup', type=int, default=500)
    ap.add_argument('--dim', type=int, default=384)
    ap.add_argument('--layers', type=int, default=6)
    ap.add_argument('--set-layers', type=int, default=2)
    ap.add_argument('--w-el', type=float, default=0.1)
    ap.add_argument('--w-pw', type=float, default=0.1)
    ap.add_argument('--aug', type=int, default=1)
    ap.add_argument('--workers', type=int, default=0, help='processes for the pathway labels (0 = all CPUs)')
    ap.add_argument('--max-hours', type=float, default=7.3)
    ap.add_argument('--reserve-min', type=float, default=4.0)
    ap.add_argument('--ckpt-minutes', type=float, default=20.0)
    ap.add_argument('--resume', default='')
    ap.add_argument('--dry-run', type=int, default=0)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--limit', type=int, default=0, help='smoke test: N training structures')
    ap.add_argument('--out', default='.')
    ap.add_argument('--log-every', type=int, default=100)
    train(ap.parse_args())
