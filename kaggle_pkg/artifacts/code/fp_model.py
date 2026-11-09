"""Spectrum -> Morgan fingerprint model (EmbeddingBag over peak / neutral-loss tokens + MLP).

Train:   python -I scripts/baseline/fp_model.py train --tag holdout [--epochs 4]
Predict: used by fp_features.py via load_model() / predict_probs().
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

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ADDUCT_ID, WORK  # noqa: E402

NBITS = 2048
MZ_RES = 0.1
N_FRAG = 15000            # fragment bins up to m/z 1500
N_LOSS = 6000             # neutral-loss bins up to 600 Da
TOK_ADDUCT = N_FRAG + N_LOSS
TOK_MODE = TOK_ADDUCT + len(ADDUCT_ID) + 1
TOK_CE = TOK_MODE + 2
N_CE = 12
TOK_MASS = TOK_CE + N_CE  # coarse precursor neutral-mass bins (10 Da)
N_MASS = 160
VOCAB = TOK_MASS + N_MASS


def tokenize(mz, it, M, prec_mz, adduct, mode, ce):
    """Return (tokens int64, weights float32) for one preprocessed spectrum."""
    f = np.minimum((mz / MZ_RES).astype(np.int64), N_FRAG - 1)
    loss = prec_mz - mz
    lk = (loss > 0.5) & (loss < N_LOSS * MZ_RES)
    l_tok = N_FRAG + (loss[lk] / MZ_RES).astype(np.int64)
    meta = [TOK_ADDUCT + ADDUCT_ID.get(adduct, len(ADDUCT_ID)), TOK_MODE + (mode == 'negative'),
            TOK_CE + (min(int(ce // 10), N_CE - 1) if ce == ce else N_CE - 1),
            TOK_MASS + min(max(int(M // 10), 0), N_MASS - 1)]
    toks = np.concatenate([f, l_tok, meta]).astype(np.int64)
    w = np.concatenate([it, it[lk] * 0.5, np.ones(len(meta), np.float32)]).astype(np.float32)
    return toks, w


class FPNet(nn.Module):
    def __init__(self, dim=512, hidden=1536, nbits=NBITS, drop=0.2):
        super().__init__()
        self.emb = nn.EmbeddingBag(VOCAB, dim, mode='sum')
        self.mlp = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, hidden), nn.GELU(), nn.Dropout(drop),
                                 nn.Linear(hidden, hidden), nn.GELU(), nn.Dropout(drop), nn.Linear(hidden, nbits))

    def forward(self, toks, offsets, w):
        return self.mlp(self.emb(toks, offsets, per_sample_weights=w))


def batchify(items):
    toks = np.concatenate([t for t, _ in items])
    w = np.concatenate([x for _, x in items])
    offs = np.zeros(len(items), np.int64)
    offs[1:] = np.cumsum([len(t) for t, _ in items])[:-1]
    return torch.from_numpy(toks), torch.from_numpy(offs), torch.from_numpy(w)


def load_training(tag):
    d = WORK / tag
    meta = pd.read_parquet(d / 'lib_meta.parquet', columns=['struct_id', 'M_obs', 'adduct', 'mode', 'ce', 'lib'])
    z = np.load(d / 'lib_spec.npz')
    cands = pd.read_parquet(d / 'cands.parquet', columns=['struct_id', 'cand_id'])
    cfp = np.load(d / 'cand_fp.npy')
    sid2row = np.full(meta.struct_id.max() + 1, -1, np.int64)
    m = cands.struct_id >= 0
    sid2row[cands.struct_id[m].to_numpy()] = cands.cand_id[m].to_numpy()
    return meta, z['mz'], z['it'], z['off'], sid2row, cfp


def ion_prec(M, adduct):
    from common import ADDUCTS
    n, zc, dd = ADDUCTS[adduct]
    return (n * M + dd) / abs(zc)


def train(a):
    torch.set_num_threads(a.threads)
    rng = np.random.default_rng(a.seed)
    torch.manual_seed(a.seed)
    meta, MZ, IT, OFF, sid2row, cfp = load_training(a.tag)
    ok = sid2row[meta.struct_id.to_numpy()] >= 0
    meta = meta[ok]
    print(f'training spectra {len(meta)}  structures {meta.struct_id.nunique()}', flush=True)
    sids = meta.struct_id.unique()
    val_s = set(rng.choice(sids, size=min(3000, len(sids) // 50), replace=False).tolist())
    is_val = meta.struct_id.isin(val_s).to_numpy()
    idx_all = meta.index.to_numpy()
    tr_idx, va_idx = idx_all[~is_val], idx_all[is_val]
    va_idx = rng.choice(va_idx, size=min(len(va_idx), 20000), replace=False)
    sid_arr = meta.struct_id.reindex(range(int(idx_all.max()) + 1)).fillna(0).to_numpy().astype(np.int64)
    M_arr = meta.M_obs.reindex(range(int(idx_all.max()) + 1)).to_numpy()
    add_arr = meta.adduct.reindex(range(int(idx_all.max()) + 1)).to_numpy()
    mode_arr = meta['mode'].reindex(range(int(idx_all.max()) + 1)).to_numpy()
    ce_arr = meta.ce.reindex(range(int(idx_all.max()) + 1)).to_numpy()
    # per-structure cap: sample at most `cap` spectra per structure per epoch (enveda-180 dominates otherwise)
    tr_df = pd.DataFrame({'i': tr_idx, 's': sid_arr[tr_idx]})

    def item(i):
        mz, it = MZ[OFF[i]:OFF[i + 1]], IT[OFF[i]:OFF[i + 1]]
        return tokenize(mz, it, M_arr[i], ion_prec(M_arr[i], add_arr[i]), add_arr[i], mode_arr[i], ce_arr[i])

    def target(ids):
        return torch.from_numpy(np.unpackbits(cfp[sid2row[sid_arr[ids]]], axis=1).astype(np.float32))

    model = FPNet()
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    lossf = nn.BCEWithLogitsLoss()
    va_items = [item(i) for i in va_idx]
    va_y = target(va_idx)
    t0 = time.time()
    for ep in range(a.epochs):
        ep_idx = tr_df.groupby('s').i.apply(lambda x: x.sample(min(len(x), a.cap), random_state=int(rng.integers(1e9))))
        ep_idx = rng.permutation(ep_idx.to_numpy())
        nb = math.ceil(len(ep_idx) / a.bs)
        model.train()
        tot = 0.0
        for b in range(nb):
            ids = ep_idx[b * a.bs:(b + 1) * a.bs]
            lr = a.lr * min(1.0, (ep * nb + b + 1) / 500) * (0.5 * (1 + math.cos(math.pi * (ep * nb + b) / (a.epochs * nb))))
            for g in opt.param_groups:
                g['lr'] = lr
            toks, offs, w = batchify([item(i) for i in ids])
            loss = lossf(model(toks, offs, w), target(ids))
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += loss.item()
            if b % 200 == 0:
                print(f'ep {ep} batch {b}/{nb} loss {tot / (b + 1):.4f} ({time.time() - t0:.0f}s)', flush=True)
        model.eval()
        with torch.no_grad():
            P = torch.cat([torch.sigmoid(model(*batchify(va_items[k:k + 2048]))) for k in range(0, len(va_items), 2048)])
        vl = nn.functional.binary_cross_entropy(P.clamp(1e-6, 1 - 1e-6), va_y).item()
        pb = (P > 0.5).float()
        tani = ((pb * va_y).sum(1) / ((pb + va_y) > 0).float().sum(1).clamp(min=1)).mean().item()
        print(f'== epoch {ep}: train {tot / nb:.4f}  val BCE {vl:.4f}  val Tanimoto(0.5) {tani:.3f}  ({time.time() - t0:.0f}s)', flush=True)
        torch.save(model.state_dict(), WORK / a.tag / 'fpnet.pt')


def load_model(tag, name='fpnet.pt'):
    m = FPNet()
    m.load_state_dict(torch.load(WORK / tag / name, map_location='cpu'))
    m.eval()
    return m


@torch.no_grad()
def predict_probs(model, items, bs=2048):
    out = [torch.sigmoid(model(*batchify(items[k:k + bs]))) for k in range(0, len(items), bs)]
    return torch.cat(out).numpy() if out else np.zeros((0, NBITS), np.float32)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['train'])
    ap.add_argument('--tag', required=True)
    ap.add_argument('--epochs', type=int, default=4)
    ap.add_argument('--bs', type=int, default=512)
    ap.add_argument('--lr', type=float, default=1e-3)
    ap.add_argument('--cap', type=int, default=6)
    ap.add_argument('--threads', type=int, default=10)
    ap.add_argument('--seed', type=int, default=0)
    train(ap.parse_args())
