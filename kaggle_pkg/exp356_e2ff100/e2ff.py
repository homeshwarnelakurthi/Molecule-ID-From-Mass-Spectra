"""E2FF100: FragFormer (M1) re-rank of the Engine-2 top-100 blend list (research/ttt_model_designs.md, E2FF100).

Called by eng_runner.py after e2_engine.run_test. Per molecule: the top-100 unique tautomer-canonical keys in blend
order (first candidate of each key), FragFormer score of each (mean over the molecule's first 3 spectra; the same
inputs as e2_engine.molecule_record / compute_ff, which produced the holdout numbers), key = z(blend) + W * z(ff)
over the 100, class-1 guard, then the top 40 in the eng_lists.json contract {smiles, keys}.
frag.py and fragformer_data.py are written next to this file by eng_runner.py.
"""
import os
import sys

import numpy as np

ELECTRON = 0.00054857990
FF_SPEC = 3
TOPN = 100


def family_tims(inst):
    return "tims" in str(inst).lower()


def load_model(path):
    import torch
    import torch.nn as nn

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
    return dict(model=m, cfg=c, dev=dev,
                norm={k: (np.array(v[0], np.float32), np.array(v[1], np.float32)) for k, v in ck['norm'].items()})


def queries(E, te):
    """{mid: [spec tuples]} = e2_engine.molecule_record's `ffq` (first FF_SPEC spectra in file order, electron offset
    re-added on timsTOF positive rows because fragformer_data.prep_spectrum removes it)."""
    out = {}
    for mid, sub in te.groupby("molecule_id", sort=True):
        fq = []
        for r in sub.itertuples():
            if len(fq) >= FF_SPEC: break
            pos = str(r.ionization_mode) == "positive"; tims = family_tims(r.instrument_type)
            sh = ELECTRON if (tims and pos) else 0.0
            a_ = np.asarray(r.ms2_mzs, np.float64); b_ = np.asarray(r.ms2_normalized_intensities, np.float64)
            ce = float(E.parse_ce(r.collision_energy_ev))
            fq.append((a_ + sh, b_, float(r.precursor_mz) + sh, "positive" if pos else "negative", str(r.adduct),
                       "timsTOF" if tims else "other", ce, len(a_)))
        out[mid] = fq
    return out


def _work(groups):
    import fragformer_data as FD
    recs, _, _ = FD.work_groups(groups)
    return recs


def score(FFM, items, workers, pair_batch=256):
    """items: list of (key, smiles list, ffq). -> {key: mean FragFormer score per candidate} (e2_engine.compute_ff)."""
    import torch
    groups = []
    for ri, (_, smis, fq) in enumerate(items):
        cands = [('', s, 9, 0, i + 1, float('nan'), '') for i, s in enumerate(smis)]
        for si, spec in enumerate(fq):
            groups.append(dict(spec=spec, cands=cands, meta=dict(key=f'{ri}|{si}')))
    if not groups: return {}
    bs = max(1, min(40, len(groups) // max(workers * 4, 1)))
    batches = [groups[i:i + bs] for i in range(0, len(groups), bs)]
    if workers > 1:
        from multiprocessing import get_context
        with get_context('fork' if sys.platform.startswith('linux') else 'spawn').Pool(workers) as mp:
            parts = mp.map(_work, batches)
    else:
        parts = [_work(b) for b in batches]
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
    return {items[ri][0]: a[0] / a[1] for ri, a in acc.items()}


def _z(v):
    v = np.asarray(v, float); s = v.std()
    return (v - v.mean()) / s if s > 0 else v * 0.0


def rerank_lists(E, recs, S, test_path, ckpt, w, guard, t=None, k=40, workers=4):
    """-> ({mid: {smiles, keys}} top k after the re-rank, stats). guard: 'none' | 'lock1' | 'margin' (no change when the
    pv top-1 minus top-2 probability among the top-100 keys is >= t)."""
    import pandas as pd
    te = pd.read_parquet(test_path)
    FQ = queries(E, te)
    FFM = load_model(ckpt)
    tops, items = {}, []
    for r in recs:
        mid = r["mid"]
        if mid not in S["blend"]: continue
        order = np.argsort(-S["blend"][mid], kind="mergesort")[:3 * TOPN]
        idx, keys, seen = [], [], set()
        for j in order:
            kk = E.canon_key(E.POOL["smiles"][r["cand"][j]])
            if kk is None or kk in seen: continue
            seen.add(kk); idx.append(int(j)); keys.append(kk)
            if len(keys) >= TOPN: break
        idx = np.array(idx, np.int64)
        smis = [E.POOL["smiles"][c] for c in r["cand"][idx]]
        tops[mid] = (keys, smis, S["blend"][mid][idx], S["pv"][mid][idx])
        if len(keys) >= 2 and FQ.get(mid): items.append((mid, smis, FQ[mid]))
    FF = score(FFM, items, workers)
    res, n_re, n_r1, n_guard = {}, 0, 0, 0
    for mid, (keys, smis, bl, pvs) in tops.items():
        o = list(range(len(keys)))
        if mid in FF and w > 0 and len(keys) >= 2:
            ps = np.sort(pvs)[::-1]
            if guard == 'margin' and ps[0] - ps[1] >= t:
                n_guard += 1
            else:
                s = _z(bl) + w * _z(FF[mid])
                if guard == 'lock1':
                    o = [0] + [1 + i for i in np.argsort(-s[1:], kind='mergesort')]
                else:
                    o = [int(i) for i in np.argsort(-s, kind='mergesort')]
        o = o[:k]
        n_re += int(o != list(range(min(k, len(keys))))); n_r1 += int(bool(o) and o[0] != 0)
        res[str(mid)] = dict(smiles=[smis[i] for i in o], keys=[keys[i] for i in o])
    return res, dict(molecules=len(res), scored=len(FF), reordered=n_re, rank1_changed=n_r1, guarded=n_guard)
