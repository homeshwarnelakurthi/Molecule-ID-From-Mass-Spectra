"""M5 evidence for candidate structures: FragFormer score (M1, mean over the molecule's spectra) and MetFrag-lite fragment
explanation (scripts/features/frag.py) for every (molecule, candidate) row of a candidate table.
Used on the holdout (Kaggle CPU kernel casmi26-c3s-ff, input data/holdout_lenient/gate2/c3s_cands.parquet) and, in the
same form, at test time on generated candidates.

  python c3_ffscore.py --test test.parquet --cands cands.parquet --ff fragformer.pt --out c3s_ff.parquet [--workers 4]
         [--holdout-fix] [--max-spec 6] [--limit-mols N]
Output columns: molecule_id, ik14, ff, n_ff_spec, frag_ei, frag_score, frag_top10 (+ the other frag.py features).
"""
import argparse, os, sys, time
import numpy as np, pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
_FEAT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'features')
if os.path.isdir(_FEAT):
    sys.path.insert(0, _FEAT)
T0 = time.time()


def log(m):
    print(f'[{time.time() - T0:7.0f}s] {m}', flush=True)


def load_ff(path):
    import torch
    import torch.nn as nn

    class FragFormer(nn.Module):   # = kaggle_pkg/train_fragformer/train-fragformer.py (dropout 0), as scripts/engine2/e2_engine.py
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
    if dev == 'cpu':
        torch.set_num_threads(os.cpu_count() or 4)
    return dict(model=m, cfg=c, dev=dev, norm={k: (np.array(v[0], np.float32), np.array(v[1], np.float32)) for k, v in ck['norm'].items()})


def _ff_work(groups):
    import fragformer_data as FD
    recs, _, _ = FD.work_groups(groups)
    return recs


def ff_infer(FFM, done, pair_batch=256):
    import torch
    M, c, nz = FFM['model'], FFM['cfg'], FFM['norm']
    cl = lambda a: np.nan_to_num(np.asarray(a, np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    z = lambda a, k: (cl(a) - nz[k][0]) / nz[k][1]
    P = c['MAXP']
    out = []
    done = sorted(done, key=lambda g: len(g['cands']))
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
            T = lambda a, dt=torch.float32: torch.from_numpy(np.ascontiguousarray(a)).to(FFM['dev'], dt)
            sc = M(T(m), T(ct), T(pk), T(st), T(pm, torch.bool), T(cm, torch.bool)).float().cpu().numpy()
            for j, g in enumerate(b):
                out.append((g['meta']['key'], sc[j, :len(g['cands'])]))
    return out


def run(test, cands, ff_path, out, workers=4, holdout_fix=True, max_spec=6, chunk_mols=60, limit_mols=0):
    import frag as FR
    T = pd.read_parquet(test)
    C = pd.read_parquet(cands)
    if limit_mols:
        C = C[C.molecule_id.isin(C.molecule_id.drop_duplicates().head(limit_mols))]
    C = C.reset_index(drop=True)
    T = T[T.molecule_id.isin(set(C.molecule_id))]
    log(f'{len(C)} candidates, {C.molecule_id.nunique()} molecules, {C.smiles.nunique()} unique SMILES, {len(T)} spectra')
    # 1) MetFrag-lite
    spec = FR.build_spec(T, holdout_fix, C.molecule_id.unique())
    Fe = FR.compute(C[['molecule_id', 'smiles']], spec, workers)
    log('frag done')
    # 2) FragFormer: one group per (spectrum, molecule candidate list), first max_spec spectra per molecule
    FFM = load_ff(ff_path)
    ce_of = lambda v: float(np.nanmean(np.asarray(v, float))) if v is not None and np.size(v) else float('nan')
    byc = {m: d for m, d in C.groupby('molecule_id', sort=False)}
    ff_sum = np.zeros(len(C)); ff_n = np.zeros(len(C))
    mols = list(byc)
    pool = None
    if workers > 1:
        from multiprocessing import get_context
        pool = get_context('fork' if sys.platform.startswith('linux') else 'spawn').Pool(workers)
    try:
        for c0 in range(0, len(mols), chunk_mols):
            groups = []
            for m in mols[c0:c0 + chunk_mols]:
                d = byc[m]
                cl = [('', s, 9, 0, i + 1, float('nan'), '') for i, s in enumerate(d.smiles)]
                for si, r in enumerate(T[T.molecule_id == m].head(max_spec).itertuples()):
                    try:
                        ce = ce_of(r.collision_energy_ev)
                    except Exception:
                        ce = float('nan')
                    groups.append(dict(spec=(r.ms2_mzs, r.ms2_normalized_intensities, r.precursor_mz, r.ionization_mode, r.adduct,
                                             r.instrument_type, ce, len(r.ms2_mzs)), cands=cl, meta=dict(key=f'{m}|{si}')))
            if pool is not None:
                sub = max(1, len(groups) // (workers * 2))
                parts = pool.map(_ff_work, [groups[i:i + sub] for i in range(0, len(groups), sub)])
            else:
                parts = [_ff_work(groups)]
            done = [g for p in parts for g in p if g is not None]
            for key, sc in ff_infer(FFM, done):
                idx = byc[key.split('|')[0]].index.to_numpy()
                ff_sum[idx] += sc; ff_n[idx] += 1
            log(f'FragFormer molecules {min(c0 + chunk_mols, len(mols))}/{len(mols)}')
    finally:
        if pool is not None:
            pool.close(); pool.join()
    O = pd.concat([C[['molecule_id', 'ik14']].reset_index(drop=True), Fe.reset_index(drop=True)], axis=1)
    O['ff'] = np.where(ff_n > 0, ff_sum / np.maximum(ff_n, 1), np.nan)
    O['n_ff_spec'] = ff_n
    O.to_parquet(out, index=False)
    log(f'wrote {out} {O.shape}; ff finite {np.isfinite(O.ff).mean():.3f}, frag_ei finite {np.isfinite(O.frag_ei).mean():.3f}')
    return O


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--test', required=True); ap.add_argument('--cands', required=True); ap.add_argument('--ff', required=True)
    ap.add_argument('--out', required=True); ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--holdout-fix', action='store_true'); ap.add_argument('--max-spec', type=int, default=6)
    ap.add_argument('--limit-mols', type=int, default=0)
    a = ap.parse_args()
    run(a.test, a.cands, a.ff, a.out, a.workers, a.holdout_fix, a.max_spec, limit_mols=a.limit_mols)
