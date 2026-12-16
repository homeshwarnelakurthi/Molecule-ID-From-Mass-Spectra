"""Holdout retrieval evaluation of spectrum->fingerprint models (one code path for baseline and new models).

For every holdout molecule: candidate pool = complete PubChem (external_rebuilt/pubchem_full) within +-ppm of the molecule's
median neutral mass (default 10 ppm; same window code, salts/isotopologues dropped, candidate_exclude.csv and the class-3
Tanimoto<0.7 oracle filter as in fp_features.py) + the true structure.  Each model scores every candidate; the rank of
the true structure is recorded (ties count half).  Two scores per model:
    ll   = fingerprint log-likelihood of P = mean sigmoid(z) over the molecule's spectra (clip 1e-4) -- what fp_features uses
    dot  = fp . mean(z)   (the training-time retrieval score of fp_model3; equals ll without clipping/prob-averaging)
Ensembles: --ens name=a+b+c averages P (ll) / z (dot) over members.
Outputs in --out: retrieval_per_molecule.csv, retrieval_summary.json, retrieval_summary.md

python -I ret_eval.py --models fpnet2=fpnet2.pt,fpnet3=fpnet3_ret.pt --ref fpnet2 --out DIR
"""
import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import features as fe  # noqa: E402
from build_candidates import fp_chunk  # noqa: E402
from common import DATA  # noqa: E402

_PCF = None
_CTX = {}


def _init(ppm, max_window, excl, ans_smiles, cls):
    global _PCF
    from fp_features import PubChemFull
    _PCF = PubChemFull()
    _CTX.update(ppm=ppm, max_window=max_window, excl=excl, ans=ans_smiles, cls=cls)


def pool_for(job):
    """-> (molecule_id, packed fps [1+n, 256] with the true structure first, n_window_before_filters)."""
    mid, M, ik = job
    tol = M * _CTX['ppm'] * 1e-6
    sl = _PCF.window(M - tol, M + tol)
    n0 = len(sl)
    if len(sl) > _CTX['max_window']:
        sl = sl.iloc[np.argsort(np.abs(sl.mass.to_numpy() - M), kind='stable')[:_CTX['max_window']]]
    drop = set(_CTX['excl'].get(mid, set())) | {ik}
    sl = sl[~sl.ik14.isin(drop)].drop_duplicates('ik14')
    tfp, ok = fp_chunk([_CTX['ans'][mid]])
    pf, pok = fp_chunk(sl.smiles.tolist()) if len(sl) else (np.zeros((0, 256), np.uint8), np.zeros(0, bool))
    pf = pf[pok]
    if _CTX['cls'][mid] == 3 and len(pf) and ok[0]:
        pf = pf[fe.tanimoto_packed(tfp[0], pf) < 0.7]
    return mid, np.concatenate([tfp, pf]), n0


def paired_boot(x, y, n=2000, seed=0):
    rng = np.random.default_rng(seed)
    d = np.asarray(y, float) - np.asarray(x, float)
    idx = rng.integers(0, len(d), (n, len(d)))
    bs = d[idx].mean(1)
    return d.mean(), np.percentile(bs, 2.5), np.percentile(bs, 97.5)


def metrics(r):
    r = np.asarray(r, float)
    return dict(n=len(r), mrr25=float(np.where(r <= 25, 1 / r, 0).mean()), top1=float((r <= 1.0).mean()),
                top5=float((r <= 5).mean()), top25=float((r <= 25).mean()), median_rank=float(np.median(r)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--models', required=True, help='comma list name=path (PeakFormer fp_model2-format weights)')
    ap.add_argument('--molset', default='', help='comma list name=path of MolSet-FP (fp_molset.py) weights: one '
                    'fingerprint per molecule from all its spectra (scored like a group: ll = log-odds of P, dot = logit)')
    ap.add_argument('--ens', default='', help='comma list name=a+b+c ensembles of --models names')
    ap.add_argument('--ref', default='', help='reference model name for paired bootstrap differences')
    ap.add_argument('--queries', default=str(DATA / 'holdout/test.parquet'))
    ap.add_argument('--ppm', type=float, default=10.0)
    ap.add_argument('--max-window', type=int, default=30000)
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--limit-mols', type=int, default=0)
    ap.add_argument('--out', default='.')
    a = ap.parse_args()
    t0 = time.time()
    import torch
    from fp_model2 import load_model2, pack_rows, to_t, run_model
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    fe.HOLDOUT_FIX = True
    raw_q = pd.read_parquet(a.queries)
    q = fe.prepare_queries(raw_q)
    q = q[q.mz.map(len) >= 3].reset_index(drop=True)
    sol = pd.read_csv(DATA / 'holdout/solution_meta.csv')
    ans = pd.read_csv(DATA / 'holdout/solution.csv').set_index('molecule_id').smiles.to_dict()
    excl = pd.read_csv(DATA / 'holdout/candidate_exclude.csv').groupby('molecule_id').ik14.apply(set).to_dict()
    med = q.groupby('molecule_id').M.median()
    sol = sol[sol.molecule_id.isin(med.index)].reset_index(drop=True)
    if a.limit_mols:
        sol = sol.sample(n=min(a.limit_mols, len(sol)), random_state=0).reset_index(drop=True)
    print(f'{len(sol)} molecules, {len(q)} spectra ({time.time() - t0:.0f}s)', flush=True)

    # ---- per-spectrum logits for every model
    names = []
    Z = {}
    items = [(r.mz, r.it, r.M, r.prec, r.adduct, r.mode, r.ce) for r in q.itertuples()]
    for spec in a.models.split(','):
        nm, path = spec.split('=')
        m = load_model2(path, dev)
        with torch.no_grad():
            Z[nm] = np.concatenate([run_model(m, to_t(pack_rows(items[i:i + 512]), dev)).float().cpu().numpy()
                                    for i in range(0, len(items), 512)])
        names.append(nm)
        del m
    print(f'models {names}: logits {Z[names[0]].shape} ({time.time() - t0:.0f}s)', flush=True)
    groups = {n: [n] for n in names}
    for e in [x for x in a.ens.split(',') if x]:
        nm, mem = e.split('=')
        groups[nm] = mem.split('+')

    def mol_vecs(g, rows):
        """-> (log-odds vector for ll, mean logit vector for dot) of a (possibly ensemble) group"""
        P = np.mean([(1 / (1 + np.exp(-Z[n][rows].astype(np.float64)))).mean(0) for n in g], 0).clip(1e-4, 1 - 1e-4)
        zd = np.mean([Z[n][rows].mean(0) for n in g], 0)
        return (np.log(P) - np.log1p(-P)).astype(np.float32), zd.astype(np.float32)

    rows_of = q.groupby('molecule_id').indices
    MS = {}   # molset name -> {molecule_id: (log-odds, logit)}
    if a.molset:
        from fp_molset import load_molset, predict_molecule
        def family(inst):   # same mapping as build_library.family (inlined: the kernel code bundle may lack it)
            t = str(inst).lower()
            if 'tims' in t: return 'timsTOF'
            if 'orbitrap' in t or 'qft' in t or 'itft' in t or 'hybrid ft' in t or t.startswith('ft'): return 'orbitrap'
            if 'tof' in t: return 'tof'
            if 'qq' in t or 'trap' in t or 'it' == t: return 'lowres'
            return 'other'
        fam_of = dict(zip(raw_q.spectrum_id, raw_q.instrument_type.map(family)))
        for spec in a.molset.split(','):
            nm, path = spec.split('=')
            ms = load_molset(path, dev); MS[nm] = {}
            for mid, rws in rows_of.items():
                rws = list(rws)[:8]
                P = predict_molecule(ms, [items[i] for i in rws], [fam_of.get(q.spectrum_id[i], 'other') for i in rws])
                P = np.clip(P.astype(np.float64), 1e-4, 1 - 1e-4)
                lo = (np.log(P) - np.log1p(-P)).astype(np.float32)
                MS[nm][mid] = (lo, lo)
            groups[nm] = None; del ms
        print(f'molset models {list(MS)} ({time.time() - t0:.0f}s)', flush=True)
    jobs = [(r.molecule_id, float(med[r.molecule_id]), r.ik14) for r in sol.itertuples()]
    cls = dict(zip(sol.molecule_id, sol.sim_class))
    res = []
    with ProcessPoolExecutor(a.workers, initializer=_init, initargs=(a.ppm, a.max_window, excl, ans, cls)) as ex:
        for n, (mid, fps, n0) in enumerate(ex.map(pool_for, jobs, chunksize=1)):
            bits = np.unpackbits(fps, axis=1).astype(np.float32)
            rec = dict(molecule_id=mid, n_window=n0, n_cands=len(fps))
            rows = rows_of[mid]
            for gname, g in groups.items():
                lo, zd = MS[gname][mid] if g is None else mol_vecs(g, rows)
                for kind, v in (('ll', lo), ('dot', zd)):
                    s = bits @ v
                    rec[f'rank_{gname}_{kind}'] = 1 + float((s[1:] > s[0]).sum()) + 0.5 * float((s[1:] == s[0]).sum())
            res.append(rec)
            if (n + 1) % 100 == 0:
                print(f'{n + 1}/{len(jobs)} molecules ({time.time() - t0:.0f}s)', flush=True)
    R = sol[['molecule_id', 'ik14', 'source', 'sim_class']].merge(pd.DataFrame(res), on='molecule_id')
    R.to_csv(out / 'retrieval_per_molecule.csv', index=False)

    summ = {'ppm': a.ppm, 'n_molecules': len(R), 'median_cands': float(R.n_cands.median()),
            'median_window': float(R.n_window.median()), 'models': {}, 'paired': {}}
    cols = [c for c in R.columns if c.startswith('rank_')]
    for c in cols:
        d = {'all': metrics(R[c])}
        for s, g in R.groupby('source'):
            d[f'source={s}'] = metrics(g[c])
        for s, g in R.groupby('sim_class'):
            d[f'class={s}'] = metrics(g[c])
        summ['models'][c[5:]] = d
    if a.ref:
        for c in cols:
            nm = c[5:]
            kind = nm.rsplit('_', 1)[1]
            refc = f'rank_{a.ref}_{kind}'
            if c == refc:
                continue
            f = lambda r: np.where(np.asarray(r, float) <= 25, 1 / np.asarray(r, float), 0)  # noqa: E731
            g = lambda r: (np.asarray(r, float) <= 1.0).astype(float)  # noqa: E731
            summ['paired'][f'{nm} - {a.ref}_{kind}'] = {
                'mrr25': paired_boot(f(R[refc]), f(R[c])), 'top1': paired_boot(g(R[refc]), g(R[c]))}
    (out / 'retrieval_summary.json').write_text(json.dumps(summ, indent=1))
    L = [f'# Holdout retrieval (PubChem +-{a.ppm} ppm pool, median {summ["median_cands"]:.0f} candidates, '
         f'{len(R)} molecules)', '', '| model_score | subset | n | MRR@25 | top1 | top5 | top25 | median rank |',
         '|---|---|---|---|---|---|---|---|']
    for nm, d in summ['models'].items():
        for sub, m in d.items():
            L.append(f'| {nm} | {sub} | {m["n"]} | {m["mrr25"]:.4f} | {m["top1"]:.4f} | {m["top5"]:.4f} | '
                     f'{m["top25"]:.4f} | {m["median_rank"]:.1f} |')
    if summ['paired']:
        L += ['', '## Paired bootstrap (mean diff, 95% CI) vs reference', '']
        for k, v in summ['paired'].items():
            L.append(f'- {k}: MRR@25 {v["mrr25"][0]:+.4f} [{v["mrr25"][1]:+.4f}, {v["mrr25"][2]:+.4f}]; '
                     f'top1 {v["top1"][0]:+.4f} [{v["top1"][1]:+.4f}, {v["top1"][2]:+.4f}]')
    (out / 'retrieval_summary.md').write_text('\n'.join(L))
    print('\n'.join(L), flush=True)
    print(f'done ({time.time() - t0:.0f}s)', flush=True)


if __name__ == '__main__':
    main()
