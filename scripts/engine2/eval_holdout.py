"""Holdout comparison of Engine 2: our rebuilt rows/pool/fp-model vs the original public assets.

Both engines run on the same holdout queries (homeshwarrao/casmi26-holdout test.parquet, class-1 and class-2
molecules; class 3 has its answer removed from every pool by construction and scores 0 for both) with the same
holdout library (train.parquet minus train_exclude_rows.npy: class-2 answers have no spectra in the library and
are not added to the pool as library structures). Electron offset of timsTOF positive queries removed first.

  --mode ours : e2_engine.run_test with our pool, PeakFormer fpnet2 (trained without the holdout rows) and rankers
                fitted on our rows (built with --drop-holdout, i.e. no holdout structure among the queries).
  --mode orig : the public casmi_engine.py (frozen cell 32) with prvsiyan's coconut/ChEBI-LMSD/PubChemLite pool,
                fp-models-v2, rank_train.npz and megayak's sim_rank_rows_nofp.npz, run exactly as eng_runner.py does.
                Caveat: those assets were built on all of train.parquet; prvsiyan's FP models and rows may have seen
                holdout structures (no structure ids are shipped), so `orig` is optimistic.

Metric: MRR@25 of the tautomer-canonical InChIKey14 over the top lists Engine 2 hands to the pipeline (blend, and
each ranker alone), per class; plus candidate recall (answer inside the +-10 ppm candidate window).
"""
import argparse
import json
import os
import time

import numpy as np
import pandas as pd

ELECTRON = 0.00054857990


def fixed_test(src, dst, keep):
    te = pd.read_parquet(src)
    te = te[te.molecule_id.isin(keep)].copy()
    tims = te.instrument_type.astype(str).str.lower().str.replace('-', '').str.replace(' ', '') == 'timstof'
    fix = tims & (te.ionization_mode.astype(str) == 'positive')
    te.loc[fix, 'precursor_mz'] = te.loc[fix, 'precursor_mz'] - ELECTRON
    te['ms2_mzs'] = [np.asarray(m, float) - ELECTRON if f else np.asarray(m, float) for m, f in zip(te.ms2_mzs, fix)]
    te.to_parquet(dst)
    return int(fix.sum())


def mrr(lists, ans, cls):
    rows = []
    for mid, k in ans.items():
        keys = lists.get(str(mid), {}).get('keys', [])[:25]
        rk = keys.index(k) + 1 if k in keys else 0
        rows.append((mid, cls[mid], rk, 1.0 / rk if rk else 0.0))
    return pd.DataFrame(rows, columns=['molecule_id', 'sim_class', 'rank', 'rr'])


def dump_top(E, recs, S, N, ff_fn, out, ans, cls):
    """Top-N unique tautomer-canonical keys per molecule in blend order (top_lists rule, pre = 3N) with the blend /
    pv / ours scores of each key's first candidate; FragFormer score of that candidate when E2_FF is set."""
    res = {}
    for r in recs:
        mid = r['mid']
        if mid not in S['blend']: continue
        order = np.argsort(-S['blend'][mid], kind='mergesort')[:3 * N]
        idx, keys, seen = [], [], set()
        for j in order:
            kk = E.canon_key(E.POOL['smiles'][r['cand'][j]])
            if kk is None or kk in seen: continue
            seen.add(kk); idx.append(int(j)); keys.append(kk)
            if len(keys) >= N: break
        idx = np.array(idx, np.int64)
        res[str(mid)] = dict(ans=ans.get(mid), sim_class=int(cls[mid]), keys=keys, cand=[int(c) for c in r['cand'][idx]],
                             **{n: [float(v) for v in S[n][mid][idx]] for n in ('blend', 'pv', 'ours')},
                             pc=[bool(E.POOL['pc'][c]) for c in r['cand'][idx]] if 'pc' in E.POOL else None)
        r['_top'] = idx
    if os.environ.get('E2_FF') and E.FFM is not None:
        E.FF_MAXC = N
        sub = []
        for r in recs:
            if '_top' in r and r.get('ffq'):
                sub.append(dict(mid=r['mid'], cand=r['cand'][r['_top']], ffq=r['ffq']))
        t0 = time.time()
        ff_fn(sub, os.cpu_count() or 4)
        for q in sub:
            res[str(q['mid'])]['ff'] = [float(v) for v in q['ff']]
        print(f'dump: FragFormer on {sum(len(q["cand"]) for q in sub):,} candidates, {time.time() - t0:.0f}s', flush=True)
    json.dump(res, open(os.path.join(out, f'dump_top{N}.json'), 'w'))
    print('dump:', len(res), 'molecules ->', os.path.join(out, f'dump_top{N}.json'), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--mode', choices=['ours', 'orig'], required=True)
    ap.add_argument('--holdout', required=True, help='folder with test.parquet, solution_meta.csv, holdout_structures.csv, train_exclude_rows.npy')
    ap.add_argument('--train', required=True)
    ap.add_argument('--sample', default=None)
    ap.add_argument('--pool', default=None)
    ap.add_argument('--rows', nargs='*', default=[])
    ap.add_argument('--fp', nargs='*', default=[])
    ap.add_argument('--code', default=None)
    ap.add_argument('--orig-pv-rows', default=None)
    ap.add_argument('--orig-ours-rows', default=None)
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--out', required=True)
    ap.add_argument('--shard', default='', help='opt-in "i/n": evaluate every n-th molecule (sorted ids) starting at i')
    ap.add_argument('--classes', default='1,2', help='opt-in: sim classes to evaluate, e.g. 1,2,3 (class 3 scores 0 by construction)')
    ap.add_argument('--dump-top', type=int, default=0, help='opt-in: dump the top-N blend list with blend/pv/ours scores '
                    '(+ FragFormer score per candidate when E2_FF is set) to dump_top<N>.json')
    a = ap.parse_args()
    t0 = time.time()
    os.makedirs(a.out, exist_ok=True)
    sol = pd.read_csv(os.path.join(a.holdout, 'solution_meta.csv'))
    hs = pd.read_csv(os.path.join(a.holdout, 'holdout_structures.csv')).set_index('ik14').smiles
    if os.environ.get('E2_PC'):   # class-3 answers must not enter through the PubChem extension (host: class 3 is not in PubChem)
        xf = os.path.join(a.out, 'pc_exclude.txt'); os.makedirs(a.out, exist_ok=True)
        open(xf, 'w').write(' '.join(sol[sol.sim_class == 3].ik14.astype(str))); os.environ['E2_PC_EXCLUDE'] = xf
    sol = sol[sol.sim_class.isin([int(c) for c in a.classes.split(',')])]
    if a.limit:
        sol = sol.sort_values('molecule_id').groupby('sim_class').head(a.limit // 2)
    if a.shard:
        si, sn = map(int, a.shard.split('/'))
        ids = sorted(sol.molecule_id)[si::sn]; sol = sol[sol.molecule_id.isin(ids)]
    keep = set(sol.molecule_id)
    test = os.path.join(a.out, 'test_fixed.parquet')
    nfix = fixed_test(os.path.join(a.holdout, 'test.parquet'), test, keep)
    excl = np.load(os.path.join(a.holdout, 'train_exclude_rows.npy')).astype(np.int64)
    print(f'{len(keep)} molecules (classes {a.classes}), {nfix} timsTOF positive spectra electron-corrected', flush=True)

    if a.mode == 'ours':
        import e2_engine as E
        _ff_real = E.compute_ff
        if a.dump_top and os.environ.get('E2_FF'):
            E.compute_ff = lambda recs, workers, **k: None   # dump mode: FragFormer only on the top-N list, below
        recs, S = E.run_test(test, a.train, a.pool, a.rows, a.fp, a.code, workers=os.cpu_count() or 4,
                             exclude_rows=excl, efix_tims=False)
        P = E.POOL
        canon = E.canon_key
        if E.PC_STATS:   # PC: per-molecule PubChem window size + fp-ranked keys (E2_PC_DUMP)
            json.dump(E.PC_STATS, open(os.path.join(a.out, 'pc_stats.json'), 'w'))
        lists = {n: E.top_lists(recs, s) for n, s in S.items()}
    else:
        import casmi_engine as E
        _orig_find = E.find
        def _find(n):
            if n == 'fp_bits.npy':
                return os.path.join(os.path.dirname(_orig_find('coco_fp.npy')), 'fp_bits.npy')
            return _orig_find(n)
        E.find = _find
        E.RANK.W_A = (0.35, 0.55); E.RANK.SEEDS = (0, 1); E.CFG.N_ANALOG = 200
        _orig_load = E.load_library
        def _load(path):
            L = _orig_load(path)
            L['ik'][excl] = None; L['smi'][excl] = None       # holdout library: excluded rows absent
            return L
        E.load_library = _load
        subs, recs, S0 = E.main(test, a.train, a.sample, a.orig_ours_rows, a.orig_pv_rows, a.fp,
                                workers=os.cpu_count() or 4, w_pv=0.88)
        S = dict(blend=E.blend_scores(S0['pv'], S0['ours'], 0.88), pv=S0['pv'], ours=S0['ours'])
        P = E.POOL
        canon = E.canon_key
        lists = {}
        for n, sc in S.items():
            res = {}
            for r in recs:
                mid = r['mid']
                if mid not in sc: continue
                order = np.argsort(-sc[mid], kind='mergesort')[:80]
                smis, keys, seen = [], [], set()
                for c in r['cand'][order]:
                    s = P['smiles'][c]; k = canon(s)
                    if k is None or k in seen: continue
                    seen.add(k); smis.append(s); keys.append(k)
                    if len(smis) >= 40: break
                res[str(mid)] = dict(smiles=smis, keys=keys)
            lists[n] = res

    ans = {m: canon(hs[k]) or k for m, k in zip(sol.molecule_id, sol.ik14)}
    cls = dict(zip(sol.molecule_id, sol.sim_class))
    ik = dict(zip(sol.molecule_id, sol.ik14))
    if a.mode == 'ours' and a.dump_top:
        dump_top(E, recs, S, a.dump_top, _ff_real, a.out, ans, cls)
    recall = {r['mid']: bool(len(r['cand']) and (P['keys'][r['cand']] == ik[r['mid']]).any()) for r in recs}
    out = dict(mode=a.mode, molecules=len(keep), minutes=round((time.time() - t0) / 60, 1))
    per = []
    for n, l in lists.items():
        d = mrr(l, ans, cls); d['list'] = n; per.append(d)
        g = d.groupby('sim_class').rr.mean()
        out[n] = {f'class{c}': round(float(v), 4) for c, v in g.items()}
        out[n]['top1'] = {f'class{c}': round(float(v), 4) for c, v in d.assign(t=d['rank'] == 1).groupby('sim_class').t.mean().items()}
    rc = pd.Series(recall).rename('recall').to_frame().join(pd.Series(cls).rename('sim_class'))
    out['recall'] = {f'class{c}': round(float(v), 4) for c, v in rc.groupby('sim_class').recall.mean().items()}
    pd.concat(per).to_csv(os.path.join(a.out, f'per_molecule_{a.mode}.csv'), index=False)
    json.dump(lists['blend'], open(os.path.join(a.out, f'lists_{a.mode}.json'), 'w'))
    json.dump(out, open(os.path.join(a.out, f'summary_{a.mode}.json'), 'w'), indent=2)
    print(json.dumps(out, indent=2), flush=True)


if __name__ == '__main__':
    main()
