"""Engine-2 ensemble entry point for the E2ENS notebook (replaces e2_runner.py as eng_runner.py in frozen cell 32).

python e2_ens_runner.py <test.parquet> <train.parquet> <sample_submission.csv> <out.json>
-> {molecule_id: {smiles: [...], keys: [...]}}, top 40 unique tautomer-canonical InChIKey14 (same contract as
   e2_runner.py / the public eng_runner.py, so every downstream cell is unchanged).

Three Engine-2 rankers share one set of per-molecule channels (candidates, library, analogs, MetFrag-lite):
  base   = fpnet2 x3 logits, rows rows_e2v1_* (exactly the E2A Engine 2),
  ff     = base + FragFormer feature block `ffx` (fragformer.pt), rows rows_e2f_*,
  molset = MolSet-FP logits (molset.pt) in place of fpnet2, rows rows_e2m_*.
Each gives its blend list (top_lists, 40 keys); the output is their reciprocal-rank fusion, score sum 1/(K + r) with
K = 3 over each list (pre-registered config of research/ttt_model_designs.md, offline +0.0034 [+0.0012, +0.0058]).
Any failure of the ff / molset branch drops that ranker (fusion of what is left; base alone = E2A); this is logged.
"""
import glob
import json
import os
import re
import sys
import time
import traceback

ENS = ('base', 'ff', 'molset')
TAGS = {'base': 'e2v1', 'ff': 'e2f', 'molset': 'e2m'}
K_RRF = 3.0
W_PV = 0.88


def rrf(lists, names, K=K_RRF, n=40):
    """Equal-weight reciprocal-rank fusion of the keys lists (scripts/analysis/e2_list_ensemble.py `fuse`)."""
    sc, smi = {}, {}
    for nm in names:
        for r, (k, s) in enumerate(zip(lists[nm]['keys'], lists[nm]['smiles'])):
            sc[k] = sc.get(k, 0.0) + 1.0 / (K + r); smi.setdefault(k, s)
    keys = sorted(sc, key=lambda k: -sc[k])[:n]
    return dict(smiles=[smi[k] for k in keys], keys=keys)


if __name__ == '__main__':
    here = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, here)
    test, train, sample, out = sys.argv[1:5]
    import numpy as np
    import pyarrow.parquet as pq
    import e2_engine as E
    T0 = time.time(); TM = {}
    fps = [E.find('fpnet2.pt'), E.find('fpnet2_s1.pt'), E.find('fpnet2_s2.pt')]
    pool = os.path.dirname(E.find(os.path.join('e2pool', 'pool.parquet')))
    rows, seen = [], set()
    for p in sorted(glob.glob('/kaggle/input/**/rows/rows_*.npz', recursive=True), key=len):
        if os.path.basename(p) not in seen:
            seen.add(os.path.basename(p)); rows.append(p)
    rows_of = {nm: [p for p in rows if re.match(rf'rows_{t}_s\d+of\d+\.npz$', os.path.basename(p))] for nm, t in TAGS.items()}
    code = os.path.dirname(E.find(os.path.join('code', 'fp_model2.py')))
    print('E2ENS inputs: pool', pool, '| fp', fps, '| rows', {k: [os.path.basename(p) for p in v] for k, v in rows_of.items()},
          flush=True)
    assert rows_of['base'], 'no Engine-2 base rows (rows_e2v1_*) attached'
    live = ['base']
    workers = os.cpu_count() or 4

    L, I, fpm = E.setup(train, pool, fps, code)          # E2_FF is not set: FragFormer is loaded below, guarded
    fpm_m = None
    if rows_of['molset']:
        try:
            fpm_m = E.FPModels([E.find('molset.pt')], code)
        except Exception:
            traceback.print_exc(); print('E2ENS: molset model unavailable -> molset ranker dropped', flush=True)
    if rows_of['ff']:
        try:
            E.setup_ff(E.find('fragformer.pt'))
        except Exception:
            traceback.print_exc(); E.FFM = None; print('E2ENS: FragFormer unavailable -> ff ranker dropped', flush=True)
    TM['setup'] = time.time() - T0

    te = pq.read_table(test).to_pandas()
    E.log(f"test: {len(te):,} spectra / {te.molecule_id.nunique():,} molecules")
    recs, m_err = [], 0
    for gi, q in enumerate(E.test_queries(te)):
        r = E.molecule_record(L, I, fpm, *q[:6], fams=q[6])
        if fpm_m is not None:
            try:
                r['zlog_m'] = fpm_m.logits(fpm_m.items(q[1], q[2], q[3], q[4], q[5], q[6]))
            except Exception:
                m_err += 1; r['zlog_m'] = None
        recs.append(r)
        if gi % 50 == 0: E.log(f"  channels {gi}")
    del L, I
    if m_err:
        print(f'E2ENS: molset logits failed on {m_err} molecules', flush=True)
        if m_err == len(recs): fpm_m = None
    TM['channels'] = time.time() - T0 - TM['setup']

    ffm, E.FFM = E.FFM, None                             # MetFrag-lite exactly as E2A, FragFormer separately (guarded)
    nu = E.compute_frag(recs, workers); E.log(f"MetFrag-lite on {nu} candidates")
    E.FFM = ffm
    if E.FFM is not None:
        try:
            E.compute_ff(recs, workers); E.log('FragFormer scores done')
        except Exception:
            traceback.print_exc(); E.FFM = None; print('E2ENS: FragFormer scoring failed -> ff ranker dropped', flush=True)
    for r in recs: r.pop('ffq', None)
    TM['frag+ff'] = time.time() - T0 - TM['setup'] - TM['channels']

    def blend_list(rows_paths, recs_):
        pvr, ours, blocks, pv_blocks = E.fit_from_rows(rows_paths)
        s_ours = E.score_molecules(recs_, ours, blocks, use_fp=False)
        s_pv = E.score_molecules(recs_, pvr, pv_blocks, use_fp=True)
        return E.top_lists(recs_, E.blend_scores(s_pv, s_ours, W_PV))

    LISTS = {}
    t1 = time.time()
    LISTS['base'] = blend_list(rows_of['base'], recs)     # = the E2A Engine-2 list
    TM['fit+score base'] = time.time() - t1
    if E.FFM is not None and rows_of['ff']:
        t1 = time.time()
        try:
            LISTS['ff'] = blend_list(rows_of['ff'], recs); live.append('ff')
        except Exception:
            traceback.print_exc(); print('E2ENS: ff ranker failed -> dropped', flush=True)
        TM['fit+score ff'] = time.time() - t1
    if fpm_m is not None and rows_of['molset']:
        t1 = time.time()
        try:
            recs_m = [dict(r, zlog=r.get('zlog_m')) for r in recs]
            LISTS['molset'] = blend_list(rows_of['molset'], recs_m); live.append('molset')
            del recs_m
        except Exception:
            traceback.print_exc(); print('E2ENS: molset ranker failed -> dropped', flush=True)
        TM['fit+score molset'] = time.time() - t1

    res = {}
    try:
        for mid, b in LISTS['base'].items():
            have = [nm for nm in live if mid in LISTS[nm]]
            res[mid] = rrf({nm: LISTS[nm][mid] for nm in have}, have) if len(have) > 1 else b
    except Exception:
        traceback.print_exc(); print('E2ENS: fusion failed -> base list kept', flush=True)
        res = dict(LISTS['base']); live = ['base']
    json.dump(res, open(out, 'w'))
    json.dump(LISTS, open(os.path.join(os.path.dirname(out) or '.', 'e2ens_member_lists.json'), 'w'))
    n = len(res)
    top25 = sum(res[m]['keys'][:25] != LISTS['base'][m]['keys'][:25] for m in res)
    set25 = sum(set(res[m]['keys'][:25]) != set(LISTS['base'][m]['keys'][:25]) for m in res)
    rank1 = sum(bool(res[m]['keys']) and res[m]['keys'][:1] != LISTS['base'][m]['keys'][:1] for m in res)
    rep = dict(members=live, K=K_RRF, molecules=n, top25_order_changed=int(top25), top25_set_changed=int(set25),
               rank1_changed=int(rank1), seconds={k: round(v) for k, v in TM.items()}, total_s=round(time.time() - T0))
    for nm in live:
        if nm != 'base':
            rep[f'{nm}_vs_base_rank1_differs'] = int(sum(LISTS[nm][m]['keys'][:1] != LISTS['base'][m]['keys'][:1]
                                                         for m in res if m in LISTS[nm]))
    json.dump(rep, open(os.path.join(os.path.dirname(out) or '.', 'e2ens_report.json'), 'w'), indent=1)
    print('E2ENS REPORT', json.dumps(rep), flush=True)
    print('engine lists', n, f'{time.time()-T0:.0f}s', f'| E2ENS rrf {"+".join(live)} K{K_RRF:g}: changed vs base list top-25 order {top25}/{n}, '
          f'top-25 set {set25}/{n}, rank-1 {rank1}/{n}', flush=True)
