"""Engine-2 ranker training rows from train.parquet (E2 eligible rebuild).

Replaces prvsiyan's `rank_train.npz` (X 142,762 x 31 `base` features, Y, M = 0 class-1 / 1 class-2 simulation,
G = 819 query molecules x 2 simulations, ruled ineligible without build code, forum #745072) and megayak's
`sim_rank_rows_nofp.npz` (X 399,790 x 51 = blocks base|libx|anapol|fragx without fingerprint-model features,
Y, S, G, Q; no generation code). One simulation pass produces both row sets with the *inference* code of
scripts/engine2/e2_engine.py, so train and test features are computed by the same functions.

Structure hold-out (no leakage from the fingerprint model into the rows)
-----------------------------------------------------------------------
The spectrum->fingerprint model used at inference is our PeakFormer fpnet2 (3 seeds), trained by
scripts/baseline/fp_model2.py with every spectrum in `train_exclude_rows.npy` removed (homeshwarrao/casmi26-holdout;
10,709 structures have *all* their spectra removed). Query structures are drawn only from those fully excluded
structures, so every fingerprint-model feature in these rows comes from models that never saw the structure
(a 1-fold hold-out instead of K-fold: the same models then serve at test time, so the feature distribution matches).
With --drop-holdout the 1,750 holdout-evaluation structures are excluded too (rows for the holdout comparison).

Simulations per query structure q (query = up to --max-spec spectra of one source library of q, electron offset of
enveda positive-mode spectra removed as in the hidden test):
  M = 0  class-1: the query spectra are hidden from the library; q's other spectra stay (incl. its representative
         spectra in the analog index, which are never chosen as queries).
  M = 1  class-2: every spectrum of q is hidden from the library and analog search; q stays in the candidate pool.
Candidates: the Engine-2 pool within +-10 ppm (30 ppm fallback) of the median neutral mass, Y = (pool InChIKey14
== q). Lists without the true structure are dropped; long lists keep all positives plus a random sample of
negatives (--cap), *after* the list-relative features were computed on the full list.

Output npz: X (n x 31, `base` with fingerprint model), X_ours (n x 51, base|libx|anapol|fragx, no fingerprint
model), Y, M, G (query index), Gk (query InChIKey14 per row), Qs (query source library per row), blocks.
"""
import argparse
import json
import os
import time

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

import e2_engine as E
import pv


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--train', required=True)
    ap.add_argument('--pool', required=True)
    ap.add_argument('--fp', nargs='+', required=True)
    ap.add_argument('--code', required=True, help='folder with fp_model2.py + common.py')
    ap.add_argument('--exclude-rows', required=True, help='train_exclude_rows.npy of the fpnet2 training run')
    ap.add_argument('--holdout-structs', default=None)
    ap.add_argument('--drop-holdout', action='store_true')
    ap.add_argument('--n-queries', type=int, default=4000)
    ap.add_argument('--seed', type=int, default=2026)
    ap.add_argument('--shard', type=int, default=0)
    ap.add_argument('--nshards', type=int, default=1)
    ap.add_argument('--max-spec', type=int, default=5)
    ap.add_argument('--cap', type=int, default=400)
    ap.add_argument('--batch', type=int, default=100)
    ap.add_argument('--hours', type=float, default=10.5)
    ap.add_argument('--workers', type=int, default=os.cpu_count() or 4)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    t0 = time.time()
    rng = np.random.default_rng(a.seed)

    L, I, fpm = E.setup(a.train, a.pool, a.fp, a.code, exclude_rows=None)
    ik_all = L['ik_all']
    excl = np.load(a.exclude_rows).astype(np.int64)
    tot = pd.Series(ik_all).value_counts()
    exc = pd.Series(ik_all[excl]).value_counts()
    full = exc.index[exc.values == tot.reindex(exc.index).values]
    F = set(full) - {None}
    E.log(f'structures with every spectrum excluded from fpnet2 training: {len(F):,}')
    if a.drop_holdout and a.holdout_structs:
        H = set(pd.read_csv(a.holdout_structs).ik14)
        F -= H
        E.log(f'minus holdout-evaluation structures -> {len(F):,}')
    k2i = E.POOL['k2i']
    F = sorted(k for k in F if k in k2i.index)
    E.log(f'in the candidate pool: {len(F):,}')
    rng.shuffle(F)
    Qall = F[:a.n_queries]
    gid = {q: i for i, q in enumerate(Qall)}
    mine = Qall[a.shard::a.nshards]

    # per-row metadata for the query structures
    rows_of = pd.DataFrame({'k': ik_all}).groupby('k').indices
    qrows = np.concatenate([rows_of[q] for q in mine])
    meta = pq.read_table(a.train, columns=['ingest_lib', 'ionization_mode', 'collision_energy_ev']).take(qrows).to_pandas()
    meta.index = qrows
    reps = set(np.concatenate([I[n]['rep'] for n in ('all', 'pos', 'neg')]).tolist())
    libset = I['lib_rows']

    def pick(q):
        rows = rows_of[q]
        rows = rows[[a_ in pv.ADDUCTS and (L['off'][r + 1] > L['off'][r]) for r, a_ in zip(rows, L['add'][rows])]]
        if not len(rows): return None, None, None
        lib = meta.loc[rows, 'ingest_lib'].astype(str).values
        groups = sorted(set(lib))
        env = [g for g in groups if g.startswith('enveda')]
        g = env[0] if env and rng.random() < 0.6 else groups[rng.integers(len(groups))]
        grp = rows[lib == g]
        q2 = rng.permutation(grp)[:a.max_spec]
        c1 = np.array([r for r in grp if r not in reps], np.int64)
        c1 = rng.permutation(c1)[:a.max_spec]
        rest = np.setdiff1d(rows_of[q], c1)
        if not len(c1) or not np.isin(rest, libset).any(): c1 = None
        return g, q2, c1

    def query(rows):
        specs, precs, modes, ces, adds, fams = [], [], [], [], [], []
        for r in rows:
            m = meta.loc[r]
            md = 1.0 if str(m.ionization_mode) == 'positive' else -1.0
            fix = md > 0 and str(m.ingest_lib).startswith('enveda')
            sh = E.ELECTRON if fix else 0.0
            specs.append((L['mz'][L['off'][r]:L['off'][r + 1]].astype(np.float64) - sh,
                          L['it'][L['off'][r]:L['off'][r + 1]].astype(np.float64)))
            precs.append(L['prec'][r] - sh); modes.append(md); ces.append(E.parse_ce(m.collision_energy_ev)); adds.append(L['add'][r])
            fams.append(E.FAMILIES[int(L['fam'][r])])
        return specs, np.array(precs), adds, np.array(modes), np.array(ces, np.float32), fams

    if os.environ.get('E2_PC'):   # PC rows: extend the pool with full-PubChem candidates exactly as at test time
        pcq = []
        for q in mine:
            rows = rows_of[q]
            rows = rows[[a_ in pv.ADDUCTS and (L['off'][r + 1] > L['off'][r]) for r, a_ in zip(rows, L['add'][rows])]][:a.max_spec]
            if not len(rows): continue
            qq = query(rows)
            pcq.append((q, float(E.POOL['mass'][k2i[q]]), fpm.logits(fpm.items(*qq[:5], fams=qq[5]))))
        E.pc_extend(os.environ['E2_PC'], pcq, int(os.environ.get('E2_PC_K', '100')), a.workers,
                    os.path.join(a.pool, 'bits.npy'), 0)
        L['row_p'] = E.POOL['k2i'].reindex(L['ik']).fillna(-1).values.astype(np.int64)   # pool was re-sorted
        I = E.build_index(L); k2i = E.POOL['k2i']
        reps = set(np.concatenate([I[n]['rep'] for n in ('all', 'pos', 'neg')]).tolist())
        libset = I['lib_rows']

    # order by mass so a batch shares candidates (MetFrag-lite cache per batch)
    mine = sorted(mine, key=lambda q: float(E.POOL['mass'][k2i[q]]))
    out = dict(X=[], X_ours=[], Y=[], M=[], G=[], Gk=[], Qs=[])
    stats = dict(queries=0, sims=0, no_positive=0, skipped=0, c1_skipped=0, nc=[], pos_rank_lib=[])
    blocks = list(E.OURS_BLOCKS) + (['ffx'] if E.FFM is not None else [])
    pv_blocks = ['base'] + (['ffx'] if E.FFM is not None else [])

    def save(final=False):
        if not out['Y']: return
        np.savez_compressed(a.out, X=np.concatenate(out['X']), X_ours=np.concatenate(out['X_ours']),
                            Y=np.concatenate(out['Y']).astype(np.int8), M=np.concatenate(out['M']).astype(np.int8),
                            G=np.concatenate(out['G']).astype(np.int32), Gk=np.concatenate(out['Gk']),
                            Qs=np.concatenate(out['Qs']), blocks=np.array(blocks),
                            pv_blocks=np.array(pv_blocks))
        s = {k: v for k, v in stats.items() if not isinstance(v, list)}
        s.update(rows=int(sum(len(y) for y in out['Y'])), nc_median=float(np.median(stats['nc'])) if stats['nc'] else 0,
                 minutes=round((time.time() - t0) / 60, 1), final=final, args=vars(a))
        json.dump(s, open(a.out.replace('.npz', '_stats.json'), 'w'), indent=2)

    for b0 in range(0, len(mine), a.batch):
        if time.time() - t0 > a.hours * 3600:
            E.log('time budget reached; stopping'); break
        recs, info = [], []
        for q in mine[b0:b0 + a.batch]:
            g, q2, c1 = pick(q)
            if g is None: stats['skipped'] += 1; continue
            p = int(k2i[q]); stats['queries'] += 1
            for M_, rows, kw in ((0, c1, dict(excl_rows=c1)), (1, q2, dict(excl_p=p))):
                if rows is None: stats['c1_skipped'] += 1; continue
                qq = query(rows)
                r = E.molecule_record(L, I, fpm, q, *qq[:5], fams=qq[5], **kw)
                recs.append(r); info.append((q, M_, g))
        E.compute_frag(recs, a.workers)
        for r, (q, M_, g) in zip(recs, info):
            if not len(r['cand']): stats['no_positive'] += 1; continue
            y = (E.POOL['keys'][r['cand']] == q).astype(np.int8)
            if not y.any(): stats['no_positive'] += 1; continue
            Xp = E.features(r, pv_blocks, True); Xo = E.features(r, blocks, False)
            stats['nc'].append(len(y)); stats['sims'] += 1
            keep = np.arange(len(y))
            if len(y) > a.cap:
                neg = np.where(y == 0)[0]
                keep = np.sort(np.concatenate([np.where(y == 1)[0], rng.choice(neg, a.cap - int(y.sum()), replace=False)]))
            n = len(keep)
            out['X'].append(Xp[keep]); out['X_ours'].append(Xo[keep]); out['Y'].append(y[keep])
            out['M'].append(np.full(n, M_)); out['G'].append(np.full(n, gid[q])); out['Gk'].append(np.full(n, q, dtype='<U14'))
            out['Qs'].append(np.full(n, g[:16], dtype='<U16'))
        save()
        E.log(f'batch {b0 // a.batch + 1}: queries {stats["queries"]}, sims {stats["sims"]}, '
              f'rows {sum(len(y) for y in out["Y"]):,}, no-positive {stats["no_positive"]}, c1-skipped {stats["c1_skipped"]}')
    save(final=True)
    E.log(f'done -> {a.out}')


if __name__ == '__main__':
    main()
