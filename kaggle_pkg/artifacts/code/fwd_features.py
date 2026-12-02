"""Forward-model (structure -> MS/MS) features for the top-K first-stage candidates of each molecule.

ICEBERG 2.1 (ms-pred, MassSpecGym `msg_all` weights) predicts a spectrum for every (candidate SMILES, adduct,
5 eV CE bucket) needed by the molecule's query spectra; each prediction is compared with the query spectrum by the
same sqrt-intensity cosine as the library features (scripts/baseline/features.py: BIN = 0.01 Da, query smeared
+-1 bin, common.preprocess on both sides, i.e. peaks above precursor - 0.5 dropped, top 64, 1 % floor).

Supported query adducts: [M+H]+, [M+Na]+; [M+NH4]+ and [M-H2O+H]+ spectra are scored against the [M+H]+
prediction (proxies, flagged in fwd_n_cov_proxy); everything else (negative mode, [M+K]+, ...) is skipped.
Spectra without a collision energy use --ce-default (holdout public-library rows only; the real test has CE).

Output (one row per top-K candidate, NaN = not covered / not predicted):
  fwd_cos_max, fwd_cos_mean   over the molecule's covered spectra
  fwd_n_cov, fwd_n_cov_proxy  number of covered spectra (all / proxy-adduct ones)
  fwd_cos_z, fwd_cos_rk       z-score and rank (1 = best) of fwd_cos_mean within the molecule's top-K
Predictions run in a subprocess (kaggle_pkg/fwd_models/fwd_predict.py: own RDKit 2025.03 site dir, GPU, time budget,
per-chunk checkpoints; re-running with the same --work resumes).

  python scripts/baseline/fwd_features.py --feats feats.parquet --queries data/holdout/test.parquet --holdout \
      --smiles-src data/train.parquet data/external_rebuilt/coconut/coconut.parquet ... \
      --fwd-pkg kaggle_pkg/fwd_models --work /tmp/fwd --out fwd_feats.parquet --topk 60 --budget 7200
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import features as fe  # noqa: E402
from common import preprocess  # noqa: E402

ADDUCT_MAP = {'[M+H]+': '[M+H]+', '[M+Na]+': '[M+Na]+', '[M+NH4]+': '[M+H]+', '[M-H2O+H]+': '[M+H]+'}
PROXY = {'[M+NH4]+', '[M-H2O+H]+'}
CE_BUCKET = 5.0
FWD_COLS = ['fwd_cos_max', 'fwd_cos_mean', 'fwd_n_cov', 'fwd_n_cov_proxy', 'fwd_cos_z', 'fwd_cos_rk']
T0 = time.time()


def log(msg):
    print(f'[fwd_features {time.time() - T0:7.0f}s] {msg}', flush=True)


# ---------------------------------------------------------------------------------------------------------------
def top_k(F, k):
    F = F.copy()
    F['first_rank'] = F.groupby('molecule_id', sort=False).model_score.rank(ascending=False, method='first')
    return F[F.first_rank <= k].sort_values(['molecule_id', 'first_rank']).reset_index(drop=True)


def attach_smiles(T, tag=None, sources=(), work_root=None):
    """stage2.ensure_smiles logic (feature-table smiles, else cands.parquet of the tag by cand_id), then ik14 lookup
    in --smiles-src tables (train.parquet / COCONUT / LOTUS / PubChem parts) for whatever is still missing."""
    if 'smiles' not in T:
        T['smiles'] = None
    miss = T.smiles.isna()
    if miss.any() and tag and 'cand_id' in T:
        from common import WORK
        f = (Path(work_root) if work_root else WORK) / tag / 'cands.parquet'
        if f.exists():
            c = pd.read_parquet(f, columns=['cand_id', 'smiles'])
            T.loc[miss, 'smiles'] = T.loc[miss, 'cand_id'].map(dict(zip(c.cand_id, c.smiles)))
            log(f'smiles from {f}: {int(miss.sum() - T.smiles.isna().sum())} rows')
    files = []
    for s in sources:
        files += sorted(glob.glob(os.path.join(s, '*.parquet'))) if os.path.isdir(s) else [s]
    if T.smiles.isna().any() and files:
        import pyarrow.compute as pc
        import pyarrow.parquet as pq
        need = set(T.loc[T.smiles.isna(), 'ik14'])
        found = {}
        for f in files:
            if not need:
                break
            names = pq.read_schema(f).names
            ik = 'ik14' if 'ik14' in names else ('inchikey14' if 'inchikey14' in names else None)
            sm = 'smiles' if 'smiles' in names else ('normalized_smiles' if 'normalized_smiles' in names else None)
            if ik is None or sm is None:
                continue
            t = pq.read_table(f, columns=[ik, sm])
            t = t.filter(pc.is_in(t[ik], value_set=__import__('pyarrow').array(sorted(need))))
            if t.num_rows:
                d = t.to_pandas().drop_duplicates(ik)
                found.update(dict(zip(d[ik], d[sm])))
                need -= set(d[ik])
        m = T.smiles.isna()
        T.loc[m, 'smiles'] = T.loc[m, 'ik14'].map(found)
        log(f'smiles by ik14 from {len(files)} source files: {len(found)} structures; still missing {len(need)}')
    if T.smiles.isna().any():
        log(f'WARNING: {int(T.smiles.isna().sum())} top-K rows without SMILES (no forward features)')
    return T


def build_queries(queries, mols, holdout_fix, ce_default):
    fe.HOLDOUT_FIX = holdout_fix
    raw = queries[queries.molecule_id.isin(set(mols)) & queries.adduct.isin(ADDUCT_MAP)]
    q = fe.prepare_queries(raw)
    q = q[q.mz.apply(len) >= 3].copy()
    inst = dict(zip(raw.spectrum_id, raw.instrument_type))
    q['instrument'] = q.spectrum_id.map(inst)
    q['ce_missing'] = q.ce.isna()
    q['ce_used'] = q.ce.fillna(ce_default)
    q['ce_bucket'] = (np.round(q.ce_used / CE_BUCKET) * CE_BUCKET).clip(lower=CE_BUCKET)
    q['p_adduct'] = q.adduct.map(ADDUCT_MAP)
    q['proxy'] = q.adduct.isin(PROXY)
    q['p_inst'] = np.where(q.instrument.astype(str).str.lower().str.contains('orbitrap|q exactive|hcd'),
                           'Orbitrap', 'QTOF')
    return q.reset_index(drop=True)


def build_jobs(T, q, mol_order):
    """Unique (smiles, adduct, CE bucket, instrument) jobs, in molecule-priority order then candidate rank."""
    qc = q[['molecule_id', 'p_adduct', 'ce_bucket', 'p_inst']].drop_duplicates()
    pairs = T[['molecule_id', 'first_rank', 'smiles']].dropna().merge(qc, on='molecule_id')
    pairs['mo'] = pairs.molecule_id.map({m: i for i, m in enumerate(mol_order)})
    pairs = pairs.sort_values(['mo', 'first_rank'])
    jobs = pairs.drop_duplicates(['smiles', 'p_adduct', 'ce_bucket', 'p_inst'])[
        ['smiles', 'p_adduct', 'ce_bucket', 'p_inst']].reset_index(drop=True)
    jobs.columns = ['smiles', 'adduct', 'ce', 'instrument']
    jobs.insert(0, 'job_id', np.arange(len(jobs), dtype=np.int64))
    return jobs, len(pairs)


def run_predictions(jobs, a):
    work = Path(a.work)
    work.mkdir(parents=True, exist_ok=True)
    jf = work / 'jobs.parquet'
    if jf.exists():
        old = pd.read_parquet(jf)
        same = len(old) == len(jobs) and (old[['smiles', 'adduct', 'ce', 'instrument']].values ==
                                          jobs[['smiles', 'adduct', 'ce', 'instrument']].values).all()
        if not same:       # different job list -> previous predictions keyed by job_id are invalid
            log('job list changed; clearing previous predictions')
            for f in (work / 'preds').glob('part_*.parquet'):
                f.unlink()
    jobs.to_parquet(jf, index=False)
    cmd = [a.python, str(Path(a.fwd_pkg) / 'fwd_predict.py'), '--jobs', str(jf), '--out', str(work / 'preds'),
           '--budget', str(a.budget), '--chunk', str(a.chunk), '--bs', str(a.bs), '--site', a.site,
           '--model', a.model]
    if a.device:
        cmd += ['--device', a.device]
    if a.any_rdkit:
        cmd += ['--any-rdkit']
    log('running ' + ' '.join(cmd))
    t = time.time()
    r = subprocess.run(cmd, env={**os.environ, 'PYTHONUNBUFFERED': '1'})
    log(f'fwd_predict exit code {r.returncode} ({time.time() - t:.0f}s)')
    parts = sorted((work / 'preds').glob('part_*.parquet'))
    P = pd.concat([pd.read_parquet(f) for f in parts], ignore_index=True) if parts else \
        pd.DataFrame({'job_id': [], 'ok': [], 'mz': [], 'it': []})
    meta = {}
    if (work / 'preds' / 'meta.json').exists():
        meta = json.loads((work / 'preds' / 'meta.json').read_text())
    return P, meta


def score(T, q, jobs, P, pred_floor=0.01):
    """Cosine of every (top-K candidate, covered query spectrum) pair."""
    key = {(sm, ad, float(ce), ins): int(j) for j, sm, ad, ce, ins in
           zip(jobs.job_id, jobs.smiles, jobs.adduct, jobs.ce, jobs.instrument)}
    P = P[P.ok.astype(bool)]
    pred = {int(j): (np.asarray(m, np.float64), np.asarray(i, np.float64)) for j, m, i in zip(P.job_id, P.mz, P.it)}
    rows = []
    qg = {m: g for m, g in q.groupby('molecule_id', sort=False)}
    for mid, tg in T.groupby('molecule_id', sort=False):
        g = qg.get(mid)
        if g is None:
            continue
        Q = np.stack([fe.query_vector(m, i) for m, i in zip(g.mz, g.it)], 1)        # NBINS x nq
        for r in tg.drop_duplicates('ik14').itertuples(index=False):
            if not isinstance(r.smiles, str):
                continue
            for s, qs in enumerate(g.itertuples(index=False)):
                jid = key.get((r.smiles, qs.p_adduct, float(qs.ce_bucket), qs.p_inst))
                if jid is None or jid not in pred:
                    continue
                pm, pi = pred[jid]
                sm, si = preprocess(pm, pi, qs.prec, rel_floor=pred_floor)
                if sm.size == 0:
                    c = 0.0
                else:
                    b = np.minimum((sm / fe.BIN).round().astype(np.int64), fe.NBINS - 1)
                    c = float((Q[b, s] * si).sum())
                rows.append((mid, r.ik14, qs.spectrum_id, qs.adduct, bool(qs.proxy), bool(qs.ce_missing), c))
    return pd.DataFrame(rows, columns=['molecule_id', 'ik14', 'spectrum_id', 'adduct', 'proxy', 'ce_missing',
                                       'fwd_cos'])


def aggregate(T, pairs):
    keys = ['molecule_id', 'ik14']
    if len(pairs):
        agg = pairs.groupby(keys, sort=False).agg(fwd_cos_max=('fwd_cos', 'max'), fwd_cos_mean=('fwd_cos', 'mean'),
                                                   fwd_n_cov=('fwd_cos', 'size'), fwd_n_cov_proxy=('proxy', 'sum'))
        agg = agg.reset_index()
    else:
        agg = pd.DataFrame(columns=keys + FWD_COLS[:4])
    cols = keys + (['cand_id'] if 'cand_id' in T else []) + ['first_rank']
    out = T[cols].merge(agg, on=keys, how='left')
    g = out.groupby('molecule_id', sort=False).fwd_cos_mean
    mu, sd = g.transform('mean'), g.transform('std')
    out['fwd_cos_z'] = (out.fwd_cos_mean - mu) / sd.where(sd > 1e-9)
    out['fwd_cos_rk'] = g.rank(ascending=False, method='min')
    for c in ('fwd_n_cov', 'fwd_n_cov_proxy'):
        out[c] = out[c].astype(float)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--feats', required=True, help='first-stage table: molecule_id, ik14, model_score[, cand_id, smiles]')
    ap.add_argument('--queries', required=True, help='query spectra (test.parquet layout)')
    ap.add_argument('--holdout', action='store_true', help='holdout queries: apply the enveda electron fix')
    ap.add_argument('--tag', default=None, help='data/work/<tag>/cands.parquet for cand_id -> smiles')
    ap.add_argument('--work-root', default=None)
    ap.add_argument('--smiles-src', nargs='*', default=[], help='parquet files / dirs with ik14(+inchikey14) + smiles')
    ap.add_argument('--fwd-pkg', required=True, help='dir with fwd_predict.py (casmi26-fwd-models)')
    ap.add_argument('--python', default=sys.executable)
    ap.add_argument('--site', default='/tmp/fwd_site')
    ap.add_argument('--work', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--topk', type=int, default=60)
    ap.add_argument('--budget', type=float, default=3600)
    ap.add_argument('--chunk', type=int, default=2000)
    ap.add_argument('--bs', type=int, default=64)
    ap.add_argument('--device', default=None)
    ap.add_argument('--ce-default', type=float, default=35.0)
    ap.add_argument('--priority-col', default=None, help='molecule-level column; ascending = predicted first')
    ap.add_argument('--max-mols', type=int, default=0, help='debug: first N molecules only')
    ap.add_argument('--any-rdkit', action='store_true')
    ap.add_argument('--model', default='iceberg', choices=['iceberg', 'glacier'],
                    help='glacier: MSG checkpoint declares [M+H]+ only ([M+Na]+ spectra skipped)')
    ap.add_argument('--save-pairs', action='store_true')
    a = ap.parse_args()

    F = pd.read_parquet(a.feats)
    if a.max_mols:
        F = F[F.molecule_id.isin(F.molecule_id.drop_duplicates().head(a.max_mols))]
    T = top_k(F, a.topk)
    del F
    log(f'top-{a.topk}: {len(T)} rows, {T.molecule_id.nunique()} molecules')
    T = attach_smiles(T, a.tag, a.smiles_src, a.work_root)
    q = build_queries(pd.read_parquet(a.queries), T.molecule_id.unique(), a.holdout, a.ce_default)
    if a.model == 'glacier':
        q = q[q.p_adduct == '[M+H]+'].reset_index(drop=True)
    log(f'covered query spectra: {len(q)} ({int(q.proxy.sum())} proxies, {int(q.ce_missing.sum())} without CE) '
        f'in {q.molecule_id.nunique()} molecules')
    mols = T.molecule_id.drop_duplicates()
    if a.priority_col and a.priority_col in T:
        pr = T.groupby('molecule_id')[a.priority_col].first()
        mols = pr.sort_values(kind='stable').index
    jobs, n_pairs = build_jobs(T, q, list(mols))
    log(f'{len(jobs)} unique prediction jobs ({n_pairs} candidate x condition pairs before dedup)')
    P, meta = run_predictions(jobs, a)
    log(f'predictions: {len(P)} returned, {int(P.ok.sum()) if len(P) else 0} non-empty')
    pairs = score(T, q, jobs, P)
    out = aggregate(T, pairs)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    w = out.drop(columns=['first_rank'])
    if a.model == 'glacier':      # keep ICEBERG and GLACIER columns distinct: fwd_gl_cos_max, ...
        w = w.rename(columns={c: c.replace('fwd_', 'fwd_gl_', 1) for c in FWD_COLS})
    w.to_parquet(a.out, index=False)
    if a.save_pairs:
        pairs.to_parquet(Path(a.out).with_name(Path(a.out).stem + '_pairs.parquet'), index=False)
    cov_m = out.groupby('molecule_id').fwd_n_cov.max().gt(0)
    summ = {
        'model': a.model, 'topk': a.topk, 'molecules': int(out.molecule_id.nunique()), 'rows': int(len(out)),
        'molecules_with_coverage': int(cov_m.sum()), 'molecule_coverage': round(float(cov_m.mean()), 4),
        'candidate_coverage': round(float(out.fwd_n_cov.gt(0).mean()), 4),
        'query_spectra_covered': int(len(q)), 'proxy_spectra': int(q.proxy.sum()),
        'spectra_without_ce': int(q.ce_missing.sum()), 'jobs': int(len(jobs)), 'pairs_before_dedup': int(n_pairs),
        'predictions_done': int(len(P)), 'predictions_nonempty': int(P.ok.sum()) if len(P) else 0,
        'predict_status': meta.get('status'), 'predict_sec_per_1k': meta.get('sec_per_1k'),
        'predict_elapsed_sec': meta.get('elapsed_sec'), 'env': meta.get('env'),
        'total_sec': round(time.time() - T0, 1),
    }
    Path(a.out).with_suffix('.json').write_text(json.dumps(summ, indent=1))
    log(json.dumps(summ))


if __name__ == '__main__':
    main()
