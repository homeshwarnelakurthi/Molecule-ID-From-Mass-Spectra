"""Stage-2 re-ranker on the top-K candidates of the first-stage LambdaRank (ranker.py).

Inputs per top-K candidate (K = 300 by default):
  * first-stage signals: model_score, its gap / z / rank within the molecule, fp_ll(_z), lib_max, |ppm|, tier flags
  * MetFrag-lite fragment-explanation features (scripts/features/frag.py; neutral-loss features dropped)
  * analog features (scripts/class3/analog.py + analog_auc.py): mass-independent modified-cosine search of the
    molecule's spectra against the reference library (the SAME library the first stage uses: tag 'holdout' = strict
    exclusions on the holdout, 'full' on the real test); per candidate max / mcos-weighted Tanimoto to the top-10
    hit structures. No generated (class-3) candidates are added here.
A second LambdaRank scores them; the final order per molecule is the top-K re-ordered by the stage-2 score followed
by the remaining candidates in first-stage order (rank.write_submission then dedupes by ik14 and keeps <= 25).

Feature sets ('variants'): frag = base + frag;  frag_analog = base + frag + analog;  analog = base + analog.

Holdout (OOF first-stage table from `ranker.py cv`: model_score + fold + smiles):
  python -I stage2.py cv  --tag holdout --feats feats_holdout_pc_fp_oof.parquet --holdout-fix --k 300 \
         --variants frag,frag_analog --sub-prefix /kaggle/working/oof_stage2
     -> <tag>/stage2_feats_top<K>.parquet (frag + analog feature cache), <tag>/stage2_oof_<variant>.parquet,
        <sub-prefix>_<variant>.csv submissions
  python -I stage2.py fit --tag holdout --feats feats_holdout_pc_fp_oof.parquet --holdout-fix --k 300 \
         --variants frag,frag_analog          -> <tag>/stage2_<variant>.txt (reuses the cache)
Unlabeled table (real test; run_pipeline.py --stage2 MODEL):
  F = stage2.predict(F_with_model_score, queries_df, model_path, k=300, holdout_fix=False, tag='full')
  -> adds stage2_score (NaN below K) and final_score (sort key). The model's own feature list decides whether the
     analog search runs.

holdout_fix: holdout spectra still carry the enveda +1-electron offset (True); the real test is corrected (False).
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
for _d in ('features', 'class3'):                   # repo layout; on Kaggle all code is flat in one directory
    if (HERE.parent / _d).is_dir():
        sys.path.append(str(HERE.parent / _d))
import features as fe  # noqa: E402
import frag  # noqa: E402
from common import DATA, WORK  # noqa: E402

FRAG_RAW = ['frag_ei', 'frag_ei2', 'frag_np', 'frag_top10', 'frag_score', 'frag_nfrag', 'frag_dens', 'frag_ei_x']
FRAG_REL = ['frag_ei', 'frag_ei2', 'frag_score', 'frag_ei_x', 'frag_top10', 'frag_np']   # + _rk / _gap
FRAG = FRAG_RAW + [f'{c}_rk' for c in FRAG_REL] + [f'{c}_gap' for c in FRAG_REL]
AN_RAW = ['an_tc_max', 'an_tc_w', 'an_tc_mod', 'an_tc_avg', 'an_top_mcos', 'an_n_mod', 'an_n_hits']
AN = AN_RAW + ['an_tc_w_rk', 'an_tc_w_gap', 'an_tc_max_gap']
BASE = ['model_score', 'ms_gap', 'ms_z', 'orig_rank', 'fp_ll', 'fp_ll_z', 'fp_gap', 'lib_max', 'mol_lib_best',
        'abs_ppm', 'in_pubchem', 'in_coconut', 'in_lotus', 'in_train', 'n_cands']
# same-formula (isomer) context: candidates of one molecule with identical exact mass share a formula; rank / gap of
# the evidence WITHIN that group, the group's standing, training-structure flags and the timsTOF mass offset
ISO_REL = ['model_score', 'fp_ll', 'frag_ei', 'frag_score', 'frag_ei_x', 'frag_top10', 'an_tc_w', 'lib_max']
ISO = (['iso_n', 'iso_lead_grp', 'iso_grp_rank', 'iso_grp_best_ms_gap', 'iso_train_in_grp', 'iso_train_only',
        'ppm_cal'] + [f'{c}_irk' for c in ISO_REL] + [f'{c}_igap' for c in ISO_REL])
VARIANTS = {'frag': BASE + FRAG, 'frag_analog': BASE + FRAG + AN, 'analog': BASE + AN,
            'frag_analog_iso': BASE + FRAG + AN + ISO}
# forward-model (structure -> spectrum) agreement on the first-stage top-60 (fwd_features.py; ICEBERG / GLACIER
# MassSpecGym checkpoints): cosine of predicted vs observed spectra, max / mean / coverage / z / rank in the molecule
FWD_ICE = ['fwd_cos_max', 'fwd_cos_mean', 'fwd_n_cov', 'fwd_cos_z', 'fwd_cos_rk']
FWD_GL = ['gl_cos_max', 'gl_cos_mean', 'gl_n_cov', 'gl_cos_z', 'gl_cos_rk']
FWD = FWD_ICE + FWD_GL + ['fwd_ens_z']
VARIANTS['frag_analog_fwd'] = BASE + FRAG + AN + FWD
# PubChem popularity prior (scripts/data/build_pubchem_pop.py): pop = ln(1+#substance deposits) + ln(1+#PubMed ids).
# The Kaggle table lists only structures with n_sid > 1 or n_pmid > 0 or n_patent > 0; any other PubChem structure has
# n_sid = 1 (pop = ln 2) and anything outside PubChem has 0 (known through the candidate's in_pubchem flag).
POP = ['pop']
VARIANTS['frag_analog_fwd_pop'] = BASE + FRAG + AN + FWD + POP
PARAMS = dict(objective='lambdarank', metric='map', eval_at=[25], learning_rate=0.03, num_leaves=15,
              min_data_in_leaf=50, feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1,
              lambdarank_truncation_level=25, verbose=-1, seed=0, num_threads=4)
ROUNDS = 300
DEFAULT_K = 300
AN_TOP = 10


def log(msg):
    print(msg, flush=True)


# ------------------------------------------------------------------------------------------------ top-K table
def topk(F, k):
    """Top-k rows per molecule by first-stage model_score (stable sort), with orig_rank and '_row' = position in F."""
    F = F.assign(_row=np.arange(len(F)))
    F = F.sort_values(['molecule_id', 'model_score'], ascending=[True, False], kind='stable')
    F['orig_rank'] = F.groupby('molecule_id').cumcount() + 1
    return F[F.orig_rank <= k].reset_index(drop=True)


def ensure_smiles(T, tag):
    if 'smiles' in T and T.smiles.notna().all():
        return T
    cands = pd.read_parquet(WORK / tag / 'cands.parquet', columns=['cand_id', 'smiles'])
    fill = T.cand_id.map(dict(zip(cands.cand_id, cands.smiles)))
    T['smiles'] = T['smiles'].fillna(fill) if 'smiles' in T else fill
    miss = T.smiles.isna()
    if miss.any():                      # e.g. PubChem-tier rows without SMILES: unparsable -> NaN / zero features
        log(f'WARNING: {int(miss.sum())} top-K rows without SMILES')
        T.loc[miss, 'smiles'] = '[invalid]'
    return T


def frag_features(T, queries, holdout_fix, workers):
    spec = frag.build_spec(queries, holdout_fix, T.molecule_id.unique())
    X = frag.compute(T[['molecule_id', 'smiles']].reset_index(drop=True), spec, workers)
    return X[FRAG_RAW].reset_index(drop=True)


def analog_features(T, queries, holdout_fix, tag, top=AN_TOP):
    """Modified-cosine analog search (scripts/class3/analog.py) on the first-stage library + Tanimoto features."""
    import analog
    from analog_auc import analog_features as an_feats
    from build_candidates import fp_chunk
    t0 = time.time()
    fe.HOLDOUT_FIX = holdout_fix
    lib = analog.load_lib(tag, cap=6)
    st = pd.read_parquet(WORK / tag / 'structs.parquet', columns=['struct_id', 'smiles', 'M_formula'])
    st = st.set_index('struct_id')
    log(f'analog library {lib[2].shape[0]} spectra ({time.time() - t0:.0f}s)')
    mols = T.molecule_id.unique()
    q = fe.prepare_queries(queries[queries.molecule_id.isin(set(mols))])
    # candidate fingerprints: precomputed for DB-tier rows, on the fly for PubChem-tier rows (cand_id = -1)
    cfp = np.zeros((len(T), 256), np.uint8)
    cid = T.cand_id.to_numpy() if 'cand_id' in T else np.full(len(T), -1)
    has = cid >= 0
    fp_file = WORK / tag / 'cand_fp.npy'
    if has.any() and fp_file.exists():
        cfp[has] = np.load(fp_file, mmap_mode='r')[cid[has]]
    else:
        has[:] = False
    if (~has).any():
        f2, _ = fp_chunk(T.smiles.to_numpy()[~has].tolist())
        cfp[~has] = f2
    out = {c: np.zeros(len(T)) for c in AN_RAW}
    rows_of = T.groupby('molecule_id', sort=False).indices
    hfp_cache = {}
    n_done = 0
    for mid, g in q.groupby('molecule_id', sort=False):
        idx = rows_of.get(mid)
        if idx is None:
            continue
        h = analog.search_molecule(g, lib, pre=300, topk=top)
        n_done += 1
        if h is None or h.empty:
            continue
        h = h.join(st, on='struct_id')
        sids = h.struct_id.to_numpy()
        miss = [s for s in sids if s not in hfp_cache]
        if miss:
            f, ok = fp_chunk(st.smiles.reindex(miss).tolist())
            for s, ff, o in zip(miss, f, ok):
                hfp_cache[s] = ff if o else None
        ok = np.array([hfp_cache[s] is not None for s in sids])
        h = h[ok]
        if h.empty:
            continue
        explained = np.array([bool(analog.match_mods(float(h.M_query.iloc[0] - m), float(h.M_query.iloc[0])))
                              for m in h.M_formula.to_numpy()])
        mc = h.mcos.to_numpy()
        feats = an_feats(cfp[idx], np.stack([hfp_cache[s] for s in h.struct_id]), mc, explained)
        for c, v in feats.items():
            out[c][idx] = v
        out['an_top_mcos'][idx] = mc.max()
        out['an_n_mod'][idx] = explained.sum()
        out['an_n_hits'][idx] = len(h)
        if n_done % 200 == 0:
            log(f'  analog: {n_done} molecules ({time.time() - t0:.0f}s)')
    log(f'analog features: {n_done} molecules in {time.time() - t0:.0f}s')
    return pd.DataFrame(out)


def add_stage2_derived(T):
    T = T.copy()
    for c in ['in_pubchem', 'in_coconut', 'in_lotus', 'in_train']:
        if c not in T:
            T[c] = np.nan
        T[c] = T[c].astype(float)
    g = T.groupby('molecule_id')
    T['ms_gap'] = g.model_score.transform('max') - T.model_score
    T['ms_z'] = (T.model_score - g.model_score.transform('mean')) / (g.model_score.transform('std').fillna(0) + 1e-6)
    T['abs_ppm'] = T.mass_ppm.abs()
    T['mol_lib_best'] = g.lib_max.transform('max')
    T['fp_gap'] = g.fp_ll.transform('max') - T.fp_ll
    if 'frag_ei' in T:
        for c in FRAG_REL:
            T[c + '_rk'] = g[c].rank(ascending=False, pct=True)
            T[c + '_gap'] = g[c].transform('max') - T[c]
    if 'an_tc_w' in T:
        T['an_tc_w_rk'] = g.an_tc_w.rank(ascending=False, pct=True)
        T['an_tc_w_gap'] = g.an_tc_w.transform('max') - T.an_tc_w
        T['an_tc_max_gap'] = g.an_tc_max.transform('max') - T.an_tc_max
    T = add_iso(T)
    for c in BASE + FRAG + AN + ISO + FWD + POP:
        if c in T:
            T[c] = T[c].astype(float)
    return T


def add_iso(T):
    """Formula-group (isomer) features. Group = same molecule and same candidate exact mass (mass_ppm to 1e-3 ppm,
    i.e. identical formula); isomers are exactly the candidates the first stage cannot separate by mass."""
    T = T.copy()
    T['_grp'] = T.molecule_id.astype(str) + '|' + T.mass_ppm.round(3).astype(str)
    g = T.groupby('_grp')
    T['iso_n'] = g.ik14.transform('size').astype(float)
    for c in ISO_REL:
        if c in T:
            v = T[c].astype(float)
            T[c + '_irk'] = v.groupby(T._grp).rank(ascending=False, pct=True)
            T[c + '_igap'] = v.groupby(T._grp).transform('max') - v
    best = g.model_score.transform('max')
    mol_best = T.groupby('molecule_id').model_score.transform('max')
    T['iso_lead_grp'] = (best >= mol_best).astype(float)
    T['iso_grp_best_ms_gap'] = mol_best - best
    gb = T.groupby(['molecule_id', '_grp']).model_score.max().rename('_gb').reset_index()
    gb['iso_grp_rank'] = gb.groupby('molecule_id')._gb.rank(ascending=False, method='min')
    T = T.merge(gb[['_grp', 'iso_grp_rank']], on='_grp', how='left')
    tr = T.in_train.fillna(0).astype(float)
    T['iso_train_in_grp'] = tr.groupby(T._grp).transform('max')
    T['iso_train_only'] = tr * (1 - T.in_pubchem.fillna(0).astype(float))
    T['ppm_cal'] = (T.mass_ppm + 1.5).abs()          # timsTOF: true mass sits at about -1.5 ppm
    return T.drop(columns='_grp')


def build_table(F, queries, k, holdout_fix, workers, tag, cache=None, want_frag=True, want_analog=True, fwd=None, pop=None):
    """Top-K table with stage-2 features. cache: parquet of raw frag/analog columns aligned with topk(F, k)."""
    T = ensure_smiles(topk(F, k), tag)
    key = T[['molecule_id', 'ik14', 'orig_rank']].reset_index(drop=True)
    C = None
    if cache is not None and Path(cache).exists():
        C = pd.read_parquet(cache)
        if not (len(C) == len(T) and (C.ik14.to_numpy() == T.ik14.to_numpy()).all()
                and (C.molecule_id.to_numpy() == T.molecule_id.to_numpy()).all()):
            log(f'cache {cache} does not match the top-{k} table; recomputing')
            C = None
        else:
            log(f'stage-2 features from cache {cache}')
    C = key.copy() if C is None else C.reset_index(drop=True)
    dirty = False
    if want_frag and 'frag_ei' not in C:
        C = pd.concat([C, frag_features(T, queries, holdout_fix, workers)], axis=1)
        dirty = True
    if want_analog and 'an_tc_w' not in C:
        C = pd.concat([C, analog_features(T, queries, holdout_fix, tag)], axis=1)
        dirty = True
    if dirty and cache is not None:
        C.to_parquet(cache, index=False)
    extra = [c for c in C.columns if c in FRAG_RAW or c in AN_RAW]
    T = pd.concat([T.reset_index(drop=True), C[extra]], axis=1)
    if fwd:
        T = add_fwd(T, fwd)
    if pop is not None:
        T = add_pop(T, pop)
    return add_stage2_derived(T)


def add_pop(T, pop):
    """pop feature. `pop`: path of the popularity table (parquet with ik14, n_sid, n_pmid[, n_patent]) or a DataFrame.
    Only the rows of the candidates in T are read; rows meeting the table filter keep their counts, the rest default."""
    import pyarrow as pa
    import pyarrow.dataset as pads
    T = T.copy()
    need = pa.array(sorted(set(T.ik14)))
    if isinstance(pop, pd.DataFrame):
        P = pop[pop.ik14.isin(set(T.ik14))]
    else:
        P = pads.dataset(str(pop)).to_table(columns=['ik14', 'n_sid', 'n_pmid'],
                                            filter=pads.field('ik14').isin(need)).to_pandas()
    P = P.drop_duplicates('ik14').set_index('ik14')
    sid = T.ik14.map(P.n_sid)
    pmid = T.ik14.map(P.n_pmid)
    known = sid.notna()
    inpc = T.in_pubchem.fillna(0).astype(float) if 'in_pubchem' in T else 0.0
    T['pop'] = np.where(known, np.log1p(sid.fillna(0)) + np.log1p(pmid.fillna(0)), np.log(2.0) * inpc)
    log(f'popularity prior: {int(known.sum())} of {len(T)} candidate rows in the table')
    return T


def add_fwd(T, paths):
    """Merge forward-model feature files (fwd_features.py output; GLACIER columns fwd_gl_* -> gl_*).
    Candidates outside the forward top-K or without covered spectra stay NaN."""
    n = len(T)
    for p in paths:
        X = pd.read_parquet(p).drop(columns=['cand_id', 'first_rank', 'fwd_n_cov_proxy', 'fwd_gl_n_cov_proxy',
                                             'cand_in_msg'], errors='ignore')
        X = X.rename(columns=lambda c: c.replace('fwd_gl_', 'gl_')).drop_duplicates(['molecule_id', 'ik14'])
        T = T.drop(columns=[c for c in X.columns if c in T and c not in ('molecule_id', 'ik14')])
        T = T.merge(X, on=['molecule_id', 'ik14'], how='left')
    assert len(T) == n
    for c in FWD:
        if c not in T and c != 'fwd_ens_z':
            T[c] = np.nan
    T['fwd_ens_z'] = T[['fwd_cos_z', 'gl_cos_z']].mean(1)
    log(f'forward-model features: {int(T.fwd_cos_mean.notna().sum())} ICEBERG / {int(T.gl_cos_mean.notna().sum())} '
        f'GLACIER covered rows of {n}')
    return T


def final_order(F, T, s2):
    """F: full first-stage table; T: top-K table (with _row, orig_rank); s2: stage-2 scores for T.
    final_score: top-K -> 1e6 - stage-2 position (always above the rest); others -> -first-stage rank."""
    F = F.copy()
    full_rank = F.groupby('molecule_id').model_score.rank(ascending=False, method='first').to_numpy()
    final = -full_rank.astype(float)
    stage2 = np.full(len(F), np.nan)
    rows = T._row.to_numpy()
    stage2[rows] = s2
    Tk = pd.DataFrame({'molecule_id': T.molecule_id.to_numpy(), 's': s2, 'r': T.orig_rank.to_numpy()})
    Tk = Tk.sort_values(['molecule_id', 's', 'r'], ascending=[True, False, True], kind='stable')
    Tk['pos'] = Tk.groupby('molecule_id').cumcount() + 1
    final[rows[Tk.index.to_numpy()]] = 1e6 - Tk.pos.to_numpy()
    F['stage2_score'] = stage2
    F['final_score'] = final
    return F


# ------------------------------------------------------------------------------------------------ model
def _labels(T):
    sol = pd.read_csv(DATA / 'holdout/solution_meta.csv')[['molecule_id', 'ik14', 'fold']]
    key = set(zip(sol.molecule_id, sol.ik14))
    T['y'] = [int((m, k) in key) for m, k in zip(T.molecule_id, T.ik14)]
    if 'fold' not in T:
        T = T.merge(sol[['molecule_id', 'fold']], on='molecule_id', how='left')
    return T


def fit_model(T, cols, rounds=ROUNDS):
    import lightgbm as lgb
    T = T.sort_values(['molecule_id', 'orig_rank'], kind='stable')
    T = T[T.groupby('molecule_id').y.transform('max') > 0]
    ds = lgb.Dataset(T[cols], T.y, group=T.groupby('molecule_id', sort=False).size().to_numpy())
    return lgb.train(PARAMS, ds, num_boost_round=rounds)


LAST_TABLE = None


def predict(F, queries, model_path, k=DEFAULT_K, holdout_fix=False, workers=4, tag='full', cache=None, fwd=None, pop=None):
    """Unlabeled first-stage table (with model_score) -> same table + stage2_score + final_score."""
    import lightgbm as lgb
    t0 = time.time()
    bst = lgb.Booster(model_file=str(model_path))
    cols = bst.feature_name()
    T = build_table(F, queries, k, holdout_fix, workers, tag, cache,
                    want_frag=any(c.startswith('frag_') for c in cols),
                    want_analog=any(c.startswith('an_') for c in cols),
                    fwd=fwd if any(c in FWD for c in cols) else None,
                    pop=pop if 'pop' in cols else None)
    s2 = bst.predict(T[cols])
    global LAST_TABLE
    LAST_TABLE = T                       # top-K feature table, read by gen_tier3 (class-3 detector evidence)
    log(f'stage 2 ({Path(model_path).name}, {len(cols)} features): {len(T)} top-{k} candidates, '
        f'{T.molecule_id.nunique()} molecules ({time.time() - t0:.0f}s)')
    return final_order(F, T, s2)


# ------------------------------------------------------------------------------------------------ CLI
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['cv', 'fit', 'predict'])
    ap.add_argument('--tag', required=True)
    ap.add_argument('--feats', required=True, help='first-stage table with model_score (OOF table for cv/fit)')
    ap.add_argument('--queries', default=str(DATA / 'holdout/test.parquet'))
    ap.add_argument('--holdout-fix', action='store_true', help='holdout spectra: undo the enveda electron offset')
    ap.add_argument('--k', type=int, default=DEFAULT_K)
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--rounds', type=int, default=ROUNDS)
    ap.add_argument('--variants', default='frag,frag_analog', help=f'comma list of {list(VARIANTS)}')
    ap.add_argument('--model', default='stage2_frag_analog.txt', help='predict: model (path or name in <tag>)')
    ap.add_argument('--cache', default=None, help='feature cache parquet (default <tag>/stage2_feats_top<K>.parquet)')
    ap.add_argument('--limit-mols', type=int, default=0, help='debug: first N molecules only')
    ap.add_argument('--sub-prefix', default=None, help='cv/predict: write <prefix>_<variant>.csv submissions')
    a = ap.parse_args()
    out = WORK / a.tag
    F = pd.read_parquet(out / a.feats)
    if a.limit_mols:
        F = F[F.molecule_id.isin(F.molecule_id.drop_duplicates().head(a.limit_mols))].reset_index(drop=True)
    lim = f'_lim{a.limit_mols}' if a.limit_mols else ''
    cache = Path(a.cache) if a.cache else out / f'stage2_feats_top{a.k}{lim}.parquet'
    Q = pd.read_parquet(a.queries)
    variants = [v for v in a.variants.split(',') if v]
    assert all(v in VARIANTS for v in variants), variants
    subs = {}
    if a.cmd == 'predict':
        mp = Path(a.model) if Path(a.model).exists() else out / a.model
        F = predict(F, Q, mp, a.k, a.holdout_fix, a.workers, a.tag, cache)
        F.drop(columns=['smiles'], errors='ignore').to_parquet(out / (Path(a.feats).stem + '_stage2.parquet'),
                                                              index=False)
        subs[Path(mp).stem] = F
    else:
        need = set(sum((VARIANTS[v] for v in variants), []))
        T = _labels(build_table(F, Q, a.k, a.holdout_fix, a.workers, a.tag, cache,
                                want_frag=bool(need & set(FRAG)), want_analog=bool(need & set(AN))))
        log(f'top-{a.k} table: {len(T)} rows, {T.molecule_id.nunique()} molecules, answer in top-{a.k}: '
            f'{int(T.groupby("molecule_id").y.max().sum())}')
        for v in variants:
            cols = VARIANTS[v]
            if a.cmd == 'cv':
                s2 = np.full(len(T), np.nan)
                for f in sorted(T.fold.dropna().unique()):
                    m = fit_model(T[T.fold != f], cols, a.rounds)
                    te = (T.fold == f).to_numpy()
                    s2[te] = m.predict(T.loc[te, cols])
                imp = pd.Series(m.feature_importance('gain'), cols)
                log(f'[{v}] stage-2 feature gain (last fold):\n'
                    + (imp / imp.sum()).sort_values(ascending=False).round(3).head(15).to_string())
                Fv = final_order(F, T, s2)
                Fv.drop(columns=['smiles'], errors='ignore').to_parquet(out / f'stage2_oof_{v}.parquet', index=False)
                log(f'[{v}] wrote {out / f"stage2_oof_{v}.parquet"}')
                subs[v] = Fv
            else:
                m = fit_model(T, cols, a.rounds)
                m.save_model(str(out / f'stage2_{v}.txt'))
                log(f'[{v}] saved {out / f"stage2_{v}.txt"}')
    if a.sub_prefix and subs:
        import rank
        rank.ARGS = argparse.Namespace(tag=a.tag)
        mids = Q.molecule_id.drop_duplicates()
        if a.limit_mols:
            mids = mids[mids.isin(F.molecule_id)]
        for v, Fv in subs.items():
            path = f'{a.sub_prefix}_{v}.csv'
            rank.write_submission(Fv, Fv.final_score, path, mids.tolist())
            log(f'wrote {path}')


if __name__ == '__main__':
    main()
