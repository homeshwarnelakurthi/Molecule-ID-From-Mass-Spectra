"""Class-3 generated-candidate tier, version 3: class-3 detector + position-adaptive insertion (research/class3_next.md).

Same public interface as gen_tier2.py (plus two optional keyword arguments of insert):
  generate(queries_path, tag, model_path, holdout_fix=False, mols=None) -> DataFrame (as gen_tier2.generate) whose
      .attrs['mol'] holds per-molecule query statistics (mass, n_spectra, analog-hit stats) used by the detector
  insert(F, score, Gen, smiles_of, k=25, profile=None, evidence=None, detector=None) -> DataFrame(molecule_id, ik14, smiles, _s)

Policy: a LightGBM detector gives p = P(molecule is class 3) from first-stage scores, generated-list statistics and the
stage-2 evidence on the two DB leaders. Molecules with p >= t get the top-G generated structures after DB rank K
(K = 2, G = 5, t from the model's .json sidecar); every other molecule keeps the gen_tier2 SAFE rule unchanged.
DB rank 1 and 2 are never moved. If the detector file, its sidecar or the stage-2 evidence table is missing or anything
fails, a WARNING is printed and the gen_tier2 SAFE result is returned (the run never loses the v12 behaviour).

Training (holdout tables; see research/class3_detector_runbook.md):
  python -I scripts/baseline/gen_tier3.py fit --feats ... --gen ... --s2feats ... --fwd ... --pop ... --final ... \\
         --hits ... --sol ... --out class3_detector.txt
Evaluation of the production code against the study (exact merged-list simulation): scripts/class3/prod_check.py
"""
import argparse
import json
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
for _p in (HERE, HERE.parent / 'class3'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import gen_tier2 as _g2  # noqa: E402  (SAFE rule, constants; gen_tier2.py itself is not modified)

W = _g2.W
SH = {1: 0.28, 2: 0.20, 3: 0.52}                 # metric class weights
POLICY = dict(K=2, G=5)                           # insertion position / count of the adaptive rule (study: K = 2, g = 5)
STUDY_FIRE_FRAC = 0.40                            # share of holdout molecules with p >= 0.5123 in the study (t = 0.5123)
STUDY_T = 0.5123
SHIFT_TOL = 0.20                                  # |firing share at apply time - training share| above this -> rank rule
TOPN, POOL_DB = 12, 12
EV_COLS = ['frag_ei', 'frag_score', 'frag_top10', 'an_tc_w', 'an_tc_max', 'an_top_mcos', 'fwd_cos_max', 'fwd_gl_cos_max', 'pop']
LGB_PARAMS = dict(n_estimators=300, learning_rate=0.03, num_leaves=8, min_child_samples=30, subsample=0.8, subsample_freq=1,
                  colsample_bytree=0.7, reg_lambda=5.0, verbose=-1)
NEED_F = ['molecule_id', 'ik14', 'model_score', 'lib_max', 'fp_ll', 'fp_cos', 'in_train', 'in_pubchem', 'in_coconut', 'in_lotus']


def log(msg):
    print(f'[gen_tier3] {msg}', flush=True)


# ------------------------------------------------------------------------------------------------ generation
def generate(queries_path, tag, model_path, holdout_fix=False, mols=None):
    """gen_tier2.generate + per-molecule statistics (Gen.attrs['mol']: mass, n_spectra, m_hitmax, m_nmod)."""
    import torch
    import analog
    import features as fe
    import generate as gen
    from analog import nsteps
    from common import WORK
    from fp_model import FPNet
    torch.set_num_threads(1)
    fe.HOLDOUT_FIX = holdout_fix
    t0 = time.time()
    lib = analog.load_lib(tag, cap=6)
    st = pd.read_parquet(WORK / tag / 'structs.parquet', columns=['struct_id', 'ik14', 'smiles', 'M_formula'])
    pool, pool_fp = gen.load_pool(lib_tag=tag, cand_tag=tag)
    model = FPNet()
    model.load_state_dict(torch.load(model_path, map_location='cpu'))
    model.eval()
    log(f'library {lib[2].shape[0]} spectra, seed pool {len(pool)} ({time.time() - t0:.0f}s)')
    q0 = pd.read_parquet(queries_path)
    if mols is not None:
        q0 = q0[q0.molecule_id.isin(set(mols))]
    nspec = q0.groupby('molecule_id').size()
    q = fe.prepare_queries(q0)
    out, ms, n_fail = [], {}, 0
    for n, (mid, g) in enumerate(q.groupby('molecule_id', sort=False)):
        try:
            h = analog.search_molecule(g, lib, 300, 150)
            hitmax, nmod = 0.0, 0.0
            if h is not None and len(h):
                h = h.merge(st, on='struct_id', how='left')
                h['dM'] = h.M_query - h.M_formula
                mods = ['|'.join(analog.match_mods(d, m)[:4]) for d, m in zip(h.dM, h.M_query)]
                hitmax = float(h.mcos.max())
                nmod = float(((np.array(mods) != '') & (h.mcos.to_numpy() >= 0.7)).sum())
            ms[mid] = dict(mass=float(np.median(g.M)), m_hitmax=hitmax, m_nmod=nmod)
            M = float(np.median(g.M))
            Pdf, _ = gen.generate_molecule(M, gen.predict_P(g, model), h, pool, pool_fp, None)
            if len(Pdf):
                out.append(Pdf[Pdf.variant == 'lenient'].assign(molecule_id=mid))
        except Exception as e:
            n_fail += 1
            log(f'{mid} failed: {type(e).__name__}: {e}')
        if (n + 1) % 50 == 0:
            log(f'{n + 1} molecules ({time.time() - t0:.0f}s)')
    cols = ['molecule_id', 'ik14', 'smiles', 'gen_score', 'fp_ll', 'n_seed', 'n_lib', 'lib_s', 'steps', 'gz']
    mol = pd.DataFrame.from_dict(ms, orient='index')
    mol['n_spectra'] = nspec.reindex(mol.index).astype(float)
    if not out:
        d = pd.DataFrame(columns=cols)
        d.attrs['mol'] = mol
        return d
    d = pd.concat(out, ignore_index=True)
    d = d.assign(lib_s=np.where(d.kind == 'lib', d.seed_score, 0.0), db_s=np.where(d.kind == 'db', d.seed_score, -5.0),
                 steps=d['mod'].map(nsteps), lib_seed=np.where(d.kind == 'lib', d.seed, None))
    a = (d.groupby(['molecule_id', 'ik14'])
         .agg(smiles=('smiles', 'first'), fp_ll=('fp_ll', 'max'), n_seed=('seed', 'nunique'), n_lib=('lib_seed', 'nunique'),
              lib_s=('lib_s', 'max'), db_s=('db_s', 'max'), steps=('steps', 'min')).reset_index())
    a['gen_score'] = (a.fp_ll + W[0] * np.log1p(a.n_seed) + W[1] * a.lib_s + W[2] * a.db_s.clip(-5, 5) - W[3] * (a.steps - 1))
    gg = a.groupby('molecule_id').gen_score
    a['gz'] = (a.gen_score - gg.transform('mean')) / (gg.transform('std') + 1e-6)
    log(f'generated for {a.molecule_id.nunique()} molecules, median {a.groupby("molecule_id").size().median():.0f} '
        f'per molecule, {n_fail} failures ({time.time() - t0:.0f}s)')
    a = a[cols]
    a.attrs['mol'] = mol
    return a


# ------------------------------------------------------------------------------------------------ detector features
def _first_stage_features(F):
    Fs = F.sort_values(['molecule_id', 'model_score'], ascending=[True, False], kind='stable')
    Fs = Fs.assign(_k=Fs.groupby('molecule_id', sort=False).cumcount())
    lead = Fs[Fs._k == 0].set_index('molecule_id')
    second = Fs[Fs._k == 1].set_index('molecule_id').model_score
    top = Fs[Fs._k < 5]
    s = top.pivot(index='molecule_id', columns='_k', values='model_score').reindex(columns=range(5)).add_prefix('s')
    f = pd.DataFrame({'m_libmax': lead.lib_max, 'm_ncand': Fs.groupby('molecule_id').size().astype(float),
                      'm_margin': (lead.model_score - second.reindex(lead.index)).fillna(9.0), 'm_lead_fp': lead.fp_ll})
    f['s0'] = s['s0']
    f['gap13'] = s['s0'] - s['s2']
    f['gap15'] = s['s0'] - s['s4']
    f['lead_pc'] = lead.in_pubchem.astype(float)
    f['lead_tr'] = lead.in_train.astype(float)
    f['lead_co'] = lead.in_coconut.astype(float)
    f['lead_lo'] = lead.in_lotus.astype(float)
    f['lead_fpcos'] = lead.fp_cos
    f['ntr5'] = top.groupby('molecule_id').in_train.sum().astype(float)
    return f


def _gen_features(Gen, pairs, lead_fp):
    """Statistics of one variant's generated list (same pool as the study: top-12 by gen_score + first 12 not in the DB list)."""
    cols = ['gen_best_libs', 'gen_n_hi', 'gen_n_s1', 'gen_top_fpgap', 'gen_best_fpgap', 'gen_top_gz', 'gen_ngen', 'gen_top_libs',
            'gen_top_steps']
    if Gen is None or not len(Gen):
        return pd.DataFrame(columns=cols)
    G = Gen[['molecule_id', 'ik14', 'gen_score', 'fp_ll', 'lib_s', 'steps']].copy()
    G.attrs = {}                                   # Gen.attrs['mol'] is a DataFrame: pandas compares attrs in concat
    gs = G.groupby('molecule_id').gen_score
    G['gz'] = (G.gen_score - gs.transform('mean')) / (gs.transform('std') + 1e-6)
    G['ngen'] = gs.transform('size').astype(float)
    G = G.sort_values(['molecule_id', 'gen_score'], ascending=[True, False], kind='stable')
    G['gr'] = G.groupby('molecule_id', sort=False).cumcount() + 1
    G['in_db'] = pd.MultiIndex.from_frame(G[['molecule_id', 'ik14']]).isin(pairs)
    pool = pd.concat([G[G.gr <= TOPN], G[~G.in_db].groupby('molecule_id', sort=False).head(POOL_DB)])
    pool = pool.drop_duplicates(['molecule_id', 'ik14']).sort_values(['molecule_id', 'gen_score'], ascending=[True, False], kind='stable')
    pool['fpgap'] = pool.fp_ll - pool.molecule_id.map(lead_fp)
    pool['hi'] = (pool.lib_s >= 0.8).astype(float)
    pool['s1'] = ((pool.lib_s >= 0.8) & (pool.steps <= 1)).astype(float)
    gp = pool.groupby('molecule_id', sort=False)
    top = gp.head(1).set_index('molecule_id')
    return pd.DataFrame({'gen_best_libs': gp.lib_s.max(), 'gen_n_hi': gp.hi.sum(), 'gen_n_s1': gp.s1.sum(),
                         'gen_top_fpgap': top.fpgap, 'gen_best_fpgap': gp.fpgap.max(), 'gen_top_gz': top.gz, 'gen_ngen': top.ngen,
                         'gen_top_libs': top.lib_s, 'gen_top_steps': top.steps})


def _evidence_features(EV, RANK, mols):
    """Stage-2 era evidence of the final DB ranks 1 and 2 (+ best forward-model cosine over all scored candidates)."""
    EV = EV.drop_duplicates(['molecule_id', 'ik14'])
    for c in EV_COLS:
        if c not in EV:
            EV = EV.assign(**{c: np.nan})
    T = RANK[RANK.r <= 5][['molecule_id', 'ik14', 'r']].merge(EV[['molecule_id', 'ik14'] + EV_COLS], on=['molecule_id', 'ik14'], how='left')
    out = pd.DataFrame(index=mols)
    for r in (1, 2):
        out = out.join(T[T.r == r].set_index('molecule_id')[EV_COLS].add_prefix(f'L{r}_'))
    out['L_best_fwd'] = EV.groupby('molecule_id').fwd_cos_max.max().reindex(out.index)
    out['L_best_gl'] = EV.groupby('molecule_id').fwd_gl_cos_max.max().reindex(out.index)
    out['L_lead_minus_best'] = out['L1_fwd_cos_max'] - out.L_best_fwd
    return out


def context(F):
    """Per-table precomputation shared by several build_features calls (first-stage features, (molecule, ik14) pairs)."""
    return dict(ff=_first_stage_features(F), pairs=pd.MultiIndex.from_frame(F[['molecule_id', 'ik14']].drop_duplicates()))


def build_features(F, Gen, EV, RANK, MOL, mols=None, ctx=None):
    """Molecule-level detector table (index molecule_id; NaN -> -1).

    F: first-stage table (NEED_F columns); Gen: ONE variant's generated list (gen_tier2.generate format);
    EV: stage-2 evidence keyed (molecule_id, ik14) with EV_COLS (gl_cos_max accepted for fwd_gl_cos_max);
    RANK: DataFrame(molecule_id, ik14, r) final DB ranking (r = 1 best, deduplicated by ik14);
    MOL: DataFrame indexed by molecule_id with mass, n_spectra, m_hitmax, m_nmod."""
    if 'gl_cos_max' in EV and 'fwd_gl_cos_max' not in EV:
        EV = EV.rename(columns={'gl_cos_max': 'fwd_gl_cos_max'})
    ctx = ctx or context(F)
    ff = ctx['ff']
    mols = list(ff.index) if mols is None else list(mols)
    ff = ff.reindex(mols)
    M = ff.join(MOL[['m_hitmax', 'm_nmod']].reindex(mols).fillna(0))
    M = M[['m_libmax', 'm_ncand', 'm_margin', 'm_lead_fp', 'm_hitmax', 'm_nmod'] + [c for c in ff.columns if c not in
                                                                                  ('m_libmax', 'm_ncand', 'm_margin', 'm_lead_fp')]]
    M = M.join(MOL[['mass', 'n_spectra']].reindex(mols))
    M = M.join(_gen_features(Gen, ctx['pairs'], ff.m_lead_fp).reindex(mols))
    M = M.join(_evidence_features(EV, RANK, mols))
    return M.fillna(-1)


# ------------------------------------------------------------------------------------------------ fit
def _oof_prob(X, y, w, folds, seed=0):
    import lightgbm as lgb
    P = np.zeros(len(y))
    for f in sorted(set(folds)):
        tr = folds != f
        m = lgb.LGBMClassifier(random_state=seed, **LGB_PARAMS).fit(X[tr], y[tr], sample_weight=w[tr])
        P[~tr] = m.predict_proba(X[~tr])[:, 1]
    return P


def fit(F, Gen, EV, RANK, MOL, sol, out, class3_variant='medium', unfiltered_variant='all', seed=0, t=None):
    """Fit the detector on the holdout tables and write `out` (LightGBM text model) + `out`.json (policy sidecar).

    Gen: generated lists of the holdout with a 'variant' column: class 3 molecules are taken from `class3_variant`
    (oracle-filtered like real novel structures), class 1/2 molecules from `unfiltered_variant` (as at test time).
    sol: DataFrame indexed by molecule_id with sim_class and fold (0-4). Returns (sidecar dict, OOF p, feature table)."""
    import lightgbm as lgb
    from sklearn.metrics import roc_auc_score
    cls = sol.sim_class.astype(int)
    parts, ctx = [], context(F)
    for v, cs in ((class3_variant, [3]), (unfiltered_variant, [1, 2])):
        mids = cls.index[cls.isin(cs)]
        Gv = Gen[Gen.variant == v]
        parts.append(build_features(F, Gv, EV, RANK, MOL, mols=mids, ctx=ctx))
    X = pd.concat(parts).reindex(cls.index)
    assert not X.isna().any().any()
    y = (cls == 3).to_numpy().astype(int)
    n = {c: int((cls == c).sum()) for c in (1, 2, 3)}
    w = np.array([SH[int(c)] / n[int(c)] for c in cls])
    w = w / w.mean()
    folds = sol.fold.reindex(cls.index).to_numpy()
    Xn = X.to_numpy(float)
    p = _oof_prob(Xn, y, w, folds, seed)
    auc = float(roc_auc_score(y, p))
    auc2 = float(roc_auc_score(y[cls != 1], p[cls.to_numpy() != 1]))
    thr = float(np.quantile(p, 1 - STUDY_FIRE_FRAC)) if t is None else float(t)
    share = {int(c): round(float((p[(cls == c).to_numpy()] >= thr).mean()), 3) for c in (1, 2, 3)}
    clf = lgb.LGBMClassifier(random_state=seed, **LGB_PARAMS).fit(Xn, y, sample_weight=w)
    clf.booster_.save_model(str(out))
    side = dict(t=thr, K=POLICY['K'], G=POLICY['G'], fire_frac=float((p >= thr).mean()), features=list(X.columns), oof_auc_c3_vs_rest=round(auc, 4),
                oof_auc_c3_vs_c2=round(auc2, 4), share_by_class=share, n_train=len(y), class_counts=n, params=LGB_PARAMS,
                class3_variant=class3_variant, unfiltered_variant=unfiltered_variant, seed=seed, study_t=STUDY_T)
    Path(str(out) + '.json').write_text(json.dumps(side, indent=1))
    log(f'detector fitted on {len(y)} molecules: OOF AUC c3-vs-rest {auc:.3f}, c3-vs-c2 {auc2:.3f}, t = {thr:.4f}, '
        f'firing share by class {share}')
    return side, p, X


# ------------------------------------------------------------------------------------------------ apply
def _rank_table(F, score):
    R = (F.assign(_s=np.asarray(score)).sort_values(['molecule_id', '_s'], ascending=[True, False], kind='stable')
         .drop_duplicates(['molecule_id', 'ik14']))
    R['r'] = R.groupby('molecule_id', sort=False).cumcount() + 1
    return R[['molecule_id', 'ik14', 'r']]


def detect(F, score, Gen, evidence, detector):
    """P(class 3) per molecule at test time. Raises on missing inputs (insert() turns that into the SAFE fallback)."""
    import lightgbm as lgb
    side = json.loads(Path(str(detector) + '.json').read_text())
    bst = lgb.Booster(model_file=str(detector))
    assert evidence is not None and len(evidence), 'stage-2 evidence table missing (stage 2 did not run?)'
    ev = evidence.rename(columns={'gl_cos_max': 'fwd_gl_cos_max'})
    for c in ('fwd_cos_max', 'pop'):
        assert c in ev and ev[c].notna().any(), f'evidence column {c} missing/empty (detector was trained with it)'
    assert 'mol' in Gen.attrs, 'Gen.attrs["mol"] missing: use gen_tier3.generate'
    missing = [c for c in NEED_F if c not in F]
    assert not missing, f'first-stage table lacks {missing}'
    M = build_features(F, Gen, ev, _rank_table(F, score), Gen.attrs['mol'])
    assert list(M.columns) == list(side['features']), 'detector feature set differs from the table built here'
    p = pd.Series(bst.predict(M.to_numpy(float)), index=M.index)
    if Path('/kaggle/working').is_dir():                   # diagnostics: detector inputs at test time (holdout-vs-test shift check)
        try:
            M.assign(p=p).to_parquet('/kaggle/working/class3_feats.parquet')
        except Exception as e:  # noqa: BLE001
            log(f'feature dump failed: {e}')
    return p, side


def insert(F, score, Gen, smiles_of, k=25, profile=None, evidence=None, detector=None):
    """gen_tier2 SAFE lists, with the adaptive rule for molecules the detector flags as class 3."""
    safe = _g2.insert(F, score, Gen, smiles_of, k=k, profile=profile)
    t0 = time.time()
    try:
        if detector is None or not Path(detector).exists() or not Path(str(detector) + '.json').exists():
            raise FileNotFoundError(f'detector {detector} (+ .json sidecar) not found')
        p, side = detect(F, score, Gen, evidence, detector)
        thr = side['t']
        fire = p >= thr
        frac = float(fire.mean())
        if abs(frac - side['fire_frac']) > SHIFT_TOL:                 # feature distribution shifted: keep the training firing share
            thr = float(np.quantile(p, 1 - side['fire_frac']))
            fire = p >= thr
            log(f'WARNING: firing share {frac:.2f} differs from training {side["fire_frac"]:.2f}; rank rule used (t -> {thr:.3f})')
        K, G = int(side['K']), int(side['G'])
        Fs = F.assign(_s=np.asarray(score))
        db = (Fs.sort_values(['molecule_id', '_s'], ascending=[True, False], kind='stable').drop_duplicates(['molecule_id', 'ik14'])
              .groupby('molecule_id', sort=False).head(k).copy())
        db['smiles'] = smiles_of(db)
        gen = (Gen.sort_values(['molecule_id', 'gen_score'], ascending=[True, False], kind='stable')
               .pipe(lambda d: d[d.smiles.map(lambda s: isinstance(s, str))]).groupby('molecule_id', sort=False).head(G))
        gby = {m: list(zip(d.ik14, d.smiles)) for m, d in gen.groupby('molecule_id', sort=False)}
        fire_ids = set(p.index[fire])
        rows, n_ins = [], 0
        for mid, d in db.groupby('molecule_id', sort=False):
            if mid not in fire_ids:
                continue
            head = list(zip(d.ik14.iloc[:K], d.smiles.iloc[:K]))
            seen = {a for a, _ in head}
            ins = []
            for ik, smi in gby.get(mid, []):
                if ik not in seen:
                    ins.append((ik, smi))
                    seen.add(ik)
            n_ins += len(ins)
            order = head + ins + [(a, b) for a, b in zip(d.ik14.iloc[K:], d.smiles.iloc[K:]) if a not in seen]
            for i, (ik, smi) in enumerate(order[:k]):
                rows.append((mid, ik, smi, float(k - i)))
        A = pd.DataFrame(rows, columns=['molecule_id', 'ik14', 'smiles', '_s'])
        out = pd.concat([safe[~safe.molecule_id.isin(fire_ids)], A], ignore_index=True)
        assert out.molecule_id.nunique() == safe.molecule_id.nunique() and out.smiles.notna().all()
        log(f'detector: p >= {thr:.3f} for {len(fire_ids)}/{len(p)} molecules; top-{G} generated inserted after DB rank {K}, '
            f'{n_ins} rows ({time.time() - t0:.0f}s)')
        return out
    except Exception:
        traceback.print_exc()
        log('WARNING: class-3 detector failed -> gen_tier2 SAFE result is used')
        return safe


# ------------------------------------------------------------------------------------------------ CLI (fit)
def _load_ev(s2feats, fwd, pop, F):
    """Holdout evidence table: stage-2 feature cache + forward-model files + popularity (stage2.add_pop semantics)."""
    import stage2
    T = pd.read_parquet(s2feats)
    T = T.merge(F[['molecule_id', 'ik14', 'in_pubchem']].drop_duplicates(['molecule_id', 'ik14']), on=['molecule_id', 'ik14'], how='left')
    if fwd:
        T = stage2.add_fwd(T, fwd)
    if pop:
        T = stage2.add_pop(T, pop)
    return T


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['fit'])
    ap.add_argument('--feats', required=True, help='holdout OOF first-stage table (feats_holdout_pc_fp_oof.parquet)')
    ap.add_argument('--gen', required=True, help='holdout generated lists with a variant column (gen_agg.parquet)')
    ap.add_argument('--s2feats', required=True, help='stage-2 feature cache (stage2_feats_top300.parquet)')
    ap.add_argument('--fwd', nargs='*', default=[], help='forward-model feature files (ICEBERG, GLACIER)')
    ap.add_argument('--pop', default=None, help='pubchem_pop.parquet / pubchem_pop_keys.parquet')
    ap.add_argument('--final', required=True, help='parquet/csv with the final OOF DB ranking: molecule_id, ik14 and r or final_score')
    ap.add_argument('--hits', required=True, help='analog hits of the holdout (analog_hits_all.parquet: molecule_id, mcos, mod)')
    ap.add_argument('--sol', required=True, help='solution_meta.csv (sim_class, fold, mass, n_spectra)')
    ap.add_argument('--out', default='class3_detector.txt')
    ap.add_argument('--class3-variant', default='medium')
    ap.add_argument('--unfiltered-variant', default='all')
    ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args()
    F = pd.read_parquet(a.feats, columns=NEED_F)
    Gen = pd.read_parquet(a.gen)
    sol = pd.read_csv(a.sol).set_index('molecule_id')
    fin = pd.read_parquet(a.final) if a.final.endswith('.parquet') else pd.read_csv(a.final)
    if 'r' not in fin:
        fin = fin.sort_values(['molecule_id', 'final_score'], ascending=[True, False]).drop_duplicates(['molecule_id', 'ik14'])
        fin['r'] = fin.groupby('molecule_id', sort=False).cumcount() + 1
    H = pd.read_parquet(a.hits, columns=['molecule_id', 'mcos', 'mod'])
    hh = H[H['mod'].fillna('') != '']
    MOL = sol[['mass', 'n_spectra']].copy()
    MOL['m_hitmax'] = H.groupby('molecule_id').mcos.max().reindex(MOL.index).fillna(0)
    MOL['m_nmod'] = hh[hh.mcos >= 0.7].groupby('molecule_id').size().reindex(MOL.index).fillna(0)
    EV = _load_ev(a.s2feats, a.fwd, a.pop, F)
    fit(F, Gen, EV, fin[['molecule_id', 'ik14', 'r']], MOL, sol, a.out, a.class3_variant, a.unfiltered_variant, a.seed)


if __name__ == '__main__':
    main()
