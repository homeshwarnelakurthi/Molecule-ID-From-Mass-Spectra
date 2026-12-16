"""M5: class-3 promotion scorer (research/ttt_model_designs.md, section "M5 class-3 promotion scorer").

Decides per query whether a generated candidate enters the top-25 and at which rank, instead of fixed-slot insertion.
Two calibrated out-of-fold models on the gate2 holdout units (gate_sim2 machinery, official matching, 5 folds):
  P-gen  P(generated candidate c is the answer)       rows = generated pool (class 3: medium rows; class 1/2: unfiltered)
  P-db   P(DB row at rank j is the answer)             rows = DB top-25 of every molecule (base_v7 list)
Promotion: c is placed in front of the first DB row j with lam * P-gen(c) > P-db(j) (expected-RR order), only if
P-gen(c) >= tau, at most g generated rows per molecule, never above rank kmin. (lam, tau, g, kmin) are chosen by 5-fold CV
under a class-1/2 tolerance of -0.0005 on the training folds (gate_sim2.cv_choose), then the CV deltas are bootstrapped (gate_sim2.boot).

Features (shift-safe primary set: no raw analog-cosine level, no DB-membership flags, no popularity):
  generator   gz, fz, gr, gap, steps, n_seed, n_db, in_db, r_fp_lead (fp_ll vs DB leader, ratio)
  FragFormer  ff, ff minus DB leader / DB best-25 / DB rank 2, ff z and rank within (DB top-25 + generated pool)
  MetFrag     frag_ei, frag_score, frag_top10 and the same minus the DB leader
  formula     same formula as the DB leader (Tanimoto-to-DB features are a secondary arm: holdout class-3 DB lists
              exclude Tc >= 0.7 neighbours, so 'far from every DB row' is an artefact of the holdout)
  molecule    detector-v2 OOF p (class3_detector_v2.md), m_libmax, r_margin, n_spectra, mass
Secondary arms (--full): + Tanimoto to DB rows, + generator analog-cosine levels (lib_s, lib1, n_lib, db_s), - FragFormer.

  python -I scripts/class3/c3_scorer.py prep      # -> data/holdout_lenient/gate2/c3s_cands.parquet (for the Kaggle kernel)
  python -I scripts/class3/c3_scorer.py cv        # needs c3s_ff.parquet (kernel output) -> report + c3s_cv.json
  python -I scripts/class3/c3_scorer.py fit       # final models -> data/holdout_lenient/gate2/c3s_models/
"""
import argparse, itertools, json, sys, time
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'scripts/class3'))
GATE = ROOT / 'data/holdout_lenient/gate2'
FF_OUT = Path(__import__('os').environ.get('C3S_FF', str(ROOT / 'kaggle_pkg/out_c3s_ff/c3s_ff.parquet')))
EPS = 1e-6

GEN_SAFE = ['gz', 'fz', 'gr', 'gap', 'steps', 'n_seed', 'n_db', 'in_db', 'r_fp_lead']
GEN_LIB = ['lib_s', 'lib1', 'n_lib', 'db_s']
FF_F = ['ff', 'ff_d_lead', 'ff_d_best', 'ff_d_r2', 'ff_z', 'ff_rk']
FR_F = ['frag_ei', 'frag_score', 'frag_top10', 'fe_d_lead', 'fs_d_lead']
SIM_F = ['tc_lead', 'tc_r2', 'tc_top5']   # holdout artefact risk: class-3 DB lists exclude Tc >= 0.7 neighbours (strict pools)
MOL_F = ['p3', 'm_libmax', 'r_margin', 'n_spectra', 'mass']
PRIMARY = GEN_SAFE + FF_F + FR_F + ['same_f_lead'] + MOL_F
ARMS = {'M5 shift-safe': PRIMARY, 'M5 +similarity': PRIMARY + SIM_F, 'M5 +analog levels': PRIMARY + GEN_LIB,
        'M5 no-FF (ablation)': [c for c in PRIMARY if c not in FF_F],
        # portable: only inputs a cell after the E2A list can compute (no v12 first-stage ranker / detector-v2 table)
        'M5 portable (E2A inputs)': [c for c in PRIMARY if c not in ('p3', 'r_margin', 'm_libmax')]}
DB_F = ['rank', 'ff', 'ff_d_lead', 'ff_d_best', 'ff_z', 'ff_rk', 'frag_ei', 'frag_score', 'frag_top10', 'fe_d_lead',
        'fs_d_lead', 'tc_lead', 'same_f_lead', 'r_fp_lead'] + MOL_F
DB_PORT = [c for c in DB_F if c not in ('p3', 'r_margin', 'm_libmax')]


def db_cols(arm):
    return DB_PORT if 'portable' in arm else DB_F


def lgbm(seed=0, n=300):
    import lightgbm as lgb
    return lgb.LGBMClassifier(n_estimators=n, learning_rate=0.03, num_leaves=12, min_child_samples=40, subsample=0.8,
                              subsample_freq=1, colsample_bytree=0.8, reg_lambda=5.0, random_state=seed, verbose=-1)


# ---------------------------------------------------------------- units (gate_sim2)
def units_all():
    import gate_sim2 as g
    sol, B, A, F, C, pm, H = g.load(GATE)
    pu, bl, aik, mf, pool = g.build_units(sol, B, A, F, C, pm, H)
    units = g.make_units(sol, bl, aik, mf, pu)
    return g, sol, B, F, pool, pu, units, mf


def prep():
    g, sol, B, F, pool, pu, units, mf = units_all()
    db = B[B.r <= 25][['molecule_id', 'ik14', 'smiles']].assign(src='db')
    ge = pool[['molecule_id', 'ik14', 'smiles']].assign(src='gen')
    C = pd.concat([db, ge]).drop_duplicates(['molecule_id', 'ik14']).reset_index(drop=True)
    C = C[C.smiles.notna() & (C.smiles != '')]
    C.to_parquet(GATE / 'c3s_cands.parquet', index=False)
    print('candidates', len(C), 'molecules', C.molecule_id.nunique(), 'unique smiles', C.smiles.nunique(),
          C.src.value_counts().to_dict())


# ---------------------------------------------------------------- feature tables
def morgan(smis):
    from rdkit import Chem, RDLogger
    from rdkit.Chem import rdFingerprintGenerator, rdMolDescriptors
    RDLogger.DisableLog('rdApp.*')
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    fp, fo = {}, {}
    for s in set(smis):
        m = Chem.MolFromSmiles(s) if isinstance(s, str) else None
        fp[s] = gen.GetFingerprint(m) if m is not None else None
        fo[s] = rdMolDescriptors.CalcMolFormula(m) if m is not None else None
    return fp, fo


def tani(a, b):
    from rdkit import DataStructs
    return float(DataStructs.TanimotoSimilarity(a, b)) if a is not None and b is not None else 0.0


def det_p(units, keys, fr, seeds=(0, 1, 2)):
    """Detector-v2 OOF probability per unit (same folds / weights / training rows as detector_v2.cv)."""
    import detector_v2 as dv
    Hu = pd.read_parquet(dv.HOLDOUT_TABLE).reindex(pd.MultiIndex.from_tuples(keys))
    X, _ = dv.features(Hu)
    X = X.fillna(-1).to_numpy(float)
    y = (fr.cls == 3).astype(int)
    n = {c: (fr.cls == c)[[v in ('all', 'medium') for v in fr.v]].sum() for c in (1, 2, 3)}
    w = np.array([dv_sh(c) / n[int(c)] for c in fr.cls]); w = w / w.mean()
    ok = np.array([(c != 3) or (v == 'medium') for c, v in zip(fr.cls, fr.v)])
    P = np.zeros(len(keys))
    for s in seeds:
        for f in range(5):
            tr = (fr.fold != f) & ok
            P[fr.fold == f] += dv._lgb(s).fit(X[tr], y[tr], sample_weight=w[tr]).predict_proba(X[fr.fold == f])[:, 1] / len(seeds)
    return P, Hu


def dv_sh(c):
    return {1: 0.28, 2: 0.20, 3: 0.52}[int(c)]


def build_tables(g, sol, B, F, pool, units, keys, fr):
    """Per-unit generated-candidate rows (GX) and DB rows (DX), aligned with units[k].ik / units[k].base."""
    FFt = pd.read_parquet(FF_OUT)
    ffm = {(m, i): r for m, i, r in zip(FFt.molecule_id, FFt.ik14, FFt[['ff', 'frag_ei', 'frag_score', 'frag_top10']].to_numpy(float))}
    smi = dict(zip(zip(pool.molecule_id, pool.ik14), pool.smiles))
    smi.update(dict(zip(zip(B.molecule_id, B.ik14), B.smiles)))
    fp, fo = morgan([s for s in smi.values() if isinstance(s, str)])
    fpll = dict(zip(zip(F.molecule_id, F.ik14), F.fp_ll))
    P3, Hu = det_p(units, keys, fr)
    mt = pd.DataFrame({'p3': P3, 'm_libmax': Hu['m_libmax'].to_numpy(), 'n_spectra': Hu['n_spectra'].to_numpy(),
                       'mass': Hu['mass'].to_numpy(),
                       'r_margin': (Hu['m_margin'] / (Hu['gap15'].abs() + EPS)).clip(-5, 5).to_numpy()}, index=range(len(keys)))
    ci = {c: i for i, c in enumerate(g.FEATS)}
    GX, DX = {}, {}
    nan4 = np.full(4, np.nan)
    for j, k in enumerate(keys):
        u = units[k]; m = k[0]
        base = u.base[:25]
        dbv = np.array([ffm.get((m, i), nan4) for i in base]).reshape(-1, 4)
        ff_db = dbv[:, 0]
        lead = base[0] if base else None
        lfp = fp.get(smi.get((m, lead))) if lead else None
        r2fp = fp.get(smi.get((m, base[1]))) if len(base) > 1 else None
        top5 = [fp.get(smi.get((m, i))) for i in base[:5]]
        lfo = fo.get(smi.get((m, lead))) if lead else None
        llfp = fpll.get((m, lead), np.nan)
        gv = np.array([ffm.get((m, i), nan4) for i in u.ik]).reshape(-1, 4)
        allff = np.r_[ff_db, gv[:, 0]]
        allff = allff[np.isfinite(allff)]
        mu, sd = (allff.mean(), allff.std() + 1e-3) if len(allff) else (0.0, 1.0)
        srt = np.sort(allff)[::-1]
        lead_ff = ff_db[0] if len(ff_db) else np.nan
        best_ff = np.nanmax(ff_db) if len(ff_db) and np.isfinite(ff_db).any() else np.nan
        r2_ff = ff_db[1] if len(ff_db) > 1 else np.nan
        lead_fe, lead_fs = (dbv[0, 1], dbv[0, 2]) if len(dbv) else (np.nan, np.nan)
        mrow = mt.loc[j].to_dict()

        def cand_feats(ik, v, fpl):
            s = smi.get((m, ik)); f = fp.get(s)
            return dict(ff=v[0], ff_d_lead=v[0] - lead_ff, ff_d_best=v[0] - best_ff, ff_d_r2=v[0] - r2_ff,
                        ff_z=(v[0] - mu) / sd, ff_rk=float(np.searchsorted(-srt, -v[0], side='left') + 1) if np.isfinite(v[0]) else 99.0,
                        frag_ei=v[1], frag_score=v[2], frag_top10=v[3], fe_d_lead=v[1] - lead_fe, fs_d_lead=v[2] - lead_fs,
                        tc_lead=tani(f, lfp), tc_r2=tani(f, r2fp), tc_top5=max([tani(f, t) for t in top5] or [0.0]),
                        same_f_lead=float(fo.get(s) is not None and fo.get(s) == lfo),
                        r_fp_lead=float(np.clip((fpl - llfp) / (abs(llfp) + EPS), -2, 2)) if np.isfinite(fpl) and np.isfinite(llfp) else np.nan,
                        **mrow)
        rows = []
        for t, ik in enumerate(u.ik):
            d = cand_feats(ik, gv[t], u.X[t, ci['fp_ll']])
            for c in GEN_SAFE + GEN_LIB:
                if c in ci:
                    d[c] = u.X[t, ci[c]]
            rows.append(d)
        GX[k] = pd.DataFrame(rows)
        drows = []
        for r, ik in enumerate(base):
            d = cand_feats(ik, dbv[r], fpll.get((m, ik), np.nan)); d['rank'] = r + 1
            drows.append(d)
        DX[k] = pd.DataFrame(drows)
    return GX, DX


def db_labels(u):
    ansik = set(u.aik) | {u.ik[j] for j in range(len(u.ik)) if u.ans[j]}
    return np.array([ik in ansik for ik in u.base[:25]], int)


# ---------------------------------------------------------------- OOF models
def oof_models(units, keys, fr, GX, DX, gcols, seeds=(0, 1, 2), dcols=None):
    """OOF P-gen (per generated row) and P-db (per DB row). Training rows: class 3 medium + class 1/2 'all'.
    Sample weights: metric class weight / molecules of that class, spread over the unit's rows."""
    n = {c: (fr.cls == c)[[v in ('all', 'medium') for v in fr.v]].sum() for c in (1, 2, 3)}
    trk = [j for j, k in enumerate(keys) if fr.cls[j] != 3 or k[1] == 'medium']

    def stackX(T, cols, sel, lab):
        Xs, ys, ws, idx = [], [], [], []
        for j in sel:
            k = keys[j]; d = T[k]
            if not len(d):
                continue
            Xs.append(d.reindex(columns=cols).to_numpy(float)); y = lab(k); ys.append(y)
            ws.append(np.full(len(d), dv_sh(fr.cls[j]) / n[int(fr.cls[j])]))
            idx.append(np.full(len(d), j))
        return np.vstack(Xs), np.concatenate(ys), np.concatenate(ws), np.concatenate(idx)

    PG = {k: np.zeros(len(GX[k])) for k in keys}
    PD = {k: np.zeros(len(DX[k])) for k in keys}
    imp = {}
    for name, T, cols, lab, out in (('gen', GX, gcols, lambda k: units[k].ans.astype(int), PG),
                                    ('db', DX, dcols or DB_F, lambda k: db_labels(units[k]), PD)):
        X, y, w, idx = stackX(T, cols, range(len(keys)), lab)
        w = w / w.mean()
        trmask = np.isin(idx, trk)
        fold = fr.fold[idx]
        P = np.zeros(len(y)); im = np.zeros(len(cols))
        for s in seeds:
            for f in range(5):
                tr = trmask & (fold != f); te = fold == f
                mdl = lgbm(s).fit(X[tr], y[tr], sample_weight=w[tr])
                P[te] += mdl.predict_proba(X[te])[:, 1] / len(seeds)
                im += mdl.booster_.feature_importance('gain')
        imp[name] = pd.Series(im / im.sum(), cols).sort_values(ascending=False)
        pos = 0
        for j in range(len(keys)):
            k = keys[j]
            nn = len(T[k])
            if nn:
                out[k][:] = P[pos:pos + nn]; pos += nn
        from sklearn.metrics import roc_auc_score
        print(f'P-{name}: rows {len(y)}, positives {int(y.sum())}, OOF AUC {roc_auc_score(y, P):.3f}', flush=True)
    return PG, PD, imp


# ---------------------------------------------------------------- promotion policy
def promote_list(u, pg, pd_, pol):
    """Merged list ik14s under the score-driven promotion rule."""
    lam, tau, gmax, kmin = pol['lam'], pol['tau'], pol['g'], pol['kmin']
    base = list(u.base)
    if not len(u.ik) or pol.get('kind') == 'none':
        return base[:25], []
    order = [j for j in np.argsort(-pg) if pg[j] >= tau][:gmax]
    if not order:
        return base[:25], []
    q = np.r_[pd_, np.zeros(max(0, len(base) - len(pd_)))]
    ins = {}   # position in base (insert before this base index) -> list of gen idx
    chosen = []
    for j in order:
        ik = u.ik[j]
        if ik in chosen:
            continue
        pos = next((r for r in range(len(base)) if lam * pg[j] > q[r]), len(base))
        pos = max(pos, kmin)
        if pos >= 25:
            continue
        ins.setdefault(pos, []).append(j); chosen.append(ik)
    if not chosen:
        return base[:25], []
    out, seen = [], set()
    for r in range(len(base) + 1):
        for j in sorted(ins.get(r, []), key=lambda j: -pg[j]):
            ik = u.ik[j]
            if ik not in seen:
                out.append(ik); seen.add(ik)
        if r < len(base) and base[r] not in seen:
            out.append(base[r]); seen.add(base[r])
    return out[:25], chosen


def rr_of(u, lst):
    ansik = set(u.aik) | {u.ik[j] for j in range(len(u.ik)) if u.ans[j]}
    for r, ik in enumerate(lst, 1):
        if ik in ansik:
            return 1.0 / r
    return 0.0


def grid():
    out = [dict(kind='none', lam=0, tau=1, g=0, kmin=0)]
    for lam, tau, gg, kmin in itertools.product([0.5, 0.75, 1.0, 1.5, 2.0, 3.0], [0.02, 0.05, 0.1, 0.2, 0.3], [1, 2, 3, 5], [0, 1, 2]):
        out.append(dict(kind='m5', lam=lam, tau=tau, g=gg, kmin=kmin))
    return out


def eval_grid(units, keys, PG, PD, pols):
    R = np.zeros((len(pols), len(keys))); FP = np.zeros_like(R); NI = np.zeros_like(R)
    for j, k in enumerate(keys):
        u = units[k]
        for i, p in enumerate(pols):
            lst, ch = promote_list(u, PG[k], PD[k], p)
            R[i, j] = rr_of(u, lst); NI[i, j] = len(ch)
            # false promotion: an inserted non-answer sits above the DB answer that was in the base top 25
            if ch and u.cls != 3:
                ansr = next((r for r, ik in enumerate(lst) if ik in u.aik), None)
                FP[i, j] = float(ansr is not None and any(lst.index(ik) < ansr for ik in ch if ik not in u.aik))
    return R, FP, NI


def cv(full=False, tol=-0.0005):
    t0 = time.time()
    g, sol, B, F, pool, pu, units, mf = units_all()
    keys = list(units); fr = g.Frame(keys, sol)
    base = np.array([units[k].rr0 for k in keys])
    print('base rr per class', {c: round(base[fr.mask(c, 'medium')].mean(), 4) for c in (1, 2, 3)}, f'{time.time() - t0:.0f}s', flush=True)
    GX, DX = build_tables(g, sol, B, F, pool, units, keys, fr)
    print(f'tables built {time.time() - t0:.0f}s', flush=True)
    res = {}
    arms = [(k, v) for k, v in ARMS.items() if full or k == 'M5 shift-safe']
    # references: SAFE rule and the v2 detector fixed-slot policy (top 30 % by p3, K=3, g=3)
    safe = np.array([g.apply_policy(units[k], g.always_policy() if False else dict(kind='rule', a=0.8, z=-99, smax=1, khi=3, klo=2, g=3))[0] for k in keys])
    p3 = GX_p3(GX, DX, keys)
    mk = np.array([v in ('all', 'medium') for v in fr.v])
    thr = np.quantile(p3[mk], 0.70)
    fixed = np.array([g.merged_rr(units[k], 3, list(range(min(3, len(units[k].ik)))))[0] if (p3[j] >= thr and len(units[k].ik)) else safe[j]
                      for j, k in enumerate(keys)])
    refs = {'SAFE (v12 rule)': safe - base, 'v2 fixed-slot (top30%, K3, g3)': fixed - base}
    for nm, d in refs.items():
        res[nm] = summarize(g, fr, d, None, None)
        print_row(nm, res[nm])
    for name, cols in arms:
        PG, PD, imp = oof_models(units, keys, fr, GX, DX, cols, dcols=db_cols(name))
        pols = grid()
        R, FPm, NI = eval_grid(units, keys, PG, PD, pols)
        D = R - base
        chosen, Dcv = g.cv_choose(fr, D, pols, tol=tol)
        fp_cv = np.zeros(len(keys)); ni_cv = np.zeros(len(keys))
        for f, i in chosen.items():
            te = fr.fold == f; fp_cv[te], ni_cv[te] = FPm[i, te], NI[i, te]
        r = summarize(g, fr, Dcv, fp_cv, ni_cv)
        r['vs_fixed'] = {v: list(x) for v, x in g.boot(fr, Dcv - refs['v2 fixed-slot (top30%, K3, g3)']).items()}
        r['vs_safe'] = {v: list(x) for v, x in g.boot(fr, Dcv - refs['SAFE (v12 rule)']).items()}
        r['chosen'] = [pols[i] for i in chosen.values()]
        r['imp_gen'] = imp['gen'].head(12).round(3).to_dict(); r['imp_db'] = imp['db'].head(8).round(3).to_dict()
        d1, d2, d3, w = g.gains(fr, D)
        ok = (d1 >= tol) & (d2 >= tol)
        r['deploy'] = pols[int(np.argmax(np.where(ok, w['medium'], -9)))]
        res[name] = r
        print_row(name, r)
        for kk in ('vs_fixed', 'vs_safe', 'chosen', 'deploy', 'imp_gen', 'imp_db'):
            print('   ', kk, r[kk], flush=True)
    json.dump(res, open(GATE / 'c3s_cv.json', 'w'), indent=1, default=float)
    print(f'done {time.time() - t0:.0f}s')
    return res


def GX_p3(GX, DX, keys):
    return np.array([(DX[k].p3.iloc[0] if len(DX[k]) else (GX[k].p3.iloc[0] if len(GX[k]) else 0.0)) for k in keys])


def c3_boot(fr, d, n=2000, seed=0):
    rng = np.random.default_rng(seed); out = {}
    for c, v in ((1, None), (2, None), (3, 'strict'), (3, 'medium'), (3, 'lenient')):
        x = d[fr.mask(c, v)]
        bs = np.array([rng.choice(x, len(x)).mean() for _ in range(n)])
        out[f'c{c}' + (f'_{v}' if v else '')] = (float(x.mean()), *np.percentile(bs, [2.5, 97.5]).tolist())
    return out


def summarize(g, fr, d, fp, ni):
    r = dict(per_class=c3_boot(fr, d), weighted={v: list(x) for v, x in g.boot(fr, d).items()})
    if fp is not None:
        r['false_promo_c1'] = float(fp[fr.mask(1)].mean()); r['false_promo_c2'] = float(fp[fr.mask(2)].mean())
        r['fired'] = {f'c{c}': float((ni[fr.mask(c, 'medium')] > 0).mean()) for c in (1, 2, 3)}
    return r


def print_row(nm, r):
    pc = r['per_class']
    print(f'\n== {nm}: ' + ' | '.join(f'{k} {v[0]:+.4f} [{v[1]:+.4f},{v[2]:+.4f}]' for k, v in pc.items()))
    print('   weighted ' + ' '.join(f'{v[:3]} {x[0]:+.4f} [{x[1]:+.4f},{x[2]:+.4f}]' for v, x in r['weighted'].items()), flush=True)
    if 'false_promo_c1' in r:
        print(f"   false-promotion rate c1 {r['false_promo_c1']:.4f} c2 {r['false_promo_c2']:.4f} | fired {r['fired']}", flush=True)


# ---------------------------------------------------------------- final fit
def fit(out, cols_name='M5 shift-safe'):
    import lightgbm as lgb  # noqa
    g, sol, B, F, pool, pu, units, mf = units_all()
    keys = list(units); fr = g.Frame(keys, sol)
    GX, DX = build_tables(g, sol, B, F, pool, units, keys, fr)
    cols = ARMS[cols_name]
    n = {c: (fr.cls == c)[[v in ('all', 'medium') for v in fr.v]].sum() for c in (1, 2, 3)}
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    for name, T, cc, lab in (('gen', GX, cols, lambda k: units[k].ans.astype(int)), ('db', DX, db_cols(cols_name), lambda k: db_labels(units[k]))):
        Xs, ys, ws = [], [], []
        for j, k in enumerate(keys):
            if (fr.cls[j] == 3 and k[1] != 'medium') or not len(T[k]):
                continue
            Xs.append(T[k].reindex(columns=cc).to_numpy(float)); ys.append(lab(k))
            ws.append(np.full(len(T[k]), dv_sh(fr.cls[j]) / n[int(fr.cls[j])]))
        X, y, w = np.vstack(Xs), np.concatenate(ys), np.concatenate(ws)
        lgbm(0).fit(X, y, sample_weight=w / w.mean()).booster_.save_model(str(out / f'c3s_{name}.txt'))
        json.dump(dict(features=cc), open(out / f'c3s_{name}.json', 'w'))
    res = json.load(open(GATE / 'c3s_cv.json'))
    nm = cols_name
    json.dump(dict(policy=res[nm]['deploy'], cols=cols_name, note='P-gen / P-db LightGBM; promotion rule c3_scorer.promote_list'),
              open(out / 'c3s_policy.json', 'w'), indent=1)
    print('saved', out)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('cmd', choices=['prep', 'cv', 'fit', 'cvb'])
    ap.add_argument('--full', action='store_true'); ap.add_argument('--tol', type=float, default=-0.0005)
    ap.add_argument('--out', default=str(GATE / 'c3s_models'))
    a = ap.parse_args()
    if a.cmd == 'prep':
        prep()
    elif a.cmd == 'cv':
        cv(full=a.full, tol=a.tol)
    elif a.cmd == 'cvb':
        pass
    else:
        fit(a.out)


# ================================================================ M5b: class-1-safe, nested CV (ttt_model_designs.md "M5b")
LIB_GUARD = 0.8


def _fit_pred(T, cols, keys, fr, units, lab, train_folds, pred_folds, seeds=(0, 1, 2)):
    n = {c: (fr.cls == c)[[v in ('all', 'medium') for v in fr.v]].sum() for c in (1, 2, 3)}
    Xs, ys, ws = [], [], []
    for j, k in enumerate(keys):
        if fr.fold[j] in train_folds and (fr.cls[j] != 3 or k[1] == 'medium') and len(T[k]):
            Xs.append(T[k].reindex(columns=cols).to_numpy(float)); ys.append(lab(k))
            ws.append(np.full(len(T[k]), dv_sh(fr.cls[j]) / n[int(fr.cls[j])]))
    X, y, w = np.vstack(Xs), np.concatenate(ys), np.concatenate(ws); w = w / w.mean()
    mdls = [lgbm(s).fit(X, y, sample_weight=w) for s in seeds]
    out = {}
    for j, k in enumerate(keys):
        if fr.fold[j] in pred_folds and len(T[k]):
            Xk = T[k].reindex(columns=cols).to_numpy(float)
            out[k] = np.mean([m.predict_proba(Xk)[:, 1] for m in mdls], axis=0)
    return out


def grid_b():
    out = [dict(kind='none', lam=0, tau=1, g=0, kmin=0)]
    for lam, tau, gg, kmin in itertools.product([0.5, 0.75, 1.0, 1.5, 2.0, 3.0], [0.02, 0.05, 0.1, 0.2, 0.3], [1, 2, 3, 5], [1, 2, 3]):
        out.append(dict(kind='m5', lam=lam, tau=tau, g=gg, kmin=kmin))
    return out


def eval_grid_b(units, keys, PG, PD, pols, guard, idx):
    R = np.zeros((len(pols), len(idx))); FP = np.zeros_like(R); NI = np.zeros_like(R)
    for a, j in enumerate(idx):
        k = keys[j]; u = units[k]
        for i, p in enumerate(pols):
            if guard[j] or k not in PG:
                R[i, a] = u.rr0; continue
            lst, ch = promote_list(u, PG[k], PD.get(k, np.zeros(0)), p)
            R[i, a] = rr_of(u, lst); NI[i, a] = len(ch)
            if ch and u.cls != 3:
                ansr = next((r for r, ik in enumerate(lst) if ik in u.aik), None)
                FP[i, a] = float(ansr is not None and any(lst.index(ik) < ansr for ik in ch if ik not in u.aik))
    return R, FP, NI


def cv_b(arms=('M5 shift-safe', 'M5 portable (E2A inputs)'), margin=0.0):
    t0 = time.time()
    g, sol, B, F, pool, pu, units, mf = units_all()
    keys = list(units); fr = g.Frame(keys, sol)
    base = np.array([units[k].rr0 for k in keys])
    GX, DX = build_tables(g, sol, B, F, pool, units, keys, fr)
    guard = np.array([float(mf.at[k[0], 'm_libmax']) >= LIB_GUARD for k in keys])
    print(f'tables {time.time() - t0:.0f}s; library guard blocks c1 {guard[fr.mask(1)].mean():.3f} c2 {guard[fr.mask(2)].mean():.3f} '
          f'c3(med) {guard[fr.mask(3, "medium")].mean():.3f}', flush=True)
    pols = grid_b(); res = {}
    glab = lambda k: units[k].ans.astype(int)
    dlab = lambda k: db_labels(units[k])
    for name in arms:
        gcols, dcols = ARMS[name], db_cols(name)
        Dcv = np.zeros(len(keys)); FPcv = np.zeros(len(keys)); NIcv = np.zeros(len(keys)); chosen = []
        for f in range(5):
            tr = [x for x in range(5) if x != f]
            PG = _fit_pred(GX, gcols, keys, fr, units, glab, tr, [f]); PD = _fit_pred(DX, dcols, keys, fr, units, dlab, tr, [f])
            for gf in tr:     # inner OOF probabilities for the training folds
                tr2 = [x for x in tr if x != gf]
                PG.update(_fit_pred(GX, gcols, keys, fr, units, glab, tr2, [gf]))
                PD.update(_fit_pred(DX, dcols, keys, fr, units, dlab, tr2, [gf]))
            R, FPm, NI = eval_grid_b(units, keys, PG, PD, pols, guard, np.arange(len(keys)))
            D = R - base
            d1, d2, d3, w = g.gains(fr, D, tr)
            ok = (d1 >= margin) & (d2 >= margin)
            i = int(np.argmax(np.where(ok, w['medium'], -9))); chosen.append(pols[i])
            te = fr.fold == f
            Dcv[te], FPcv[te], NIcv[te] = D[i, te], FPm[i, te], NI[i, te]
            print(f'  {name} outer fold {f}: chose {pols[i]} ({time.time() - t0:.0f}s)', flush=True)
        r = summarize(g, fr, Dcv, FPcv, NIcv); r['chosen'] = chosen
        r['vs_safe'] = {v: list(x) for v, x in g.boot(fr, Dcv - np.array([g.apply_policy(units[k], dict(kind='rule', a=0.8, z=-99, smax=1, khi=3, klo=2, g=3))[0] for k in keys]) + base).items()}
        pc = r['per_class']
        r['gate'] = dict(c3_medium_lb=pc['c3_medium'][1] > 0, c1_point=pc['c1'][0] >= -0.001, c1_ub=pc['c1'][2] >= 0,
                         fp_c1=r['false_promo_c1'] <= 0.03, fp_c2=r['false_promo_c2'] <= 0.03)
        r['gate_pass'] = all(r['gate'].values())
        res[name] = r
        print_row(name + ' [M5b nested]', r)
        print('    vs_safe', r['vs_safe'], '\n    gate', r['gate'], 'PASS' if r['gate_pass'] else 'FAIL', flush=True)
    json.dump(res, open(GATE / 'c3s_cv_m5b.json', 'w'), indent=1, default=float)
    print(f'done {time.time() - t0:.0f}s')
    return res


if __name__ == '__main__' and len(sys.argv) > 1 and sys.argv[1] == 'cvb':
    cv_b()
