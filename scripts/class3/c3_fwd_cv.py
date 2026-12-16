"""M5c: forward-model (ICEBERG / GLACIER) evidence for generated class-3 candidates (research/ttt_model_designs.md, M5c).

Re-uses the M5b machinery of c3_scorer.py (units, FragFormer / MetFrag tables, nested CV, expected-RR promotion, never
rank 1, library guard m_libmax >= 0.8) and adds FWD features from per-spectrum forward cosines:
  cached DB rows   kaggle_pkg/out_fwd_holdout_150/fwd{,_gl}_holdout_top150_pairs.parquet
  new rows         kernel homeshwarrao/casmi26-c3-fwd -> kaggle_pkg/out_c3_fwd/c3_fwd_{ice,gl}_pairs.parquet
Arms: A primary (M5b primary + FWD), B portable (+FWD), C M5b primary reference (no FWD), D fwd-lean (report only).

  python -I scripts/class3/c3_fwd_cv.py parity     # cached vs recomputed DB cosines
  python -I scripts/class3/c3_fwd_cv.py cv         # -> data/holdout_lenient/gate2/c3_fwd_cv.json
"""
import json, sys, time, warnings
warnings.filterwarnings('ignore', category=RuntimeWarning)
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'scripts/class3'))
import c3_scorer as cs  # noqa: E402

GATE = ROOT / 'data/holdout_lenient/gate2'
OLD = ROOT / 'kaggle_pkg/out_fwd_holdout_150'
NEW = ROOT / 'kaggle_pkg/out_c3_fwd'
MSG = OLD / 'fwd_holdout_msg_flags.csv'
FWD_F = ['ice_mean', 'ice_max', 'gl_mean', 'gl_max', 'ice_ncov', 'ice_d_lead', 'gl_d_lead', 'ice_d_best', 'gl_d_best',
         'ice_z', 'gl_z', 'ice_rk', 'gl_rk', 'fwd_z']
ARMS = {
    'A primary +FWD': (cs.PRIMARY + FWD_F, cs.DB_F + FWD_F),
    'B portable +FWD': (cs.ARMS['M5 portable (E2A inputs)'] + FWD_F, cs.DB_PORT + FWD_F),
    'C M5b primary (no FWD, reference)': (cs.PRIMARY, cs.DB_F),
    'D fwd-lean (report only)': (cs.GEN_SAFE + FWD_F + ['same_f_lead', 'n_spectra', 'mass'],
                                 ['rank', 'same_f_lead', 'r_fp_lead', 'n_spectra', 'mass'] + FWD_F),
}
SAFE_POL = dict(kind='rule', a=0.8, z=-99, smax=1, khi=3, klo=2, g=3)


def pairs():
    """Per (molecule, ik14, model) mean / max / n over covered spectra; recomputed rows override cached ones."""
    out = {}
    for tag, old, new in (('ice', 'fwd_holdout_top150_pairs', 'c3_fwd_ice_pairs'), ('gl', 'fwd_gl_holdout_top150_pairs', 'c3_fwd_gl_pairs')):
        P0 = pd.read_parquet(OLD / f'{old}.parquet', columns=['molecule_id', 'ik14', 'spectrum_id', 'fwd_cos'])
        P1 = pd.read_parquet(NEW / f'{new}.parquet', columns=['molecule_id', 'ik14', 'spectrum_id', 'fwd_cos'])
        k1 = pd.MultiIndex.from_frame(P1[['molecule_id', 'ik14']].drop_duplicates())
        P0 = P0[~pd.MultiIndex.from_frame(P0[['molecule_id', 'ik14']]).isin(k1)]
        P = pd.concat([P0, P1])
        a = P.groupby(['molecule_id', 'ik14']).fwd_cos.agg(['mean', 'max', 'size'])
        out[tag] = {k: v for k, v in zip(a.index, a.to_numpy(float))}
    return out


def parity():
    C = pd.read_parquet(ROOT / 'kaggle_pkg/c3_fwd/data/c3_fwd_cands.parquet')
    par = C[C.src == 'parity'][['molecule_id', 'ik14']]
    res = {}
    for tag, old, new in (('ice', 'fwd_holdout_top150_pairs', 'c3_fwd_ice_pairs'), ('gl', 'fwd_gl_holdout_top150_pairs', 'c3_fwd_gl_pairs')):
        P0 = pd.read_parquet(OLD / f'{old}.parquet').merge(par)
        P1 = pd.read_parquet(NEW / f'{new}.parquet').merge(par)
        m = P0.merge(P1, on=['molecule_id', 'ik14', 'spectrum_id'], suffixes=('_old', '_new'))
        r = float(np.corrcoef(m.fwd_cos_old, m.fwd_cos_new)[0, 1]) if len(m) > 2 else float('nan')
        res[tag] = dict(pairs_old=len(P0), pairs_new=len(P1), matched=len(m), r=r,
                        max_abs=float((m.fwd_cos_old - m.fwd_cos_new).abs().max()) if len(m) else None)
    print(json.dumps(res, indent=1))
    return res


def add_fwd(units, keys, GX, DX, FW):
    nan3 = np.full(3, np.nan)
    for k in keys:
        u = units[k]; m = k[0]
        base = u.base[:25]
        f = {}
        for tag in ('ice', 'gl'):
            d = FW[tag]
            gv = np.array([d.get((m, i), nan3) for i in u.ik]).reshape(-1, 3)
            dv = np.array([d.get((m, i), nan3) for i in base]).reshape(-1, 3)
            allm = np.r_[dv[:, 0], gv[:, 0]]; fin = allm[np.isfinite(allm)]
            mu, sd = (fin.mean(), fin.std() + 1e-3) if len(fin) else (0.0, 1.0)
            srt = np.sort(fin)[::-1]
            lead = dv[0, 0] if len(dv) else np.nan
            best = np.nanmax(dv[:, 0]) if len(dv) and np.isfinite(dv[:, 0]).any() else np.nan
            for name, v in (('g', gv), ('d', dv)):
                x = v[:, 0]
                f[(name, f'{tag}_mean')] = x; f[(name, f'{tag}_max')] = v[:, 1]
                if tag == 'ice':
                    f[(name, 'ice_ncov')] = v[:, 2]
                f[(name, f'{tag}_d_lead')] = x - lead; f[(name, f'{tag}_d_best')] = x - best
                f[(name, f'{tag}_z')] = (x - mu) / sd
                f[(name, f'{tag}_rk')] = np.where(np.isfinite(x), np.searchsorted(-srt, -np.nan_to_num(x, nan=-9), side='left') + 1.0, np.nan)
        for name, T in (('g', GX), ('d', DX)):
            if not len(T[k]):
                continue
            for (nm, c), v in f.items():
                if nm == name:
                    T[k][c] = v
            T[k]['fwd_z'] = np.nanmean(np.c_[T[k]['ice_z'], T[k]['gl_z']], 1) if len(T[k]) else []


def eval_grid_c(units, keys, PG, PD, pols, guard):
    """rr, false promotion (an inserted non-answer placed above the DB answer that was in the base top 25, also when the
    answer is pushed out of the top 25) and number inserted, per policy x unit."""
    n = len(keys)
    R = np.zeros((len(pols), n)); FP = np.zeros_like(R); NI = np.zeros_like(R)
    for a, k in enumerate(keys):
        u = units[k]
        dbans = next((r for r, ik in enumerate(u.base[:25]) if ik in u.aik), None)
        for i, p in enumerate(pols):
            if guard[a] or k not in PG:
                R[i, a] = u.rr0; continue
            lst, ch = cs.promote_list(u, PG[k], PD.get(k, np.zeros(0)), p)
            R[i, a] = cs.rr_of(u, lst); NI[i, a] = len(ch)
            if ch and u.cls != 3 and dbans is not None:
                ansr = next((r for r, ik in enumerate(lst) if ik in u.aik), 99)
                FP[i, a] = float(any(lst.index(ik) < ansr for ik in ch if ik not in u.aik and ik in lst))
    return R, FP, NI


def cv(arms=None, seeds=(0, 1, 2)):
    t0 = time.time()
    g, sol, B, F, pool, pu, units, mf = cs.units_all()
    keys = list(units); fr = g.Frame(keys, sol)
    base = np.array([units[k].rr0 for k in keys])
    GX, DX = cs.build_tables(g, sol, B, F, pool, units, keys, fr)
    FW = pairs()
    add_fwd(units, keys, GX, DX, FW)
    gcov = np.mean([np.isfinite(GX[k].ice_mean).mean() for k in keys if len(GX[k])])
    print(f'tables {time.time() - t0:.0f}s; generated rows with ICEBERG cosine {gcov:.3f}', flush=True)
    guard = np.array([float(mf.at[k[0], 'm_libmax']) >= cs.LIB_GUARD for k in keys])
    dbin = np.array([any(ik in units[k].aik for ik in units[k].base[:25]) for k in keys])
    msg = pd.read_csv(MSG).set_index('molecule_id').answer_in_msg.reindex(fr.m).fillna(False).to_numpy(bool)
    safe = np.array([g.apply_policy(units[k], SAFE_POL)[0] for k in keys]) - base
    pols = cs.grid_b()
    glab = lambda k: units[k].ans.astype(int)
    dlab = lambda k: cs.db_labels(units[k])
    res = {'_meta': dict(gen_fwd_cov=float(gcov), guard={c: float(guard[fr.mask(c, 'medium')].mean()) for c in (1, 2, 3)},
                         dbans_in_top25={c: float(dbin[fr.mask(c)].mean()) for c in (1, 2)},
                         msg_answer_share={c: float(msg[fr.mask(c, 'medium')].mean()) for c in (1, 2, 3)})}
    res['SAFE'] = dict(per_class=cs.c3_boot(fr, safe), weighted={v: list(x) for v, x in g.boot(fr, safe).items()})
    from sklearn.metrics import roc_auc_score
    for name in (arms or ARMS):
        gcols, dcols = ARMS[name]
        Dcv = np.zeros(len(keys)); FPcv = np.zeros(len(keys)); NIcv = np.zeros(len(keys)); chosen = []
        oof_g = {}
        for f in range(5):
            tr = [x for x in range(5) if x != f]
            PG = cs._fit_pred(GX, gcols, keys, fr, units, glab, tr, [f], seeds)
            PD = cs._fit_pred(DX, dcols, keys, fr, units, dlab, tr, [f], seeds)
            oof_g.update(PG)
            for gf in tr:
                tr2 = [x for x in tr if x != gf]
                PG.update(cs._fit_pred(GX, gcols, keys, fr, units, glab, tr2, [gf], seeds))
                PD.update(cs._fit_pred(DX, dcols, keys, fr, units, dlab, tr2, [gf], seeds))
            R, FPm, NI = eval_grid_c(units, keys, PG, PD, pols, guard)
            D = R - base
            d1, d2, d3, w = g.gains(fr, D, tr)
            ok = (d1 >= 0) & (d2 >= 0)
            i = int(np.argmax(np.where(ok, w['medium'], -9))); chosen.append(pols[i])
            te = fr.fold == f
            Dcv[te], FPcv[te], NIcv[te] = D[i, te], FPm[i, te], NI[i, te]
            print(f'  {name} outer fold {f}: chose {pols[i]} ({time.time() - t0:.0f}s)', flush=True)
        trk = [k for j, k in enumerate(keys) if (fr.cls[j] != 3 or k[1] == 'medium') and k in oof_g and len(GX[k])]
        auc = roc_auc_score(np.concatenate([units[k].ans for k in trk]), np.concatenate([oof_g[k] for k in trk]))
        r = cs.summarize(g, fr, Dcv, FPcv, NIcv)
        r['pgen_oof_auc'] = float(auc); r['chosen'] = chosen
        r['fp_cond'] = {f'c{c}': float(FPcv[fr.mask(c) & dbin].mean()) for c in (1, 2)}
        r['vs_safe'] = {v: list(x) for v, x in g.boot(fr, Dcv - safe).items()}
        cl = ~msg
        sub = g.Frame([k for j, k in enumerate(keys) if cl[j]], sol)
        r['vs_safe_msg_clean'] = {v: list(x) for v, x in g.boot(sub, (Dcv - safe)[cl]).items()}
        r['n_msg_clean'] = {c: int(sub.mask(c, 'medium').sum()) for c in (1, 2, 3)}
        r['_D'] = Dcv.tolist()
        pc = r['per_class']; vs = r['vs_safe']['medium']
        r['gate'] = dict(w_vs_safe_ge_0004=vs[0] >= 0.004, w_vs_safe_lb_gt_0=vs[1] > 0, c1_ge_m0001=pc['c1'][0] >= -0.001,
                         c2_ge_m0002=pc['c2'][0] >= -0.002, fp_c1=r['fp_cond']['c1'] <= 0.03, fp_c2=r['fp_cond']['c2'] <= 0.03,
                         msg_clean_ge_0002=r['vs_safe_msg_clean']['medium'][0] >= 0.002)
        r['gate_pass'] = all(r['gate'].values())
        res[name] = r
        cs.print_row(name, r)
        print(f"    P-gen OOF AUC {auc:.4f}; fp_cond {r['fp_cond']}; vs SAFE {r['vs_safe']}\n    msg-clean vs SAFE {r['vs_safe_msg_clean']}"
              f"\n    gate {r['gate']} -> {'PASS' if r['gate_pass'] else 'FAIL'}", flush=True)
    # paired FWD increment A - C
    if 'A primary +FWD' in res and 'C M5b primary (no FWD, reference)' in res:
        dA = np.array(res['A primary +FWD']['_D']); dC = np.array(res['C M5b primary (no FWD, reference)']['_D'])
        res['A_minus_C'] = {v: list(x) for v, x in g.boot(fr, dA - dC).items()}
        print('FWD increment A - C', res['A_minus_C'], flush=True)
    json.dump(res, open(GATE / 'c3_fwd_cv.json', 'w'), indent=1, default=float)
    print(f'done {time.time() - t0:.0f}s')
    return res


if __name__ == '__main__':
    cmd = sys.argv[1] if len(sys.argv) > 1 else 'cv'
    if cmd == 'parity':
        parity()
    else:
        cv(sys.argv[2:] or None)
