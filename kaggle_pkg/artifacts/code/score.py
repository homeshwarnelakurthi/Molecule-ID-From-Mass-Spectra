"""Score a submission on the local holdout (data/holdout) with the official metric.

Wraps scripts/casmi_metric.py: the per-molecule reciprocal rank uses the metric's own
canonicalize_smiles_to_ik14 / heavy_atom_composition, and the overall mean is cross-checked
against casmi_metric.score().

CAVEAT: the official key is canonicalized with RDKit 2026.03.3; this venv has a different RDKit.
TautomerEnumerator output changes between releases, so a handful of molecules can flip
match/no-match versus Kaggle. Differences between two submissions scored with the same local RDKit
are unaffected in expectation, but absolute numbers can differ slightly from Kaggle.

Usage
  python -I scripts/validation/score.py SUB.csv                       # report
  python -I scripts/validation/score.py SUB.csv --baseline OLD.csv    # paired comparison
  python -I scripts/validation/score.py SUB.csv --shares 0.28,0.20,0.52 --boot 2000
  python -I scripts/validation/score.py --calibrate lb.csv            # fit class shares to LB scores
       lb.csv columns: holdout_submission,lb_score (one row per submitted variant)
  python -I scripts/validation/score.py SUB.csv --per-molecule out.csv
"""
import argparse
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'scripts'))
import casmi_metric as cm  # noqa: E402

HOLDOUT = ROOT / 'data' / 'holdout'
DEFAULT_SHARES = (0.28, 0.20, 0.52)


def _load(holdout):
    sol = pd.read_csv(Path(holdout) / 'solution.csv')
    meta = pd.read_csv(Path(holdout) / 'solution_meta.csv')
    return sol, meta


def per_molecule_rr(solution, submission, max_rank=25):
    """Reciprocal rank per molecule_id, identical logic to casmi_metric.score()."""
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        cm.install_dependencies()
    guesses = {}
    for mid, raw in zip(submission['molecule_id'], submission['smiles']):
        g = [c.strip() for c in str(raw).split(';') if c.strip()]
        if len(g) > max_rank:
            raise ValueError(f'{mid}: {len(g)} guesses > {max_rank}')
        guesses[mid] = g
    cache, gate = {}, {}
    rr = {}
    for mid, ans in zip(solution['molecule_id'], solution['smiles']):
        cands = [x for x in str(ans).split(',') if x]
        acc = {k for k in map(cm.canonicalize_smiles_to_ik14, cands) if k}
        keys = {k for k in map(cm.heavy_atom_composition, cands) if k}
        score = 0.0
        for rank, gs in enumerate(guesses.get(mid, []), 1):
            if gs not in gate:
                gate[gs] = cm.heavy_atom_composition(gs)
            if gate[gs] not in keys:
                continue
            if gs not in cache:
                cache[gs] = cm.canonicalize_smiles_to_ik14(gs)
            if cache[gs] in acc:
                score = 1.0 / rank
                break
        rr[mid] = score
    return pd.Series(rr, name='rr')


def structure_table(rr, meta):
    """Average draws of the same structure -> one row per ik14 (the bootstrap unit)."""
    d = meta.merge(rr.rename('rr'), left_on='molecule_id', right_index=True, how='left')
    d['rr'] = d['rr'].fillna(0.0)
    agg = d.groupby('ik14').agg(rr=('rr', 'mean'), sim_class=('sim_class', 'first'), source=('source', 'first'),
                                split=('split', 'first'), Usage=('Usage', 'first'),
                                msg_clean=('msg_clean_proxy', 'first'))
    return agg


def weighted(st, shares, col='rr'):
    m = st.groupby('sim_class')[col].mean()
    w = np.array([shares[c - 1] for c in m.index])
    return float((m.values * w).sum() / w.sum()), m


def bootstrap(st, shares, n, rng, col='rr'):
    """Stratified (by class) bootstrap over structures of the class-weighted mean."""
    groups = [st.loc[st.sim_class == c, col].to_numpy() for c in (1, 2, 3)]
    out = np.empty(n)
    for b in range(n):
        tot, wsum = 0.0, 0.0
        for c, g in enumerate(groups):
            if len(g):
                tot += shares[c] * g[rng.integers(0, len(g), len(g))].mean()
                wsum += shares[c]
        out[b] = tot / wsum
    return out


def report(st, shares, nboot, rng, label=''):
    w, per = weighted(st, shares)
    bs = bootstrap(st, shares, nboot, rng)
    lo, hi = np.percentile(bs, [2.5, 97.5])
    print(f'{label}weighted MRR (shares {shares}) = {w:.4f}  95% CI [{lo:.4f}, {hi:.4f}]  (n={len(st)} structures)')
    tab = st.groupby(['sim_class', 'source'])['rr'].agg(['mean', 'count', 'sem'])
    print(tab.round(4).to_string())
    for c, v in per.items():
        print(f'  class {c}: {v:.4f}')
    for name, mask in [('dev', st.split == 'dev'), ('lockbox', st.split == 'lockbox'),
                       ('MSG-clean proxy', st.msg_clean.astype(bool)),
                       ('timsTOF only', st.source.isin(['np_ex', 'e180'])),
                       ('NP examples', st.source == 'np_ex')]:
        sub = st[mask]
        if len(sub) and sub.sim_class.nunique():
            print(f'  {name:16s} weighted={weighted(sub, shares)[0]:.4f} (n={len(sub)})')
    return w


def calibrate(lb_csv, holdout, step=0.02):
    """Fit class shares (simplex grid) so that weighted holdout MRR best predicts LB scores.

    Also fits an affine offset a + b*pred, because holdout-vs-test difficulty differs; with <4
    submissions only the shares-without-affine solution is reported.
    """
    sol, meta = _load(holdout)
    lb = pd.read_csv(lb_csv)
    per = []
    for p in lb.holdout_submission:
        st = structure_table(per_molecule_rr(sol, pd.read_csv(p)), meta)
        per.append(st.groupby('sim_class').rr.mean().reindex([1, 2, 3]).values)
    X = np.array(per)
    y = lb.lb_score.values
    best = None
    grid = np.arange(0, 1 + 1e-9, step)
    for a in grid:
        for b in grid:
            c = 1 - a - b
            if c < -1e-9:
                continue
            pred = X @ np.array([a, b, c])
            err = float(((pred - y) ** 2).mean())
            if best is None or err < best[0]:
                best = (err, a, b, c)
    err, a, b, c = best
    print(f'per-class holdout MRR:\n{pd.DataFrame(X, columns=["c1", "c2", "c3"], index=lb.holdout_submission).round(4)}')
    print(f'best shares c1={a:.2f} c2={b:.2f} c3={c:.2f}  RMSE={err ** 0.5:.4f}')
    # profile: all share vectors within RMSE+0.004 (public-LB noise floor ~0.04 SE, so be humble)
    ok = []
    for a2 in grid:
        for b2 in grid:
            c2 = 1 - a2 - b2
            if c2 < -1e-9:
                continue
            e = float((((X @ np.array([a2, b2, c2])) - y) ** 2).mean()) ** 0.5
            if e <= err ** 0.5 + 0.004:
                ok.append((a2, b2, c2))
    ok = np.array(ok)
    print(f'shares within RMSE+0.004: c1 {ok[:, 0].min():.2f}-{ok[:, 0].max():.2f}, '
          f'c2 {ok[:, 1].min():.2f}-{ok[:, 1].max():.2f}, c3 {ok[:, 2].min():.2f}-{ok[:, 2].max():.2f}')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('submission', nargs='?')
    ap.add_argument('--holdout', default=str(HOLDOUT))
    ap.add_argument('--baseline')
    ap.add_argument('--shares', default=','.join(map(str, DEFAULT_SHARES)))
    ap.add_argument('--boot', type=int, default=2000)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--per-molecule')
    ap.add_argument('--calibrate')
    ap.add_argument('--skip-official-check', action='store_true')
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)
    shares = tuple(float(x) for x in args.shares.split(','))

    if args.calibrate:
        calibrate(args.calibrate, args.holdout)
        return

    sol, meta = _load(args.holdout)
    sub = pd.read_csv(args.submission)
    rr = per_molecule_rr(sol, sub)
    if not args.skip_official_check:
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            off = cm.score(sol, sub[sub.molecule_id.isin(sol.molecule_id)].reset_index(drop=True), 'molecule_id')
        assert abs(off - rr.mean()) < 1e-9, (off, rr.mean())
        print(f'official score() on all holdout molecules (unweighted) = {off:.4f}')
    st = structure_table(rr, meta)
    report(st, shares, args.boot, rng)
    pub = st[st.Usage == 'Public']
    print(f'  pseudo-public ({len(pub)}) weighted={weighted(pub, shares)[0]:.4f}  '
          f'pseudo-private ({(st.Usage != "Public").sum()}) weighted={weighted(st[st.Usage != "Public"], shares)[0]:.4f}')
    if args.per_molecule:
        meta.merge(rr.rename('rr'), left_on='molecule_id', right_index=True).to_csv(args.per_molecule, index=False)

    if args.baseline:
        rb = per_molecule_rr(sol, pd.read_csv(args.baseline))
        sb = structure_table(rb, meta)
        d = st[['sim_class', 'source', 'split', 'Usage', 'msg_clean']].copy()
        d['rr'] = st.rr - sb.rr.reindex(st.index)
        q = float((d.rr.abs() > 1e-12).mean())
        w, per = weighted(d, shares)
        bs = bootstrap(d, shares, args.boot, rng)
        lo, hi = np.percentile(bs, [2.5, 97.5])
        verdict = 'BETTER' if lo > 0 else ('WORSE' if hi < 0 else 'no detectable difference')
        print(f'\nPAIRED vs baseline: delta weighted = {w:+.4f}  95% CI [{lo:+.4f}, {hi:+.4f}]  -> {verdict}')
        print(f'  share of structures that changed q = {q:.3f}; per-class delta: '
              + ', '.join(f'c{c}={v:+.4f}' for c, v in per.items()))
        for src, g in d.groupby('source'):
            print(f'  source {src:7s} delta={g.rr.mean():+.4f} (n={len(g)})')
        print(f'  P(delta>0) bootstrap = {(bs > 0).mean():.3f}')


if __name__ == '__main__':
    main()
