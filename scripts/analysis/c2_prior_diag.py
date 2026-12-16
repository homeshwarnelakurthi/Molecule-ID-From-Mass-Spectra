"""C2P diagnostics (report only, not gating): per holdout source (np_ex / public / e180) OOF deltas of the C2P arms, and
two explanatory arms that were not pre-registered: A8_ext (any external-DB membership = 'not a library-only structure')
and A9_chl|ext (ChEBI/LMSD membership with an ext term at the same weight subtracted out is not separable, so instead:
ChEBI/LMSD applied only among ext candidates, library-only candidates get chl = 0 AND are ranked as by blend).

python scripts/analysis/c2_prior_diag.py data/work/c2p_feats.parquet data/work/c2p_answers.csv \
    data/holdout/solution_meta.csv <dump_top100.json ...>"""
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from c2_prior_cv import CW, GUARDS, WS, build_policies, rerank, rr, z  # noqa: E402


def main():
    feats = pd.read_parquet(sys.argv[1]); ansd = pd.read_csv(sys.argv[2], dtype={'mid': str})
    meta = pd.read_csv(sys.argv[3])
    src = dict(zip(meta.molecule_id.astype(str), meta.source))
    D = {}
    for p in sys.argv[4:]: D.update(json.load(open(p)))
    mids = sorted(D)
    npans = dict(zip(ansd.mid, ansd['np']))
    FM = {}
    for mid, g in feats.groupby('mid'):
        g = g.sort_values('pos')
        sm = g.srcmask.values.astype(np.int64)
        ext = ((sm & ~1) > 0).astype(float)
        FM[mid] = dict(np=g['np'].values, pcl=g.pcl.values, chl=g.chl.values, hal=g.hal.values, sp=g.sp.values,
                       npl=z(g.npl.values), cx=z(g.cx.values), ext=ext, libonly=1 - ext)
    cls = np.array([D[m]['sim_class'] for m in mids])
    srcs = np.array([src[m] for m in mids])
    isnp = np.array([bool(npans[m]) for m in mids])
    lo_share = np.array([FM[m]['libonly'].mean() for m in mids])
    for c in (1, 2):
        for s in ('np_ex', 'public', 'e180'):
            k = (cls == c) & (srcs == s)
            if k.sum():
                print(f'class {c} {s:7s} n {k.sum():4d}  answer NP {isnp[k].mean():.2f}  answer in top-100 '
                      f'{np.mean([D[m]["ans"] in D[m]["keys"] for m in np.array(mids)[k]]):.2f}  '
                      f'library-only share of list {lo_share[k].mean():.2f}')
    pol = build_policies()
    pol += [('A8_ext', {'ext': w}, g) for g in GUARDS for w in WS if w != 0]
    pol += [('A9_chl_ext', {'chl': a, 'ext': b}, g) for g in GUARDS for a in (0, .05, .1, .2, .3) for b in (0, .05, .1, .2, .3)
            if a or b]
    R = np.array([[rr(rerank(D[m], FM[m], w, g), D[m]['ans']) for m in mids] for (_, w, g) in pol])
    dl = R - R[0][None]

    def wdelta(idx, rows):
        return sum(CW[c] * dl[rows][:, idx[cls[idx] == c]].mean(1) for c in (1, 2))

    rng = np.random.default_rng(2026)
    fold = np.zeros(len(mids), int)
    for c in (1, 2):
        ii = np.where(cls == c)[0]; rng.shuffle(ii); fold[ii] = np.arange(len(ii)) % 5
    names = ['primary', 'A1_np', 'A5_pcl', 'A6_chl', 'A7_combo', 'A8_ext', 'A9_chl_ext']
    nprim = len(build_policies())
    for name in names:
        rows = np.arange(nprim) if name == 'primary' else np.array([0] + [i for i, p in enumerate(pol) if p[0] == name])
        oof = np.zeros(len(mids)); picks = []
        for f in range(5):
            tr = np.where(fold != f)[0]; te = np.where(fold == f)[0]
            b = int(rows[np.argmax(wdelta(tr, rows))]); picks.append(pol[b][1:]); oof[te] = dl[b, te]
        parts = []
        for c in (1, 2):
            for s in ('np_ex', 'public', 'e180'):
                k = (cls == c) & (srcs == s)
                if k.sum(): parts.append(f'c{c}/{s} {oof[k].mean():+.4f}')
        w = CW[1] * oof[cls == 1].mean() + CW[2] * oof[cls == 2].mean()
        print(f'{name:11s} W {w:+.4f} | ' + '  '.join(parts) + f' | picks {picks[:2]}...', flush=True)
    # bootstrap CI for the primary pick on the most test-like subsets
    rows = np.arange(nprim); oof = np.zeros(len(mids))
    for f in range(5):
        tr = np.where(fold != f)[0]; te = np.where(fold == f)[0]
        oof[te] = dl[int(rows[np.argmax(wdelta(tr, rows))]), te]
    brng = np.random.default_rng(7)
    for lab, k in (('c1/np_ex', (cls == 1) & (srcs == 'np_ex')), ('c2/np_ex', (cls == 2) & (srcs == 'np_ex')),
                   ('c1/public', (cls == 1) & (srcs == 'public')), ('c2/public', (cls == 2) & (srcs == 'public'))):
        ii = np.where(k)[0]
        bs = [oof[brng.choice(ii, len(ii))].mean() for _ in range(4000)]
        lo, hi = np.percentile(bs, [2.5, 97.5])
        print(f'primary {lab:9s} n {len(ii):3d} delta {oof[ii].mean():+.4f} [{lo:+.4f},{hi:+.4f}]  '
              f'up {int((oof[ii] > 0).sum())} down {int((oof[ii] < 0).sum())}')


if __name__ == '__main__':
    main()
