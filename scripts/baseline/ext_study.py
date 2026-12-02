"""External-library rank-1 rule on the holdout: sweep (cosine, peaks, own-library guard) over the v12 OOF order.
e180 molecules (Enveda in-house) show the false-promotion rate; np_ex/public show reach (may include library leakage).

  python -I scripts/baseline/ext_study.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'scripts/baseline'))
import ext_lib  # noqa: E402

W = {1: .28, 2: .2, 3: .52}
CACHE = ROOT / 'data/holdout_lenient/gate2/ext_hits_holdout.parquet'


def main():
    sol = pd.read_csv(ROOT / 'kaggle_pkg/out_holdout_eval_pf2/per_molecule.csv').set_index('molecule_id')
    G = pd.read_parquet(ROOT / 'data/holdout_lenient/gate2/s2_oof_scores.parquet')
    own = G.groupby('molecule_id').lib_max.max()
    G = G.sort_values(['molecule_id', 'final_score'], ascending=[True, False]).drop_duplicates(['molecule_id', 'ik14'])
    G = G.groupby('molecule_id').head(25)
    if CACHE.exists():
        H = pd.read_parquet(CACHE)
    else:
        H = ext_lib.search(str(ROOT / 'data/holdout/test.parquet'), str(ROOT / 'kaggle_pkg/out_ext_build/extlib'), holdout_fix=True)
        H.to_parquet(CACHE)
    truth = sol.ik14

    def rr(lists):
        out = {}
        for m, ks in lists.items():
            t = truth.get(m)
            out[m] = 1 / (ks.index(t) + 1) if t in ks else 0.0
        return pd.Series(out).reindex(sol.index).fillna(0)

    base_lists = {m: list(d.ik14) for m, d in G.groupby('molecule_id')}
    base = rr(base_lists)

    def w(x, mask=None):
        s = sol if mask is None else sol[mask]
        return sum(x.reindex(s.index)[s.sim_class == c].mean() * v for c, v in W.items() if (s.sim_class == c).any())

    rows = []
    for tau in (0.70, 0.75, 0.80, 0.85, 0.90):
        for k in (3, 4, 6):
            for omax in (0.87, 0.90, 1.01):
                ok = H[(H.ext_cos >= tau) & (H.ext_npk >= k)]
                ok = ok[own.reindex(ok.molecule_id).fillna(0).to_numpy() < omax]
                best = ok.sort_values(['molecule_id', 'ext_cos'], ascending=[True, False]).drop_duplicates('molecule_id')
                L = dict(base_lists)
                for m, ik in zip(best.molecule_id, best.ik14):
                    L[m] = [ik] + [x for x in L.get(m, []) if x != ik][:24]
                r = rr(L)
                d = r - base
                prom = best.molecule_id.nunique()
                right = int((best.ik14.values == truth.reindex(best.molecule_id).values).sum())
                rows.append((tau, k, omax, prom, right, w(r) - w(base), w(r, sol.source == 'e180') - w(base, sol.source == 'e180'),
                             w(r, sol.source == 'np_ex') - w(base, sol.source == 'np_ex'),
                             w(r, sol.source == 'public') - w(base, sol.source == 'public'), int((d < 0).sum())))
    R = pd.DataFrame(rows, columns=['tau', 'peaks', 'own_max', 'promoted', 'promoted_right', 'd_all', 'd_e180', 'd_np_ex', 'd_public', 'n_hurt'])
    pd.set_option('display.width', 200)
    print(f'holdout hits: {H.molecule_id.nunique()} molecules with any external precursor match')
    print(R.round(4).to_string(index=False))


if __name__ == '__main__':
    main()
