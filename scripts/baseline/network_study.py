"""Network rerank on the holdout OOF lists (3-seed frag_analog_fwd variant lists from casmi26-holdout-eval-s3).
Scores with the official metric key (tautomer-canonical, stereo-free InChIKey14).

  python -I scripts/baseline/network_study.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'scripts/baseline'))
import network  # noqa: E402
from dedup_study import key  # noqa: E402

W = {1: .28, 2: .2, 3: .52}


def main():
    sol = pd.read_csv(ROOT / 'kaggle_pkg/out_holdout_eval_pf2/per_molecule.csv').set_index('molecule_id')
    S = pd.read_csv(ROOT / 'kaggle_pkg/out_holdout_eval_s3/oof_stage2_frag_analog_fwd_s3.csv')
    lists = {m: s.split(';') for m, s in zip(S.molecule_id, S.smiles)}
    q = pd.read_parquet(ROOT / 'data/holdout/test.parquet')
    kc = {}

    def rr(L):
        out = {}
        for m, lst in L.items():
            t = sol.ik14.get(m)
            ks = []
            for s in lst:
                if s not in kc:
                    kc[s] = key(s)
                ks.append(kc[s])
            out[m] = 1 / (ks.index(t) + 1) if t in ks else 0.0
        return pd.Series(out).reindex(sol.index).fillna(0)

    def w(x, mask=None):
        s = sol if mask is None else sol[mask]
        return sum(x.reindex(s.index)[s.sim_class == c].mean() * v for c, v in W.items() if (s.sim_class == c).any())

    base = rr(lists)
    print(f'base {w(base):.4f}', flush=True)
    spec = network.pooled_spectra(q)
    E = network.edges(spec)
    print(f'{len(spec)} molecules, {len(E)} edges', flush=True)
    network.edges = lambda spec, prefilter=30: E          # reuse links across lambdas
    rng = np.random.default_rng(0)
    for lam in (0.15, 0.25, 0.35, 0.5):
        L, st = network.rerank(lists, q, lam=lam)
        r = rr(L)
        d = r - base
        g = {c: d[sol.sim_class == c].values for c in W}
        bs = [sum(W[c] * rng.choice(g[c], len(g[c])).mean() for c in W) for _ in range(1000)]
        lo, hi = np.percentile(bs, [2.5, 97.5])
        print(f'lam {lam}: {w(r):.4f} ({w(r) - w(base):+.4f} [{lo:+.4f},{hi:+.4f}]) e180 {w(r, sol.source == "e180") - w(base, sol.source == "e180"):+.4f} '
              f'np_ex {w(r, sol.source == "np_ex") - w(base, sol.source == "np_ex"):+.4f} public {w(r, sol.source == "public") - w(base, sol.source == "public"):+.4f} '
              f'rank1 changed {st["rank1_changed"]}', flush=True)


if __name__ == '__main__':
    main()
