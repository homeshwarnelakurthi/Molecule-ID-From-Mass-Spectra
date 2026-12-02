"""Metric-key dedup study: how many top-25 slots hold a second copy of the same tautomer-canonical InChIKey14,
and what removing them is worth on the holdout OOF lists (lower bound: no backfill)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem.MolStandardize import rdMolStandardize

RDLogger.DisableLog('rdApp.*')
TE = rdMolStandardize.TautomerEnumerator()
W = {1: .28, 2: .2, 3: .52}


def key(s):
    try:
        m = Chem.MolFromSmiles(s)
        if m is None:
            return None
        Chem.RemoveStereochemistry(m)
        return Chem.MolToInchiKey(TE.Canonicalize(m))[:14]
    except Exception:  # noqa: BLE001
        return None


def main(sub, sol_path):
    S = pd.read_csv(sub)
    sol = pd.read_csv(sol_path).set_index('molecule_id')
    tk = pd.read_csv(Path(sol_path).parent / 'holdout_structures.csv') if False else None
    truth = sol.ik14
    rr0, rr1, ndup = {}, {}, 0
    for r in S.itertuples():
        ks = [key(s) for s in r.smiles.split(';')]
        seen, ded = set(), []
        for k in ks:
            if k is not None and k not in seen:
                seen.add(k)
                ded.append(k)
        ndup += len(ks) - len(ded)
        t = truth.get(r.molecule_id)
        rr0[r.molecule_id] = 1 / (ks.index(t) + 1) if t in ks else 0
        rr1[r.molecule_id] = 1 / (ded.index(t) + 1) if t in ded else 0
    a, b = pd.Series(rr0), pd.Series(rr1)
    cls = sol.sim_class.reindex(a.index)
    w = lambda x: sum(x[cls == c].mean() * v for c, v in W.items())
    print(f'lists {len(S)}, duplicate slots {ndup} ({ndup / len(S):.2f}/list), molecules improved {(b > a).sum()}')
    print(f'weighted MRR raw {w(a):.4f} -> dedup {w(b):.4f} ({w(b) - w(a):+.4f})')


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])
