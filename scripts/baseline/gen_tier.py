"""Class-3 generated-candidate tier: gated insertion after the final (stage-2) ranking.

Novel (class-3) answers are not in any database, so they are generated: modified-cosine analog search of the library
(analog.py) + database seeds at modification-shifted masses -> reaction SMARTS edits (generate.py / reactions.py).
Generated candidates are scored with the weights picked by 5-fold CV on the holdout (research/class3_analogs.md):
  score = fp_ll + 20 log(1 + n_seeds) + 120 best_lib_seed_mcos - 10 (steps - 1)
and the top G are inserted after the first K database candidates, K = K_HI if the database leader is confident
(lib_max >= 0.7 or first-stage model-score margin >= 0.5) else K_LO.
Policy picked on the v6 holdout OOF ranking (2026-11-10, scratchpad gate_v6.py), paired bootstrap vs v6:
  strict +0.0076 [0.0044, 0.0109], medium +0.0176 [0.0134, 0.0221]; class 1 -0.004, class 2 -0.010 (upper bounds).
Generation uses the type-1 fingerprint model (fpnet.pt) because the score weights were fitted on its fp_ll.
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
for _p in (HERE, HERE.parent / 'class3'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

W = (20.0, 120.0, 0.0, 10.0)      # (n_seed, lib-seed mcos, db-seed z, steps) - CV pick on all three variants
LIB_MAX, MARGIN, K_HI, K_LO, G = 0.7, 0.5, 3, 2, 3


def log(msg):
    print(f'[gen_tier] {msg}', flush=True)


def generate(queries_path, tag, model_path, holdout_fix=False, mols=None):
    """Generated candidates for every query molecule: DataFrame(molecule_id, ik14, smiles, gen_score)."""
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
    q = pd.read_parquet(queries_path)
    if mols is not None:
        q = q[q.molecule_id.isin(set(mols))]
    q = fe.prepare_queries(q)
    out, n_fail = [], 0
    for n, (mid, g) in enumerate(q.groupby('molecule_id', sort=False)):
        try:
            h = analog.search_molecule(g, lib, 300, 150)
            if h is not None and len(h):
                h = h.merge(st, on='struct_id', how='left')
                h['dM'] = h.M_query - h.M_formula
            M = float(np.median(g.M))
            Pdf, _ = gen.generate_molecule(M, gen.predict_P(g, model), h, pool, pool_fp, None)
            if len(Pdf):
                out.append(Pdf[Pdf.variant == 'lenient'].assign(molecule_id=mid))
        except Exception as e:                       # one bad molecule must not sink the submission
            n_fail += 1
            log(f'{mid} failed: {type(e).__name__}: {e}')
        if (n + 1) % 50 == 0:
            log(f'{n + 1} molecules ({time.time() - t0:.0f}s)')
    if not out:
        return pd.DataFrame(columns=['molecule_id', 'ik14', 'smiles', 'gen_score'])
    d = pd.concat(out, ignore_index=True)
    d = d.assign(lib_s=np.where(d.kind == 'lib', d.seed_score, 0.0),
                 db_s=np.where(d.kind == 'db', d.seed_score, -5.0), steps=d['mod'].map(nsteps))
    a = (d.groupby(['molecule_id', 'ik14'])
         .agg(smiles=('smiles', 'first'), fp_ll=('fp_ll', 'max'), n_seed=('seed', 'nunique'), lib_s=('lib_s', 'max'),
              db_s=('db_s', 'max'), steps=('steps', 'min')).reset_index())
    a['gen_score'] = (a.fp_ll + W[0] * np.log1p(a.n_seed) + W[1] * a.lib_s + W[2] * a.db_s.clip(-5, 5)
                      - W[3] * (a.steps - 1))
    log(f'generated for {a.molecule_id.nunique()} molecules, median {a.groupby("molecule_id").size().median():.0f} '
        f'per molecule, {n_fail} failures ({time.time() - t0:.0f}s)')
    return a[['molecule_id', 'ik14', 'smiles', 'gen_score']]


def insert(F, score, Gen, smiles_of, k=25):
    """Final top-k per molecule: DB[:K] + GEN[:G] + DB[K:], K gated by the DB leader's confidence.

    F: first-stage table (molecule_id, ik14, cand_id, model_score, lib_max); score: final sort key (stage 2).
    smiles_of: function(F rows) -> smiles Series. Returns DataFrame(molecule_id, ik14, smiles, _s) with _s descending.
    """
    F = F.assign(_s=np.asarray(score))
    # confidence uses the first-stage ranker (same definition as the holdout simulation)
    fs = F.sort_values(['molecule_id', 'model_score'], ascending=[True, False]).drop_duplicates(['molecule_id', 'ik14'])
    g1 = fs.groupby('molecule_id', sort=False)
    lead = g1.head(1).set_index('molecule_id')
    second = g1.nth(1).set_index('molecule_id').model_score
    margin = (lead.model_score - second.reindex(lead.index)).fillna(9.0)
    conf = (lead.lib_max.fillna(0) >= LIB_MAX) | (margin >= MARGIN)
    db = (F.sort_values(['molecule_id', '_s'], ascending=[True, False]).drop_duplicates(['molecule_id', 'ik14'])
          .groupby('molecule_id', sort=False).head(k).copy())
    db['smiles'] = smiles_of(db)
    gtop = (Gen.sort_values(['molecule_id', 'gen_score'], ascending=[True, False])
            .groupby('molecule_id', sort=False).head(G + k))
    gby = dict(tuple(gtop.groupby('molecule_id', sort=False)))
    rows, n_ins = [], 0
    for mid, d in db.groupby('molecule_id', sort=False):
        kk = K_HI if bool(conf.get(mid, False)) else K_LO
        head = d.iloc[:kk]
        seen = set(head.ik14)
        ins = []
        if mid in gby:
            for r in gby[mid].itertuples():
                if r.ik14 not in seen and isinstance(r.smiles, str):
                    ins.append((r.ik14, r.smiles))
                    seen.add(r.ik14)
                if len(ins) == G:
                    break
        n_ins += len(ins)
        order = [(r.ik14, r.smiles) for r in head.itertuples()] + ins + \
                [(r.ik14, r.smiles) for r in d.iloc[kk:].itertuples() if r.ik14 not in seen]
        for i, (ik, smi) in enumerate(order[:k]):
            rows.append((mid, ik, smi, float(k - i)))
    log(f'inserted {n_ins} generated candidates into {db.molecule_id.nunique()} molecules '
        f'(confident leaders {int(conf.sum())})')
    return pd.DataFrame(rows, columns=['molecule_id', 'ik14', 'smiles', '_s'])
