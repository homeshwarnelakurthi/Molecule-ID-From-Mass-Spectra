"""Class-3 generated-candidate tier, version 2: evidence-gated insertion (research/class3_gate.md).

Same public interface as gen_tier.py:
  generate(queries_path, tag, model_path, holdout_fix=False, mols=None) -> DataFrame(molecule_id, ik14, smiles, gen_score + gate columns)
  insert(F, score, Gen, smiles_of, k=25)                              -> DataFrame(molecule_id, ik14, smiles, _s)

Difference to gen_tier.insert (which always inserts the top-3 generated structures after DB rank K=2/3): a generated
structure is inserted only if its own evidence is strong:
  best library-seed modified cosine lib_s >= LIB_MIN and it is reachable by a single modification step (steps <= 1),
at most G of them, after the first K database candidates (K = K_HI if the DB leader is confident else K_LO).
If no candidate passes, the DB list is untouched. Thresholds are the 5-fold-CV choice with class-1/2 loss <= 0.0005
(SAFE profile); set PROFILE = 'BALANCED' for the class-1/2 loss <= 0.002 variant. Generated structures equal to a DB
candidate are moved up (dedup by ik14).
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

import gen_tier as _g1  # noqa: E402  (W, log; gen_tier.py itself is not modified)

W = _g1.W
LIB_MAX, MARGIN = _g1.LIB_MAX, _g1.MARGIN
PROFILES = {                       # chosen by 5-fold CV on the holdout (gate_sim2.py, tolerance on class-1/2 delta)
    'SAFE': dict(LIB_MIN=0.8, STEPS_MAX=1, Z_MIN=-99.0, K_HI=3, K_LO=2, G=3),
    'BALANCED': dict(LIB_MIN=0.0, STEPS_MAX=1, Z_MIN=-99.0, K_HI=3, K_LO=3, G=3),
}
PROFILE = 'SAFE'
TOPN = 12                          # only the 12 best generated candidates (by gen_score) are eligible


def log(msg):
    print(f'[gen_tier2] {msg}', flush=True)


def generate(queries_path, tag, model_path, holdout_fix=False, mols=None):
    """Like gen_tier.generate but keeps the per-candidate evidence columns the gate needs."""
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
        except Exception as e:
            n_fail += 1
            log(f'{mid} failed: {type(e).__name__}: {e}')
        if (n + 1) % 50 == 0:
            log(f'{n + 1} molecules ({time.time() - t0:.0f}s)')
    cols = ['molecule_id', 'ik14', 'smiles', 'gen_score', 'fp_ll', 'n_seed', 'n_lib', 'lib_s', 'steps', 'gz']
    if not out:
        return pd.DataFrame(columns=cols)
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
    return a[cols]


def insert(F, score, Gen, smiles_of, k=25, profile=None):
    """Final top-k per molecule: DB[:K] + (gated) GEN[:G] + rest of DB. Dedup by ik14; DB order otherwise unchanged.

    F: first-stage table (molecule_id, ik14, cand_id, model_score, lib_max); score: final sort key (stage 2).
    """
    P = PROFILES[profile or PROFILE]
    F = F.assign(_s=np.asarray(score))
    fs = F.sort_values(['molecule_id', 'model_score'], ascending=[True, False]).drop_duplicates(['molecule_id', 'ik14'])
    g1 = fs.groupby('molecule_id', sort=False)
    lead = g1.head(1).set_index('molecule_id')
    second = g1.nth(1).set_index('molecule_id').model_score
    margin = (lead.model_score - second.reindex(lead.index)).fillna(9.0)
    conf = (lead.lib_max.fillna(0) >= LIB_MAX) | (margin >= MARGIN)
    db = (F.sort_values(['molecule_id', '_s'], ascending=[True, False]).drop_duplicates(['molecule_id', 'ik14'])
          .groupby('molecule_id', sort=False).head(k).copy())
    db['smiles'] = smiles_of(db)
    Gen = Gen.sort_values(['molecule_id', 'gen_score'], ascending=[True, False])
    Gen = Gen[Gen.groupby('molecule_id', sort=False).cumcount() < TOPN]      # same pool as the simulation
    ok = (Gen.lib_s >= P['LIB_MIN']) & (Gen.steps <= P['STEPS_MAX']) & (Gen.gz >= P['Z_MIN']) & Gen.smiles.map(lambda s: isinstance(s, str))
    gtop = (Gen[ok].sort_values(['molecule_id', 'gen_score'], ascending=[True, False]).groupby('molecule_id', sort=False).head(P['G'] + k))
    gby = dict(tuple(gtop.groupby('molecule_id', sort=False)))
    rows, n_ins, n_mol = [], 0, 0
    for mid, d in db.groupby('molecule_id', sort=False):
        ins = []
        kk = P['K_HI'] if bool(conf.get(mid, False)) else P['K_LO']
        head = d.iloc[:kk]
        seen = set(head.ik14)
        if mid in gby:
            for r in gby[mid].itertuples():
                if r.ik14 not in seen:
                    ins.append((r.ik14, r.smiles))
                    seen.add(r.ik14)
                if len(ins) == P['G']:
                    break
        n_ins += len(ins)
        n_mol += bool(ins)
        order = [(r.ik14, r.smiles) for r in head.itertuples()] + ins + \
                [(r.ik14, r.smiles) for r in d.iloc[kk:].itertuples() if r.ik14 not in seen]
        for i, (ik, smi) in enumerate(order[:k]):
            rows.append((mid, ik, smi, float(k - i)))
    log(f'profile {profile or PROFILE}: inserted {n_ins} generated candidates into {n_mol}/{db.molecule_id.nunique()} molecules '
        f'(confident leaders {int(conf.sum())})')
    return pd.DataFrame(rows, columns=['molecule_id', 'ik14', 'smiles', '_s'])
