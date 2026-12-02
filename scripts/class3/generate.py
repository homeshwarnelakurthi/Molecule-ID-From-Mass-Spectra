"""Class-3 candidate generation from analogs + holdout evaluation (lenient / medium / strict).

Seeds
  lib : top analog library hits (analog.py output) whose dM to the query matches a modification (<= 2 steps)
  db  : for every single-step modification X, the top --k-db structures of the seed pool (train + COCONUT + LOTUS)
        with mass M - delta(X) (+-5 ppm), ranked by fingerprint-model log-likelihood; plus dM = 0 isomerisations
        ('-O+O', '-CH2+CH2', '-H2+H2') of the top --k-iso structures at the query mass.
Each seed gets the modification applied at every matching site (reactions.py); products with |mass - M| <= 10 ppm
are kept, deduplicated by InChIKey14 and scored.

Holdout variants (per-molecule oracle filter on seeds; see research/class3_holdout.md)
  lenient : seed != answer;  medium : Tc(seed, answer) < 0.85;  strict : Tc(seed, answer) < 0.70

python -I scripts/class3/generate.py --mols data/holdout_lenient/sample_c3.txt --hits data/holdout_lenient/analog_hits_all.parquet --out gen.parquet
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import rdFingerprintGenerator
from rdkit.Chem.Descriptors import ExactMolWt

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'scripts/baseline'))
sys.path.insert(0, str(ROOT / 'scripts/class3'))
import features as fe  # noqa: E402
from analog import MODS, match_mods, nsteps  # noqa: E402
from common import WORK  # noqa: E402
from reactions import apply_mod  # noqa: E402

RDLogger.DisableLog('rdApp.*')
GEN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
VARIANTS = {'lenient': 1.01, 'medium': 0.85, 'strict': 0.70}
SINGLE = [s + k for k in MODS for s in '+-']
ISO = ['-O+O', '-CH2+CH2', '-H2+H2']


def fp_packed(m):
    return np.packbits(GEN.GetFingerprintAsNumPy(m).astype(np.uint8))


def ik14(m):
    try:
        return Chem.MolToInchiKey(m)[:14]
    except Exception:
        return None


def load_pool(lib_tag='holdout_lenient', cand_tag=None):
    import os
    cand_tag = cand_tag or os.environ.get('CAND_TAG', 'holdout2')
    """Seed pool = holdout2 candidates (train + COCONUT + LOTUS, Morgan FPs precomputed) + lenient-library structures."""
    c = pd.read_parquet(WORK / cand_tag / 'cands.parquet', columns=['ik14', 'smiles', 'mass'])
    fp = np.load(WORK / cand_tag / 'cand_fp.npy', mmap_mode='r')
    st = pd.read_parquet(WORK / lib_tag / 'structs.parquet', columns=['ik14', 'smiles', 'M_formula'])
    new = st[~st.ik14.isin(set(c.ik14))].rename(columns={'M_formula': 'mass'})
    from build_candidates import fp_chunk
    nfp, ok = fp_chunk(new.smiles.tolist())
    new, nfp = new[ok], nfp[ok]
    allc = pd.concat([c, new], ignore_index=True)
    allfp = np.concatenate([np.asarray(fp), nfp])
    o = np.argsort(allc.mass.to_numpy(), kind='stable')
    print(f'seed pool {len(allc)} (+{len(new)} lenient-library structures)', flush=True)
    return allc.iloc[o].reset_index(drop=True), allfp[o]


def fp_ll(packed, P):
    bits = np.unpackbits(packed, axis=1).astype(np.float32)
    return bits @ np.log(P) + (1 - bits) @ np.log1p(-P)


def predict_P(g, model):
    from fp_model import ion_prec, predict_probs, tokenize
    items = [tokenize(r.mz, r.it, r.M, ion_prec(r.M, r.adduct), r.adduct, r.mode, np.nan)
             for r in g.itertuples() if len(r.mz) >= 3]
    if not items:
        return None
    return predict_probs(model, items).mean(0).clip(1e-4, 1 - 1e-4)


def generate_molecule(M, P, hits, pool, pool_fp, ans=None, k_lib=10, k_db=3, k_iso=5, cap=400, ppm=10.0):
    """Returns (products DataFrame, seeds DataFrame). `ans` = (ik14, packed fp) for oracle variant filtering."""
    pm = pool.mass.to_numpy()
    seeds = []          # (seed_key, smiles, kind, mod, seed_score, tc_answer)
    ans_ik, ans_fp = ans if ans is not None else (None, None)

    def tc_ans(fps):
        return fe.tanimoto_packed(ans_fp, fps) if ans_fp is not None else np.zeros(len(fps), np.float32)

    # library analog seeds (keep enough so the strict variant still has k_lib after filtering)
    if hits is not None and len(hits):
        h = hits[hits.ik14 != ans_ik].sort_values('mcos', ascending=False).head(4 * k_lib)
        hfp, okh = [], []
        for s in h.smiles:
            m = Chem.MolFromSmiles(s) if isinstance(s, str) else None
            okh.append(m is not None)
            hfp.append(fp_packed(m) if m is not None else np.zeros(256, np.uint8))
        h = h.assign(tc_answer=tc_ans(np.stack(hfp)) if len(hfp) else []).loc[np.array(okh, bool)]
        for vname, thr in VARIANTS.items():
            hv = h[h.tc_answer < thr].head(k_lib)
            for r in hv.itertuples():
                for mod in [x for x in match_mods(r.dM, M) if nsteps(x) <= 2][:6]:
                    if mod == '0':
                        for iso in ISO:
                            seeds.append((r.smiles, 'lib', iso, r.mcos, r.tc_answer, vname))
                    else:
                        seeds.append((r.smiles, 'lib', mod, r.mcos, r.tc_answer, vname))
    # database seeds at shifted masses
    if P is not None:
        for mod in SINGLE + ['0']:
            d = 0.0 if mod == '0' else (MODS[mod[1:]] if mod[0] == '+' else -MODS[mod[1:]])
            target = M - d
            if target < 60:
                continue
            tol = target * 5e-6
            lo, hi = np.searchsorted(pm, [target - tol, target + tol])
            if hi <= lo:
                continue
            idx = np.arange(lo, hi)
            ll = fp_ll(pool_fp[idx], P)
            tca = tc_ans(pool_fp[idx])
            iks = pool.ik14.to_numpy()[idx]
            k = k_iso if mod == '0' else k_db
            for vname, thr in VARIANTS.items():
                ok = (tca < thr) & (iks != ans_ik)
                if not ok.any():
                    continue
                sel = np.flatnonzero(ok)[np.argsort(-ll[ok])[:k]]
                z = (ll - ll.mean()) / (ll.std() + 1e-6) if len(ll) > 1 else np.zeros(len(ll))
                for j in sel:
                    for mm in (ISO if mod == '0' else [mod]):
                        seeds.append((pool.smiles.iat[idx[j]], 'db', mm, float(z[j]), float(tca[j]), vname))
    S = pd.DataFrame(seeds, columns=['seed', 'kind', 'mod', 'seed_score', 'tc_answer', 'variant'])
    if S.empty:
        return pd.DataFrame(), S
    # generate once per unique (seed, mod)
    prod_rows = []
    for (seed, mod), grp in S.groupby(['seed', 'mod'], sort=False):
        m = Chem.MolFromSmiles(seed)
        if m is None:
            continue
        Chem.RemoveStereochemistry(m)
        seed_can = Chem.MolToSmiles(m)
        for smi, pmol in apply_mod(m, mod, cap).items():
            if smi == seed_can:
                continue
            prod_rows.append((smi, seed, mod))
    if not prod_rows:
        return pd.DataFrame(), S
    Pdf = pd.DataFrame(prod_rows, columns=['smiles', 'seed', 'mod'])
    uniq = Pdf.smiles.unique()
    mols = [Chem.MolFromSmiles(s) for s in uniq]
    info = []
    for s, m in zip(uniq, mols):
        if m is None:
            continue
        mass = ExactMolWt(m)
        if abs(mass - M) / M * 1e6 > ppm:
            continue
        info.append((s, mass, ik14(m), fp_packed(m)))
    if not info:
        return pd.DataFrame(), S
    U = pd.DataFrame([x[:3] for x in info], columns=['smiles', 'mass', 'ik14'])
    U['fp_ll'] = fp_ll(np.stack([x[3] for x in info]), P) if P is not None else 0.0
    U = U[U.ik14.notna()]
    Pdf = Pdf.merge(U, on='smiles').merge(S, on=['seed', 'mod'])
    return Pdf, S


def evaluate(Pdf, ans_ik, variant, w):
    """Aggregate products for one variant -> (n_generated, found, rank) under score weights w."""
    d = Pdf[Pdf.variant == variant]
    if d.empty:
        return 0, False, np.nan, None
    a = (d.assign(is_lib=d.kind == 'lib', lib_s=np.where(d.kind == 'lib', d.seed_score, 0.0),
                  db_s=np.where(d.kind == 'db', d.seed_score, -5.0), steps=d['mod'].map(nsteps))
         .groupby('ik14').agg(fp_ll=('fp_ll', 'max'), n_seed=('seed', 'nunique'), lib_s=('lib_s', 'max'),
                              db_s=('db_s', 'max'), any_lib=('is_lib', 'max'), steps=('steps', 'min'),
                              smiles=('smiles', 'first')))
    a['score'] = (a.fp_ll + w['seed'] * np.log1p(a.n_seed) + w['lib'] * a.lib_s + w['db'] * a.db_s.clip(-5, 5)
                  - w['steps'] * (a.steps - 1))
    a = a.sort_values('score', ascending=False)
    found = ans_ik in a.index
    rank = int(np.flatnonzero(a.index == ans_ik)[0]) + 1 if found else np.nan
    return len(a), found, rank, a


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--mols', default=None, help='molecule id list; default = all holdout molecules')
    ap.add_argument('--hits', default=str(ROOT / 'data/holdout_lenient/analog_hits_all.parquet'))
    ap.add_argument('--queries', default=str(ROOT / 'data/holdout/test.parquet'))
    ap.add_argument('--model', default=str(WORK / 'holdout/fpnet_e3.pt'))
    ap.add_argument('--out', required=True, help='parquet of generated products (all variants, with seeds)')
    ap.add_argument('--k-lib', type=int, default=10)
    ap.add_argument('--k-db', type=int, default=3)
    ap.add_argument('--k-iso', type=int, default=5)
    ap.add_argument('--cap', type=int, default=400)
    ap.add_argument('--shard', default='0/1')
    a = ap.parse_args()
    import torch
    torch.set_num_threads(1)
    from fp_model import FPNet
    model = FPNet()
    model.load_state_dict(torch.load(a.model, map_location='cpu'))
    model.eval()
    fe.HOLDOUT_FIX = True
    t0 = time.time()
    pool, pool_fp = load_pool()
    sol = pd.read_csv(ROOT / 'data/holdout/solution_meta.csv').set_index('molecule_id')
    hs = pd.read_csv(ROOT / 'data/holdout/holdout_structures.csv').set_index('ik14').smiles
    H = pd.read_parquet(a.hits)
    mols = [x.strip() for x in open(a.mols) if x.strip()] if a.mols else sol.index.tolist()
    si, sn = map(int, a.shard.split('/'))
    mols = mols[si::sn]
    q = pd.read_parquet(a.queries)
    q = fe.prepare_queries(q[q.molecule_id.isin(set(mols))])
    Hg = dict(tuple(H[H.molecule_id.isin(set(mols))].groupby('molecule_id')))
    outs, stats = [], []
    for n, (mid, g) in enumerate(q.groupby('molecule_id', sort=False)):
        t1 = time.time()
        M = float(np.median(g.M))
        P = predict_P(g, model)
        aik = sol.at[mid, 'ik14']
        am = Chem.MolFromSmiles(hs[aik])
        Pdf, S = generate_molecule(M, P, Hg.get(mid), pool, pool_fp, (aik, fp_packed(am)) if sol.at[mid, 'sim_class'] == 3 else None,
                                   a.k_lib, a.k_db, a.k_iso, a.cap)
        if len(Pdf):
            Pdf = Pdf.assign(molecule_id=mid, answer=Pdf.ik14 == aik)
            outs.append(Pdf.drop(columns=['seed']).assign(seed=Pdf.seed))
        stats.append((mid, len(S), Pdf.ik14.nunique() if len(Pdf) else 0,
                      bool(len(Pdf) and (Pdf.ik14 == aik).any()), time.time() - t1))
        if (n + 1) % 10 == 0:
            st = pd.DataFrame(stats, columns=['m', 'seeds', 'n', 'found', 't'])
            print(f'{n + 1} molecules  found {st.found.mean():.3f}  median gen {st.n.median():.0f}  '
                  f'mean {st.t.mean():.1f}s/mol ({time.time() - t0:.0f}s)', flush=True)
    G = pd.concat(outs, ignore_index=True)
    G.to_parquet(a.out, index=False)
    pd.DataFrame(stats, columns=['molecule_id', 'n_seeds', 'n_gen', 'found_any', 'sec']).to_csv(
        str(a.out).replace('.parquet', '_stats.csv'), index=False)
    print(f'done {len(stats)} molecules ({time.time() - t0:.0f}s)')


if __name__ == '__main__':
    main()
