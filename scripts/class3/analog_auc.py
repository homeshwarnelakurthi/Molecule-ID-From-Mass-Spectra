"""Analog-structure features for existing candidates + AUC / MRR effect on classes 1-2 (holdout).

Per candidate c of molecule m, with the top-k analog library hits h (analog.py, modified cosine mcos):
  an_tc_max  = max_h Tc(c, h)
  an_tc_w    = max_h mcos_h * Tc(c, h)
  an_tc_mod  = max over hits whose dM is explained by a modification of mcos_h * Tc(c, h)
  an_tc_avg  = sum_h mcos_h Tc(c, h) / sum_h mcos_h
python -I scripts/class3/analog_auc.py --mols data/holdout_lenient/sample_c2.txt --out data/holdout_lenient/analog_feats_c2.parquet
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'scripts/baseline'))
from build_candidates import fp_chunk  # noqa: E402
from features import tanimoto_packed  # noqa: E402

FEATS = ['an_tc_max', 'an_tc_w', 'an_tc_mod', 'an_tc_avg']


def analog_features(cfp, hfp, mcos, explained):
    T = np.stack([tanimoto_packed(h, cfp) for h in hfp], 1) if len(hfp) else np.zeros((len(cfp), 1))
    if not len(hfp):
        return {f: np.zeros(len(cfp)) for f in FEATS}
    W = T * mcos[None, :]
    We = W[:, explained] if explained.any() else np.zeros((len(cfp), 1))
    return {'an_tc_max': T.max(1), 'an_tc_w': W.max(1), 'an_tc_mod': We.max(1),
            'an_tc_avg': W.sum(1) / max(mcos.sum(), 1e-6)}


def auc_within(df, col):
    out = []
    for _, g in df.groupby('molecule_id'):
        if not g.is_true.any() or g.is_true.all():
            continue
        t = g.loc[g.is_true, col].max()
        d = g.loc[~g.is_true, col].to_numpy()
        out.append(((d < t).sum() + 0.5 * (d == t).sum()) / len(d))
    return float(np.mean(out)), len(out)


def mrr(df, col):
    rr = []
    for _, g in df.groupby('molecule_id'):
        g = g.sort_values(col, ascending=False).drop_duplicates('ik14').head(25)
        hit = np.flatnonzero(g.is_true.to_numpy())
        rr.append(1.0 / (hit[0] + 1) if len(hit) else 0.0)
    return float(np.mean(rr))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--mols', required=True)
    ap.add_argument('--hits', default=str(ROOT / 'data/holdout_lenient/analog_hits_all.parquet'))
    ap.add_argument('--feats', default=str(ROOT / 'data/work/holdout2/feats_holdout_pc_fp_oof.parquet'))
    ap.add_argument('--k', type=int, default=10)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    mols = [x.strip() for x in open(a.mols) if x.strip()]
    sol = pd.read_csv(ROOT / 'data/holdout/solution_meta.csv').set_index('molecule_id')
    cols = ['molecule_id', 'cand_id', 'ik14', 'smiles', 'fp_ll', 'model_score', 'lib_max', 'fold']
    F = pq.read_table(a.feats, columns=cols, filters=[('molecule_id', 'in', mols)]).to_pandas()
    cfp_all = np.load(ROOT / 'data/work/holdout2/cand_fp.npy', mmap_mode='r')
    H = pd.read_parquet(a.hits)
    H = H[H.molecule_id.isin(set(mols))]
    parts = []
    for mid, g in F.groupby('molecule_id'):
        g = g.reset_index(drop=True)
        fp = np.zeros((len(g), 256), np.uint8)
        has = g.cand_id.to_numpy() >= 0
        fp[has] = cfp_all[g.cand_id.to_numpy()[has]]
        if (~has).any():
            f2, ok = fp_chunk(g.smiles.to_numpy()[~has].tolist())
            fp[~has] = f2
        h = H[H.molecule_id == mid].sort_values('mcos', ascending=False).head(a.k)
        hf, ok = fp_chunk(h.smiles.tolist())
        h = h[ok]
        feats = analog_features(fp, hf[ok], h.mcos.to_numpy(), (h['mod'].fillna('') != '').to_numpy())
        for k, v in feats.items():
            g[k] = v
        g['is_true'] = g.ik14 == sol.at[mid, 'ik14']
        g['sim_class'] = sol.at[mid, 'sim_class']
        g['source'] = sol.at[mid, 'source']
        parts.append(g.drop(columns=['smiles']))
    D = pd.concat(parts, ignore_index=True)
    D.to_parquet(a.out, index=False)
    for c in [1, 2]:
        d = D[D.sim_class == c]
        if d.empty:
            continue
        print(f'--- class {c}: {d.molecule_id.nunique()} molecules, {d.groupby("molecule_id").is_true.any().mean():.3f} in pool')
        for col in ['model_score', 'fp_ll', 'lib_max'] + FEATS:
            au, n = auc_within(d, col)
            print(f'  AUC {col:12s} {au:.3f} (n={n})')
        base = mrr(d, 'model_score')
        print(f'  MRR model_score {base:.4f}')
        z = d.groupby('molecule_id').model_score.transform(lambda x: (x - x.mean()) / (x.std() + 1e-6))
        for f in ['an_tc_w', 'an_tc_max', 'an_tc_mod']:
            for w in [0.25, 0.5, 1, 2, 4]:
                d2 = d.assign(s=z + w * d[f])
                print(f'  MRR z(model)+{w}*{f}: {mrr(d2, "s"):.4f}')


if __name__ == '__main__':
    main()
