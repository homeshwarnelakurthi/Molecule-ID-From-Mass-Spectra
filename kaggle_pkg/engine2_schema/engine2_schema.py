# Schema dump of the Engine-2 inputs (read-only; prints shapes/dtypes/stats; writes nothing large).
import glob, os, json, pickle
import numpy as np, pandas as pd
def find(n):
    h = sorted(glob.glob(f'/kaggle/input/**/{n}', recursive=True), key=len); return h
for p in sorted(glob.glob('/kaggle/input/**/*', recursive=True)):
    if os.path.isfile(p): print('FILE', p, os.path.getsize(p))
def desc_npz(p):
    print('\n=====', p)
    z = np.load(p, allow_pickle=True)
    for k in z.files:
        a = z[k]; print(' key', k, a.shape, a.dtype)
        if a.dtype.kind in 'fiub' and a.ndim <= 2 and a.size:
            if a.ndim == 2:
                df = pd.DataFrame(a.astype(np.float64))
                with pd.option_context('display.max_rows', 300, 'display.width', 250):
                    print(df.describe().T[['mean', 'std', 'min', '50%', 'max']].round(4).to_string())
                    # fraction of zero, number of unique (per col), corr with Y later
                    print(' frac_zero', np.round((a == 0).mean(0), 3).tolist())
                    print(' n_unique(first 20000 rows)', [int(len(np.unique(a[:20000, j]))) for j in range(a.shape[1])])
            else:
                u = np.unique(a)
                print('  unique', len(u), u[:20], 'mean', float(a.mean()))
        elif a.ndim <= 1:
            print('  sample', a[:40])
    return z
for p in find('rank_train.npz'):
    z = desc_npz(p)
    X, Y = z['X'], z['Y']
    print('pos rate', Y.mean(), 'rows', len(Y))
    for k in z.files:
        if z[k].ndim == 1 and len(z[k]) == len(Y) and k not in ('Y',):
            v = z[k]; print(k, 'value counts', pd.Series(v).value_counts().head(10).to_dict())
    # group structure: try to infer list boundaries from constant per-list features (col 2 lvmax, 7 apmax, 14 log nc)
    lnc = X[:, 14]; ch = np.r_[True, (np.diff(X[:, 14]) != 0) | (np.diff(X[:, 2]) != 0) | (np.diff(X[:, 7]) != 0)]
    gid = np.cumsum(ch); print('inferred groups', gid.max(), 'mean size', len(Y) / gid.max(), 'exp(lnc) median', np.median(np.exp(lnc)))
    g = pd.DataFrame({'g': gid, 'y': Y}).groupby('g').agg(n=('y', 'size'), p=('y', 'sum'))
    print(g.describe().to_string()); print('groups w/o positive', (g.p == 0).mean())
    # per-feature positive vs negative means
    print('mean pos', np.round(X[Y == 1].mean(0), 3).tolist()); print('mean neg', np.round(X[Y == 0].mean(0), 3).tolist())
for p in find('rank_train.parquet'):
    df = pd.read_parquet(p); print('\n===== parquet', p, df.shape); print(df.dtypes.to_string()); print(df.head(5).T.to_string())
    for c in df.columns:
        if df[c].dtype == object or df[c].nunique() < 50:
            print(c, 'nunique', df[c].nunique(), df[c].value_counts().head(8).to_dict())
for n in ['sim_rank_rows_nofp.npz', 'sim_rank_rows_fp16k.npz', 'sim_rank_rows_fppair.npz']:
    for p in find(n):
        z = desc_npz(p)
        if 'Y' in z.files: print('pos rate', z['Y'].mean())
        if 'S' in z.files: print('S counts', pd.Series(z['S']).value_counts().to_dict())
for p in find('README.md') + find('ATTRIBUTION.md') + find('MANIFEST.json') + find('stats.json'):
    print('\n=====', p); print(open(p).read()[:4000])
import torch
for p in find('fp_*.pt') + find('ours_fpnet_*.pt'):
    ck = torch.load(p, map_location='cpu', weights_only=False)
    print('\n=====', p, {k: (v if not hasattr(v, 'keys') and not hasattr(v, 'shape') else type(v).__name__) for k, v in ck.items() if k != 'model'})
    if 'model' in ck: print(' n params', sum(v.numel() for v in ck['model'].values()))
for p in find('fp_bits.npy'):
    b = np.load(p); print('\n===== fp_bits', p, b.shape, b.dtype, b[:10], b[-10:])
    print(' bits per block: m2<4096', int((b < 4096).sum()), 'm3', int(((b >= 4096) & (b < 8192)).sum()), 'rk', int(((b >= 8192) & (b < 10240)).sum()), 'maccs', int((b >= 10240).sum()))
for n in ['coco_meta.pkl', 'bio_meta.pkl', 'pubchemlite_meta.pkl']:
    for p in find(n):
        m = pickle.load(open(p, 'rb')); print('\n=====', p, type(m), list(m.keys()) if hasattr(m, 'keys') else '')
        for k in m: print(' ', k, len(m[k]), list(m[k][:3]))
for n in ['coco_fp.npy', 'bio_fp.npy', 'pubchemlite_fp.npy', 'coco_mass.npy']:
    for p in find(n):
        a = np.load(p, mmap_mode='r'); print(n, a.shape, a.dtype)
for p in find('coco_candidates.parquet') + find('bio_structures.parquet'):
    df = pd.read_parquet(p); print('\n=====', p, df.shape); print(df.head(3).T.to_string())
print('DONE')
