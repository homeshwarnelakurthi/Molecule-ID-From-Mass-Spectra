import glob, os, time
T0 = time.time()

def find(pat, must=None):
    h = sorted((p for p in glob.glob('/kaggle/input/**/' + pat, recursive=True) if must is None or must in p), key=len)
    assert h, pat
    return h[0]

import json, numpy as np
for ds in ('casmi26-vt0', 'casmi26-vtlp'):
    for p in sorted(glob.glob(f'/kaggle/input/**/{ds}/**/*.np*', recursive=True)):
        a = np.load(p, mmap_mode='r')
        print(ds, os.path.basename(p), a.dtype, a.shape, flush=True)
d = os.path.dirname(find('vt_tfmask.npy', 'vt0'))
m = np.load(d + '/vt_mass.npy', mmap_mode='r'); off = np.load(d + '/vt_off.npy', mmap_mode='r'); sm = np.load(d + '/vt_smiles.npy', mmap_mode='r')
npar = np.load(d + '/vt_npar.npy', mmap_mode='r'); pc = np.load(d + '/vt_pc.npy', mmap_mode='r'); tf = np.load(d + '/vt_tfmask.npy', mmap_mode='r')
print('rows', len(m), 'mass', m[0], m[-1], 'sorted', bool((np.diff(m[:10_000_000]) >= 0).all()), 'off[0]', off[0], 'off[-1]', off[-1], len(sm))
rng = np.random.default_rng(0); ix = np.sort(rng.choice(len(m), 12, replace=False))
for i in ix:
    print(i, round(float(m[i]), 5), int(npar[i]), int(pc[i]), hex(int(tf[i])), bytes(sm[off[i]:off[i + 1]]).decode())
S = rng.choice(len(m), 2_000_000, replace=False); S.sort()
print('npar mean', float(np.asarray(npar[S]).mean()), 'pc mean', float(np.asarray(pc[S]).mean()),
      'smiles mean len', float((off[-1] - off[0]) / len(m)), 'has @', sum(b'@' in bytes(sm[off[i]:off[i + 1]]) for i in S[:20000]) / 20000)
for p in sorted(glob.glob('/kaggle/input/**/casmi26-vtlp/**/*.npy', recursive=True)):
    lp = np.asarray(np.load(p, mmap_mode='r')[S], np.float32)
    q = np.percentile(lp, [1, 5, 25, 50, 75, 95, 99])
    print(os.path.basename(p), 'mean', lp.mean(), 'sd', lp.std(), 'pct 1/5/25/50/75/95/99', np.round(q, 3),
          'corr ln npar', np.corrcoef(lp, np.log(np.asarray(npar[S], np.float64)))[0, 1], 'frac>0', float((lp > 0).mean()))
print('total', time.time() - T0, flush=True)
