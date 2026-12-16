"""Simulate class-1 protection rules for the PC extension from the Engine-2 blend lists (holdout, 1,217 molecules).
python -I scripts/analysis/pc_protect_sim.py
Rules: keep the first r keys of the E2A (baseline) list, then the PC list (deduped); 'pcfloor f' = PubChem additions may
not occupy ranks < f (they are pushed down, other keys keep their PC order)."""
import glob, json, os
import numpy as np, pandas as pd
R = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
K = os.path.join(R, 'kaggle_pkg')
base = json.load(open(os.path.join(K, 'out_casmi26-engine2-eval-ours', 'eval', 'lists_ours.json')))
pc, st = {}, {}
for d in sorted(glob.glob(os.path.join(K, 'out_casmi26-engine2-eval-ours-pc100-s*'))):
    pc.update(json.load(open(os.path.join(d, 'eval', 'lists_ours.json'))))
    st.update(json.load(open(os.path.join(d, 'eval', 'pc_stats.json'))))
per = pd.read_csv(os.path.join(K, 'out_casmi26-engine2-eval-ours', 'eval', 'per_molecule_ours.csv'))
per = per[per.list == 'blend'].set_index('molecule_id')
sol = pd.read_csv(os.path.join(R, 'data', 'holdout', 'solution_meta.csv')).set_index('molecule_id')
hs = pd.read_csv(os.path.join(R, 'data', 'holdout', 'holdout_structures.csv')).set_index('ik14').smiles
# answer key as the lists see it: recover from baseline per-molecule rank where possible, else ik14
perpc = pd.concat([pd.read_csv(f) for f in glob.glob(os.path.join(K, 'out_casmi26-engine2-eval-ours-pc100-s*', 'eval', 'per_molecule_ours.csv'))])
perpc = perpc[perpc.list == 'blend'].set_index('molecule_id')
def ans_key(m):   # the eval's tautomer-canonical answer key, read back from whichever list ranked it
    for L, P in ((base, per), (pc, perpc)):
        rk = P.loc[m, 'rank'] if m in P.index else 0
        if rk and rk == rk and int(rk) > 0: return L[m]['keys'][int(rk) - 1]
    try:
        from rdkit import Chem
        from rdkit.Chem.MolStandardize import rdMolStandardize
        mol = rdMolStandardize.TautomerEnumerator().Canonicalize(Chem.MolFromSmiles(hs[sol.loc[m, 'ik14']]))
        return Chem.MolToInchiKey(mol)[:14]
    except Exception:
        return sol.loc[m, 'ik14']
def rr(keys, a):
    keys = keys[:25]; return 1.0 / (keys.index(a) + 1) if a in keys else 0.0
def dedup(xs):
    s, o = set(), []
    for x in xs:
        if x not in s: s.add(x); o.append(x)
    return o
mids = [m for m in pc if m in base]
rows = []
for m in mids:
    a = ans_key(m); b = base[m]['keys']; p = pc[m]['keys']
    added = set(p) - set(b) - set(b)   # keys absent from the baseline list (mostly PubChem additions)
    addpc = set(st.get(m, {}).get('top', [])[:100])   # the K 100 PubChem structures actually added
    r = dict(mid=m, cls=int(sol.loc[m, 'sim_class']), base=rr(b, a), pc=rr(p, a))
    for k in (1, 2, 3):
        r[f'keep{k}'] = rr(dedup(b[:k] + p), a)
    for f in (2, 3, 4):
        non = [x for x in p if x not in addpc]; ad = [x for x in p if x in addpc]
        r[f'pcfloor{f}'] = rr(dedup(non[:f - 1] + [x for x in p if x not in non[:f - 1]]), a)
    # agreement gate: if baseline top-1 is still in PC top-3, keep it at rank 1
    r['agree3'] = rr(dedup(b[:1] + p), a) if b[:1] and b[0] in p[:3] else rr(p, a)
    rows.append(r)
D = pd.DataFrame(rows)
rng = np.random.default_rng(0)
print('n', len(D), D.groupby('cls').size().to_dict(), '| sanity base/pc MRR', D.groupby('cls')[['base', 'pc']].mean().round(4).to_dict())
for col in [c for c in D.columns if c not in ('mid', 'cls', 'base')]:
    d1 = (D[D.cls == 1][col] - D[D.cls == 1].base).values; d2 = (D[D.cls == 2][col] - D[D.cls == 2].base).values
    w = 0.28 * d1.mean() + 0.20 * d2.mean()
    bw = [0.28 * d1[rng.integers(0, len(d1), len(d1))].mean() + 0.20 * d2[rng.integers(0, len(d2), len(d2))].mean() for _ in range(1000)]
    print(f'{col:9s} c1 {d1.mean():+.4f}  c2 {d2.mean():+.4f}  weighted {w:+.4f} [{np.percentile(bw, 2.5):+.4f}, {np.percentile(bw, 97.5):+.4f}]')

if os.environ.get('DIAG'):
    X = D[D.cls == 1]
    up = X[X.pcfloor2 > X.base]; dn = X[X.pcfloor2 < X.base]
    print('class1 pcfloor2 up', len(up), 'down', len(dn))
    for m in list(up.mid)[:6]:
        a = ans_key(m); b = base[m]['keys']; p = pc[m]['keys']; ad = set(st.get(m, {}).get('top', [])[:100])
        print(m, 'ans', a, '| base', b[:3], '| pc', [(x, x in ad) for x in p[:3]])
