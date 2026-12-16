"""Build E2V (eligible E2A): exp356-e2 v2 (our Engine 2, our ext-lib, FR 3-25 off) + our own VT tier (cells 3 and 28 of
exp356_vt: tier homeshwarrao/casmi26-vt-own, prior casmi26-vt-prior, eligible re-scorers). No public asset without build code.
Usage: python build_e2v.py <slug> [c1]   c1 = VT rank-1 insert margin (1.5 as smoke-tested; 99 = rank 1 locked)."""
import glob, json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.abspath(os.path.join(HERE, '..'))
slug = sys.argv[1]
c1 = sys.argv[2] if len(sys.argv) > 2 else None
name = slug.split('/')[1]
out = os.path.join(PKG, name.replace('casmi26-', '').replace('-', '_'))
os.makedirs(out, exist_ok=True)


def S(c):
    return ''.join(c['source']) if isinstance(c['source'], list) else c['source']


nb = json.load(open(os.path.join(PKG, 'exp356_e2', 'casmi26-exp356-e2.ipynb'), encoding='utf-8'))
vt = json.load(open(glob.glob(os.path.join(PKG, 'exp356_vt', '*.ipynb'))[0], encoding='utf-8'))
assert len(nb['cells']) == len(vt['cells']) == 31
for i in (3, 28):
    nb['cells'][i]['source'] = S(vt['cells'][i])
if c1:
    old = "'c1': 1.5,"
    s = S(nb['cells'][28])
    assert s.count(old) == 1
    nb['cells'][28]['source'] = s.replace(old, f"'c1': {c1},", 1)
src = '\n'.join(S(c) for c in nb['cells'])
assert "CLEAN_EXTLIB = 'ours'" in src and 'CLEAN_FR325 = False' in src and 'CLEAN_VT = True' in src
note = f"# # E2V (private): our Engine 2 + our ext-lib + our VT tier{' (VT c1 ' + c1 + ')' if c1 else ''}; FR 3-25 off. Every asset has build code.\n"
nb['cells'][0]['source'] = note + S(nb['cells'][0])
json.dump(nb, open(os.path.join(out, f'{name}.ipynb'), 'w', encoding='utf-8'), ensure_ascii=False, indent=1)

meta = json.load(open(os.path.join(PKG, 'exp356_e2', 'kernel-metadata.json')))
vm = json.load(open(os.path.join(PKG, 'exp356_vt', 'kernel-metadata.json')))
meta.update(id=slug, title=name, code_file=f'{name}.ipynb', is_private=True)
meta['dataset_sources'] = list(dict.fromkeys(meta['dataset_sources'] + vm['dataset_sources']))
meta['kernel_sources'] = list(dict.fromkeys(meta['kernel_sources'] + ['homeshwarrao/casmi26-vt-own', 'homeshwarrao/casmi26-vt-prior']))
json.dump(meta, open(os.path.join(out, 'kernel-metadata.json'), 'w'), indent=1)
print(slug, '->', out, '|', meta['dataset_sources'], meta['kernel_sources'])
