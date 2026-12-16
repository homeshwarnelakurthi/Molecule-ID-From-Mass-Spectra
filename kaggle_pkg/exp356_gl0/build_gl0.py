"""Build kaggle_pkg/exp356_gl0/casmi26-exp356-gl0.ipynb from a source exp356 notebook (read-only).

One edit (marked `# GL0:`): frozen cell 45's Engine-2-off branch, which re-ordered EVERY main list with
ICEBERG/GLACIER and could move rank 1, is disabled. Molecules without an Engine-2 list then keep the main order,
which is what the original public pipeline does for them (research/engine2_rebuild.md section 4, item 3).
Usage: python build_gl0.py [source.ipynb] [kernel-id]
"""
import base64, hashlib, json, os, re, sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))
SRC = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, 'kaggle_pkg', 'exp356_clean', 'casmi26-exp356-clean.ipynb')
KID = sys.argv[2] if len(sys.argv) > 2 else 'homeshwarrao/casmi26-exp356-gl0'
SRC_META = os.path.join(os.path.dirname(SRC), 'kernel-metadata.json')
NAME = KID.split('/')[1]


def src_of(c):
    return ''.join(c['source']) if isinstance(c['source'], list) else c['source']


nb = json.load(open(SRC, encoding='utf-8'))
oi = next(i for i, c in enumerate(nb['cells']) if 'FROZEN_B64 = ' in src_of(c))
outer = src_of(nb['cells'][oi])
m = re.search(r"FROZEN_B64 = '([A-Za-z0-9+/=]+)'", outer)
raw = base64.b64decode(m.group(1))
old_sha = hashlib.sha256(raw).hexdigest()
assert old_sha in outer, 'source SHA pin not found'
fz = json.loads(raw)
c45 = src_of(fz['cells'][45])
old = 'else:   # CLEAN: Engine 2 off -> same-formula ICE/GLACIER re-order of the main list alone (same rule as above)'
assert c45.count(old) == 1, 'frozen cell 45 branch not found'
new = ('elif CLEAN_GL_MAIN:   # GL0: was `else:`. Off by default: without an Engine-2 list the main order is kept, '
       'as in the original pipeline (no rank-1 moves from GLACIER on un-fused lists)')
c45 = c45.replace(old, new).replace('def fuse2(', 'CLEAN_GL_MAIN = False   # GL0: True restores exp356_clean behaviour\ndef fuse2(', 1)
assert c45.count('# GL0:') == 2
fz['cells'][45]['source'] = c45
new_raw = json.dumps(fz).encode()
new_sha = hashlib.sha256(new_raw).hexdigest()
outer = outer.replace(m.group(1), base64.b64encode(new_raw).decode())
outer = re.sub(r"FROZEN_SHA256 = '" + old_sha + r"'[^\n]*",
               f"FROZEN_SHA256 = '{new_sha}'   # GL0: re-pinned after the GL0 edit of frozen cell 45 (source pin {old_sha[:12]})",
               outer)
assert new_sha in outer
nb['cells'][oi]['source'] = outer
nb['cells'][0]['source'] = ('# # GL0 variant (private): main-list GLACIER re-order disabled when Engine 2 has no list; '
                            'edit marked `# GL0:`\n' + src_of(nb['cells'][0]))
json.dump(nb, open(os.path.join(HERE, f'{NAME}.ipynb'), 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
meta = json.load(open(SRC_META))
meta.update(id=KID, title=NAME, code_file=f'{NAME}.ipynb', is_private=True)
json.dump(meta, open(os.path.join(HERE, 'kernel-metadata.json'), 'w'), indent=1)
print('frozen sha', old_sha[:12], '->', new_sha[:12], '|', KID)
