"""Build kaggle_pkg/exp356_e2f/casmi26-exp356-e2f.ipynb from kaggle_pkg/exp356_e2 (read-only source).

One edit (marked `# E2F:`): Engine 2's spectrum->fingerprint bank uses the full-data PeakFormer fpnet2 seeds 0 and 1
(kernels homeshwarrao/casmi26-train-fpnet2-full-s0/-s1, holdout rows included) instead of the three holdout-excluded
seeds. Engine 2's ranker rows were built with holdout-excluded features, so this is an inference-time model swap.
COMMIT_MODE is 'fast'.
"""
import base64, hashlib, json, os, re

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))
SRC = os.path.join(ROOT, 'kaggle_pkg', 'exp356_e2', 'casmi26-exp356-e2.ipynb')
KID = 'homeshwarrao/casmi26-exp356-e2f'
OLD = "fps = [E.find('fpnet2.pt'), E.find('fpnet2_s1.pt'), E.find('fpnet2_s2.pt')]"
NEW = ("fps = [E.find(os.path.join('casmi26-train-fpnet2-full-s0', 'fpnet2.pt')), "
       "E.find(os.path.join('casmi26-train-fpnet2-full-s1', 'fpnet2.pt'))]   # E2F: full-data fpnet2 seeds 0/1")


def src_of(c):
    return ''.join(c['source']) if isinstance(c['source'], list) else c['source']


nb = json.load(open(SRC, encoding='utf-8'))
oi = next(i for i, c in enumerate(nb['cells']) if 'FROZEN_B64 = ' in src_of(c))
outer = src_of(nb['cells'][oi])
m = re.search(r"FROZEN_B64 = '([A-Za-z0-9+/=]+)'", outer)
raw = base64.b64decode(m.group(1))
old_sha = hashlib.sha256(raw).hexdigest()
assert old_sha in outer
fz = json.loads(raw)
c32 = src_of(fz['cells'][32])
OLD_E, NEW_E = (x.replace("'", "\\'") for x in (OLD, NEW))   # ENG_FILES holds the runner source as a repr() literal with escaped quotes
assert c32.count(OLD_E) == 1, 'runner line not found in frozen cell 32'
fz['cells'][32]['source'] = c32.replace(OLD_E, NEW_E)
new_raw = json.dumps(fz).encode()
new_sha = hashlib.sha256(new_raw).hexdigest()
outer = outer.replace(m.group(1), base64.b64encode(new_raw).decode())
outer = re.sub(r"FROZEN_SHA256 = '" + old_sha + r"'[^\n]*",
               f"FROZEN_SHA256 = '{new_sha}'   # E2F: re-pinned after the E2F edit of frozen cell 32 (source pin {old_sha[:12]})",
               outer)
assert new_sha in outer
nb['cells'][oi]['source'] = outer
nb['cells'][0]['source'] = ('# # E2F variant (private): exp356_e2 with Engine 2 on the full-data fpnet2 seeds 0/1; '
                            'edit marked `# E2F:`\n' + src_of(nb['cells'][0]))
for c in nb['cells']:
    s = src_of(c)
    if "COMMIT_MODE = 'smoke'" in s:
        c['source'] = s.replace("COMMIT_MODE = 'smoke'        #", "COMMIT_MODE = 'fast'         #")
json.dump(nb, open(os.path.join(HERE, 'casmi26-exp356-e2f.ipynb'), 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
meta = json.load(open(os.path.join(ROOT, 'kaggle_pkg', 'exp356_e2', 'kernel-metadata.json')))
meta.update(id=KID, title='casmi26-exp356-e2f', code_file='casmi26-exp356-e2f.ipynb', is_private=True)
meta['kernel_sources'] += ['homeshwarrao/casmi26-train-fpnet2-full-s0', 'homeshwarrao/casmi26-train-fpnet2-full-s1']
json.dump(meta, open(os.path.join(HERE, 'kernel-metadata.json'), 'w'), indent=1)
print('frozen sha', old_sha[:12], '->', new_sha[:12], '|', KID)
