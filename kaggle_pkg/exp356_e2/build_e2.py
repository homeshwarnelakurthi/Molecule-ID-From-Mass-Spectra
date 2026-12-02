"""Build kaggle_pkg/exp356_e2/casmi26-exp356-e2.ipynb from kaggle_pkg/exp356_clean (read-only source).

Edits (all marked `# E2:`):
  * frozen cell 32: ENG_FILES = our scripts/engine2/{pv.py, e2_engine.py, e2_runner.py as eng_runner.py};
    the public eng_runner.py write is dropped; CLEAN_ENGINE2 = True.
  * outer: FROZEN_B64 re-encoded, FROZEN_SHA256 re-pinned, header note.
  * kernel-metadata: id homeshwarrao/casmi26-exp356-e2, + homeshwarrao/casmi26-baseline-artifacts (fpnet2 + code),
    + kernel outputs homeshwarrao/casmi26-engine2-pool and the Engine-2 rows kernels.
Usage: python build_e2.py <rows kernel slug> [<rows kernel slug> ...]
"""
import base64
import hashlib
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))
SRC = os.path.join(ROOT, 'kaggle_pkg', 'exp356_clean', 'casmi26-exp356-clean.ipynb')
E2 = os.path.join(ROOT, 'scripts', 'engine2')
rows_kernels = sys.argv[1:]
assert rows_kernels, 'pass the rows kernel slugs'


def src_of(c):
    return ''.join(c['source']) if isinstance(c['source'], list) else c['source']


nb = json.load(open(SRC, encoding='utf-8'))
oi = next(i for i, c in enumerate(nb['cells']) if 'FROZEN_B64 = ' in src_of(c))
outer = src_of(nb['cells'][oi])
m = re.search(r"FROZEN_B64 = '([A-Za-z0-9+/=]+)'", outer)
raw = base64.b64decode(m.group(1))
old_sha = hashlib.sha256(raw).hexdigest()
assert old_sha in outer, 'clean notebook SHA pin not found'
fz = json.loads(raw)
c32 = src_of(fz['cells'][32])
assert c32.lstrip().startswith("'''Our engine (two-ranker"), 'frozen cell 32 moved'

files = {'pv.py': open(os.path.join(E2, 'pv.py'), encoding='utf-8').read(),
         'e2_engine.py': open(os.path.join(E2, 'e2_engine.py'), encoding='utf-8').read(),
         'eng_runner.py': open(os.path.join(E2, 'e2_runner.py'), encoding='utf-8').read()}
lines = c32.split('\n')
out = []
for ln in lines:
    if ln.startswith('ENG_FILES = {'):
        out.append('# E2: Engine 2 rebuilt eligibly (research/engine2_rebuild.md): our pool, PeakFormer fpnet2 and rankers fitted on')
        out.append('# E2: our own structure-held-out rows (scripts/engine2/build_rank_rows.py); replaces prvsiyan/megayak assets.')
        out.append('ENG_FILES = ' + repr(files) + '   # E2: scripts/engine2/{pv.py, e2_engine.py, e2_runner.py}')
    elif ln.startswith("open(os.path.join(ENG_DIR, 'eng_runner.py'), 'w').write("):
        out.append("# E2: the public eng_runner.py is replaced by scripts/engine2/e2_runner.py (written from ENG_FILES above)")
    elif ln.startswith('CLEAN_ENGINE2 = False'):
        out.append('CLEAN_ENGINE2 = True   # E2: Engine 2 re-enabled on our eligible rebuild (was False in exp356_clean)')
    else:
        out.append(ln)
new32 = '\n'.join(out)
assert new32.count('# E2:') >= 4, 'cell 32 edits incomplete'
fz['cells'][32]['source'] = new32
new_raw = json.dumps(fz).encode()
new_sha = hashlib.sha256(new_raw).hexdigest()
outer = outer.replace(m.group(1), base64.b64encode(new_raw).decode())
outer = re.sub(r"FROZEN_SHA256 = '" + old_sha + r"'[^\n]*",
               f"FROZEN_SHA256 = '{new_sha}'   # E2: re-pinned after the E2 edit of frozen cell 32 (exp356_clean pin was {old_sha[:12]})",
               outer)
assert new_sha in outer
nb['cells'][oi]['source'] = outer
nb['cells'][0]['source'] = ('# # E2 variant (homeshwarrao, private): exp356_clean + Engine 2 rebuilt eligibly; edits marked `# E2:`; '
                            'see research/engine2_rebuild.md\n' + src_of(nb['cells'][0]))
json.dump(nb, open(os.path.join(HERE, 'casmi26-exp356-e2.ipynb'), 'w', encoding='utf-8'), ensure_ascii=False, indent=1)

meta = json.load(open(os.path.join(ROOT, 'kaggle_pkg', 'exp356_clean', 'kernel-metadata.json')))
meta.update(id='homeshwarrao/casmi26-exp356-e2', title='casmi26-exp356-e2', code_file='casmi26-exp356-e2.ipynb', is_private=True)
if 'homeshwarrao/casmi26-baseline-artifacts' not in meta['dataset_sources']:
    meta['dataset_sources'].append('homeshwarrao/casmi26-baseline-artifacts')
meta['kernel_sources'] = list(dict.fromkeys(meta['kernel_sources'] + ['homeshwarrao/casmi26-engine2-pool'] + rows_kernels))
json.dump(meta, open(os.path.join(HERE, 'kernel-metadata.json'), 'w'), indent=1)
print('frozen sha', old_sha[:12], '->', new_sha[:12], '| kernel_sources', meta['kernel_sources'])
