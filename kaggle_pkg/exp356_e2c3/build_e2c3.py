"""Build E2C3 = E2A (LB 0.472) + one last cell (e2c3_cell.py): our class-3 generator (v12 gen_tier2) on E2A's final lists,
generated rows inserted with the SAFE rule after rank 3 (research/ttt_model_designs.md, E2C3 pre-registration).

Edits (marked `# E2C3:`):
  * new last code cell = e2c3_cell.py with _C3_SHA filled (sha256 of the code files of homeshwarrao/casmi26-baseline-artifacts
    as uploaded = kaggle_pkg/artifacts/code; the cell skips itself if the mounted files differ);
  * COMMIT_MODE 'smoke' (commit runs execute the pipeline on 12 visible molecules; the scoring rerun is identical in both
    modes); header note;
  * kernel-metadata: E2A's + kernel output homeshwarrao/casmi26-data-build (COCONUT / LOTUS tables for the seed pool).
Private. Usage: python build_e2c3.py
"""
import hashlib, json, os

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))
PKG = os.path.join(ROOT, 'kaggle_pkg')
SRC = os.path.join(PKG, 'exp356_e2a', 'casmi26-exp356-e2a.ipynb')
KID = 'homeshwarrao/casmi26-exp356-e2c3'
CODE = os.path.join(PKG, 'artifacts', 'code')
FILES = ['common.py', 'features.py', 'analog.py', 'generate.py', 'reactions.py', 'gen_tier.py', 'gen_tier2.py',
         'fp_model.py', 'build_library.py', 'build_candidates.py']
EXTRA_KERNELS = ['homeshwarrao/casmi26-data-build']


def src_of(c):
    return ''.join(c['source']) if isinstance(c['source'], list) else c['source']


nb = json.load(open(SRC, encoding='utf-8'))
cell = open(os.path.join(HERE, 'e2c3_cell.py'), encoding='utf-8').read().replace('\r\n', '\n')
sha = {n: hashlib.sha256(open(os.path.join(CODE, n), 'rb').read()).hexdigest() for n in FILES}
old = '_C3_SHA = {}'
assert cell.count(old) == 1
cell = cell.replace(old, '_C3_SHA = ' + json.dumps(sha), 1)
hits = [c for c in nb['cells'] if "COMMIT_MODE = 'fast'" in src_of(c)]
assert len(hits) == 1
hits[0]['source'] = src_of(hits[0]).replace("COMMIT_MODE = 'fast'", "COMMIT_MODE = 'smoke'   # E2C3: commit validates 12 molecules", 1)
assert src_of(nb['cells'][-1]).startswith('# ===== Forward MS/MS Isomer Fusion'), 'E2A last cell moved'
nb['cells'].append(dict(cell_type='code', execution_count=None, metadata={'jupyter': {'source_hidden': True}}, outputs=[],
                        source='# E2C3: new last cell (class-3 generated candidates, SAFE rule)\n' + cell))
nb['cells'][0]['source'] = ('# # E2C3 probe (private): E2A + our class-3 generator, generated rows inserted after rank 3 by the '
                            'SAFE evidence rule (last cell); edits marked `# E2C3:`\n' + src_of(nb['cells'][0]))
name = KID.split('/')[1]
path = os.path.join(HERE, f'{name}.ipynb')
json.dump(nb, open(path, 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
meta = json.load(open(os.path.join(PKG, 'exp356_e2a', 'kernel-metadata.json')))
meta.update(id=KID, title=name, code_file=f'{name}.ipynb', is_private=True, enable_gpu=True)
meta['kernel_sources'] = list(dict.fromkeys(meta['kernel_sources'] + EXTRA_KERNELS))
json.dump(meta, open(os.path.join(HERE, 'kernel-metadata.json'), 'w'), indent=1)
size = os.path.getsize(path)
print(KID, size, 'bytes (limit 1,048,576) | code sha', {k: v[:10] for k, v in sha.items()})
assert size < 1_040_000, 'notebook too large'
