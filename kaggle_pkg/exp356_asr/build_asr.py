"""Build kaggle_pkg/exp356_asr/casmi26-exp356-asr.ipynb from exp356_clean (read-only source). Diagnostic, private.

Bisect probe ASR (assets restored): exp356_clean with its three outer asset switches set back to the public
pipeline's values (ext-lib Source A+B, FR 3-25 on, virtual NP tier on) and the public datasets those need attached,
plus the reproduction-assets bundle (engine FP bank model). Engine 2 stays off and the frozen pipeline is unchanged,
so asr vs clean (0.418) measures items 10 + 14-16 of research/engine2_rebuild.md section 4 together, and
fork (0.514) vs asr measures Engine 2 plus the remaining frozen-pipeline differences.
Usage: python build_asr.py
"""
import json, os

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))
SRC = os.path.join(ROOT, 'kaggle_pkg', 'exp356_clean', 'casmi26-exp356-clean.ipynb')
FORK_META = os.path.join(ROOT, 'kaggle_pkg', 'exp356_fork', 'kernel-metadata.json')
KID = 'homeshwarrao/casmi26-exp356-asr'
NAME = KID.split('/')[1]
EDITS = [("CLEAN_EXTLIB = 'ours'", "CLEAN_EXTLIB = 'public'   # ASR: restored"),
         ("CLEAN_FR325 = False", "CLEAN_FR325 = True   # ASR: restored"),
         ("CLEAN_VT = False", "CLEAN_VT = True   # ASR: restored"),
         ("COMMIT_MODE = 'smoke'        #", "COMMIT_MODE = 'fast'         #")]


def src_of(c):
    return ''.join(c['source']) if isinstance(c['source'], list) else c['source']


nb = json.load(open(SRC, encoding='utf-8'))
for old, new in EDITS:
    hits = [c for c in nb['cells'] if old in src_of(c)]
    assert len(hits) == 1, (old, len(hits))
    hits[0]['source'] = src_of(hits[0]).replace(old, new, 1)
nb['cells'][0]['source'] = ('# # ASR probe (private, diagnostic): clean + public asset switches restored; edits marked `# ASR:`\n'
                            + src_of(nb['cells'][0]))
json.dump(nb, open(os.path.join(HERE, f'{NAME}.ipynb'), 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
meta = json.load(open(os.path.join(os.path.dirname(SRC), 'kernel-metadata.json')))
fork = json.load(open(FORK_META))
meta.update(id=KID, title=NAME, code_file=f'{NAME}.ipynb', is_private=True)
meta['dataset_sources'] = list(dict.fromkeys(meta['dataset_sources'] + fork['dataset_sources']))
meta['kernel_sources'] = list(dict.fromkeys(meta['kernel_sources'] + fork['kernel_sources']))
json.dump(meta, open(os.path.join(HERE, 'kernel-metadata.json'), 'w'), indent=1)
print(KID, '| datasets', len(meta['dataset_sources']))
