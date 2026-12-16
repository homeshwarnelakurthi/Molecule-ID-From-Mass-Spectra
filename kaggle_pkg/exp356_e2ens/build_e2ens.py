"""Build E2ENS = E2A (LB 0.472) whose Engine-2 list is the reciprocal-rank fusion of three of our Engine-2 rankers
(base fpnet2 / + FragFormer feature / MolSet-FP logits), all fitted at run time on our rows kernels.

Edits (marked `# E2ENS:`):
  * frozen cell 32: ENG_FILES = zlib+base64 blob of scripts/engine2/{pv.py, e2_engine.py, e2_ens_runner.py as
    eng_runner.py}, scripts/baseline/fp_molset.py, scripts/features/{frag.py, fragformer_data.py} (compressed to keep the
    notebook under the 1 MiB limit); everything else in the cell (subprocess, 4 h timeout, fallback) unchanged.
  * outer: FROZEN_B64 re-encoded and FROZEN_SHA256 re-pinned; COMMIT_MODE 'smoke' (commit runs execute the pipeline on
    12 visible molecules; the scoring rerun is identical in both modes); header note.
  * kernel-metadata: E2A's + rows kernels e2f-s0..s2, e2m-s0..s2, FragFormer and MolSet training kernels (weights).
Private. Usage: python build_e2ens.py
"""
import base64, hashlib, json, os, re, zlib

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))
PKG = os.path.join(ROOT, 'kaggle_pkg')
SRC = os.path.join(PKG, 'exp356_e2a', 'casmi26-exp356-e2a.ipynb')
KID = 'homeshwarrao/casmi26-exp356-e2ens'
FILES = {'pv.py': 'scripts/engine2/pv.py', 'e2_engine.py': 'scripts/engine2/e2_engine.py',
         'eng_runner.py': 'scripts/engine2/e2_ens_runner.py', 'fp_molset.py': 'scripts/baseline/fp_molset.py',
         'frag.py': 'scripts/features/frag.py', 'fragformer_data.py': 'scripts/features/fragformer_data.py'}
EXTRA_KERNELS = [f'homeshwarrao/casmi26-engine2-rows-{t}-s{i}' for t in ('e2f', 'e2m') for i in range(3)] + \
                ['homeshwarrao/casmi26-train-fragformer', 'homeshwarrao/casmi26-train-molset']


def src_of(c):
    return ''.join(c['source']) if isinstance(c['source'], list) else c['source']


nb = json.load(open(SRC, encoding='utf-8'))
oi = next(i for i, c in enumerate(nb['cells']) if 'FROZEN_B64 = ' in src_of(c))
outer = src_of(nb['cells'][oi])
m = re.search(r"FROZEN_B64 = '([A-Za-z0-9+/=]+)'", outer)
raw = base64.b64decode(m.group(1))
old_sha = hashlib.sha256(raw).hexdigest()
assert old_sha in outer, 'SHA pin not found'
fz = json.loads(raw)
c32 = src_of(fz['cells'][32])
assert c32.lstrip().startswith("'''Our engine (two-ranker"), 'frozen cell 32 moved'

files = {}
for name, rel in FILES.items():
    files[name] = open(os.path.join(ROOT, rel), encoding='utf-8').read().replace('\r\n', '\n')
blob = base64.b64encode(zlib.compress(json.dumps(files).encode(), 9)).decode()
lines = c32.split('\n')
hits = [i for i, ln in enumerate(lines) if ln.startswith('ENG_FILES = {')]
assert len(hits) == 1, hits
lines[hits[0]] = ('import zlib as _e2z, base64 as _e2b   # E2ENS:\n'
                  f"ENG_FILES = json.loads(_e2z.decompress(_e2b.b64decode('{blob}')).decode())   "
                  '# E2ENS: {' + ', '.join(f'{k}: {v}' for k, v in FILES.items()) + '} (compressed)')
lines.insert(hits[0], '# E2ENS: Engine-2 list = RRF (K 3) of three rankers: base fpnet2 (rows e2v1), + FragFormer feature (rows e2f),'
                      ' MolSet-FP (rows e2m); research/ttt_model_designs.md')
new32 = '\n'.join(lines)
fz['cells'][32]['source'] = new32
new_raw = json.dumps(fz).encode()
new_sha = hashlib.sha256(new_raw).hexdigest()
outer = outer.replace(m.group(1), base64.b64encode(new_raw).decode())
outer, n = re.subn(r"FROZEN_SHA256 = '" + old_sha + r"'[^\n]*",
                   f"FROZEN_SHA256 = '{new_sha}'   # E2ENS: re-pinned after the Engine-2 ensemble edit of frozen cell 32", outer)
assert n == 1
nb['cells'][oi]['source'] = outer
hits = [c for c in nb['cells'] if "COMMIT_MODE = 'fast'" in src_of(c)]
assert len(hits) == 1
hits[0]['source'] = src_of(hits[0]).replace("COMMIT_MODE = 'fast'", "COMMIT_MODE = 'smoke'   # E2ENS: commit validates 12 molecules", 1)
nb['cells'][0]['source'] = ('# # E2ENS probe (private): E2A + Engine-2 list = rank fusion of three Engine-2 rankers '
                            '(base / FragFormer feature / MolSet-FP); edits marked `# E2ENS:`\n' + src_of(nb['cells'][0]))
name = KID.split('/')[1]
path = os.path.join(HERE, f'{name}.ipynb')
json.dump(nb, open(path, 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
meta = json.load(open(os.path.join(PKG, 'exp356_e2a', 'kernel-metadata.json')))
meta.update(id=KID, title=name, code_file=f'{name}.ipynb', is_private=True, enable_gpu=True)
meta['kernel_sources'] = list(dict.fromkeys(meta['kernel_sources'] + EXTRA_KERNELS))
json.dump(meta, open(os.path.join(HERE, 'kernel-metadata.json'), 'w'), indent=1)
size = os.path.getsize(path)
print(KID, size, 'bytes (limit 1,048,576) | frozen sha', old_sha[:12], '->', new_sha[:12], '| files',
      {k: hashlib.sha256(v.encode()).hexdigest()[:12] for k, v in files.items()})
assert size < 1_040_000, 'notebook too large'
