"""Leaderboard probe: copy a built exp356 kernel folder and change the Engine-2 fusion weight ALPHA (frozen cell 45,
`ALPHA, KRR = 0.6, 3.0`, also read by the metric-identity overlay of cell 49). FROZEN_SHA256 re-pinned. Private.

python probe_alpha.py <src folder, e.g. exp356_e2a> <new kernel slug> <alpha> [rows: e2v1|e2p]
"""
import base64
import hashlib
import json
import os
import re
import sys

PKG = os.path.dirname(os.path.abspath(__file__))
src, slug, alpha = sys.argv[1], sys.argv[2], float(sys.argv[3])
rows = sys.argv[4] if len(sys.argv) > 4 else None
sdir = os.path.join(PKG, src)
meta = json.load(open(os.path.join(sdir, 'kernel-metadata.json')))
nb = json.load(open(os.path.join(sdir, meta['code_file']), encoding='utf-8'))
src_of = lambda c: ''.join(c['source']) if isinstance(c['source'], list) else c['source']
oi = next(i for i, c in enumerate(nb['cells']) if 'FROZEN_B64 = ' in src_of(c))
outer = src_of(nb['cells'][oi])
m = re.search(r"FROZEN_B64 = '([^']+)'", outer)
old_sha = re.search(r"FROZEN_SHA256 = '([0-9a-f]{64})'", outer).group(1)
raw = base64.b64decode(m.group(1))
assert hashlib.sha256(raw).hexdigest() == old_sha
fz = json.loads(raw)
c45 = src_of(fz['cells'][45])
assert c45.count('ALPHA, KRR = 0.6, 3.0') == 1
fz['cells'][45]['source'] = c45.replace('ALPHA, KRR = 0.6, 3.0', f'ALPHA, KRR = {alpha}, 3.0   # probe: Engine-2 fusion weight (was 0.6)')
new_raw = json.dumps(fz).encode()
new_sha = hashlib.sha256(new_raw).hexdigest()
outer = outer.replace(m.group(1), base64.b64encode(new_raw).decode())
outer = re.sub(r"FROZEN_SHA256 = '" + old_sha + r"'[^\n]*",
               f"FROZEN_SHA256 = '{new_sha}'   # probe: ALPHA {alpha} (previous pin {old_sha[:12]})", outer)
assert new_sha in outer
nb['cells'][oi]['source'] = outer
nb['cells'][0]['source'] = f'# # Probe (private): Engine-2 fusion weight ALPHA {alpha}\n' + src_of(nb['cells'][0])
out = os.path.join(PKG, slug.replace('casmi26-', '').replace('-', '_'))
os.makedirs(out, exist_ok=True)
json.dump(nb, open(os.path.join(out, f'{slug}.ipynb'), 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
meta.update(id='homeshwarrao/' + slug, title=slug, code_file=f'{slug}.ipynb', is_private=True)
if rows:
    ks = [s for s in meta['kernel_sources'] if 'engine2-rows-' not in s]
    n = 5 if rows == 'e2p' else 3
    meta['kernel_sources'] = ks + [f'homeshwarrao/casmi26-engine2-rows-{rows}-s{i}' for i in range(n)]
json.dump(meta, open(os.path.join(out, 'kernel-metadata.json'), 'w'), indent=1)
print(meta['id'], '| sha', old_sha[:12], '->', new_sha[:12], '| rows', [s for s in meta['kernel_sources'] if 'rows' in s])
