"""Build E2PW = E2A (LB 0.472) + per-molecule Engine-2 fusion weight (a two-expert router in frozen cell 45).

Frozen cell 45 fuses the Engine-1 main list and the Engine-2 list by reciprocal rank with Engine 2 weighted ALPHA = 0.6.
Our eligible Engine 2 trails the public one on library matches (-0.049 class 1 on the holdout) and leads on PubChem
(+0.014 class 2), so the weight is routed per molecule: ALPHA_LIB when the library match is strong (BASE lib_max >= TAU),
ALPHA otherwise. Edits are marked `# E2PW:`; FROZEN_SHA256 is re-pinned. Private. Usage: python build_e2pw.py [alpha_lib] [tau] [kernel-slug]; tau 0 = one global Engine-2 weight
"""
import base64, hashlib, json, os, re, sys

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.abspath(os.path.join(HERE, '..'))
SRC = os.path.join(PKG, 'exp356_e2a', 'casmi26-exp356-e2a.ipynb')
ALPHA_LIB = float(sys.argv[1]) if len(sys.argv) > 1 else 0.3
TAU = float(sys.argv[2]) if len(sys.argv) > 2 else 0.825
KID = 'homeshwarrao/' + (sys.argv[3] if len(sys.argv) > 3 else 'casmi26-exp356-e2pw')
OUT = os.path.join(PKG, KID.split('/')[1].replace('casmi26-', '').replace('-', '_')) if len(sys.argv) > 3 else HERE
os.makedirs(OUT, exist_ok=True)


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
c45 = src_of(fz['cells'][45])
assert c45.startswith('ALPHA, KRR = 0.6, 3.0'), 'frozen cell 45 moved'

edits = [
    ('ALPHA, KRR = 0.6, 3.0\n',
     'ALPHA, KRR = 0.6, 3.0\n'
     f'ALPHA_LIB, ALPHA_LIB_TAU = {ALPHA_LIB}, {TAU}   # E2PW: Engine-2 weight when the library match is strong\n'
     'def _alpha_of(mid):   # E2PW: per-molecule router on the Engine-1 library match (BASE[mid][2] = lib_max)\n'
     '    b = BASE.get(mid) if mid in BASE else BASE.get(str(mid))\n'
     '    lm = float(b[2]) if b is not None and len(b) > 2 else 0.0\n'
     '    return ALPHA_LIB if lm >= ALPHA_LIB_TAU else ALPHA\n'
     'N_ALPHA_LIB = 0   # E2PW: count of molecules routed to ALPHA_LIB\n'),
    ('def fuse2(v_smis, e_smis, e_keys, n=40):\n    sc, smi_of = {}, {}\n',
     'def fuse2(v_smis, e_smis, e_keys, n=40, alpha=None):   # E2PW: alpha argument\n'
     '    a_ = ALPHA if alpha is None else alpha   # E2PW:\n    sc, smi_of = {}, {}\n'),
    ("sc[k] = sc.get(k, 0.0) + ALPHA / (KRR + r); smi_of.setdefault(k, s)",
     "sc[k] = sc.get(k, 0.0) + a_ / (KRR + r); smi_of.setdefault(k, s)   # E2PW: was ALPHA"),
    ("            fsm, fk, fsc = fuse2(vs, e['smiles'], e['keys'])\n",
     "            _a = _alpha_of(mid); N_ALPHA_LIB += int(_a != ALPHA)   # E2PW:\n"
     "            fsm, fk, fsc = fuse2(vs, e['smiles'], e['keys'], alpha=_a)   # E2PW: per-molecule weight\n"),
    ("print('V1 inference complete;",
     "print('E2PW: molecules with Engine-2 weight', ALPHA_LIB, '(lib_max >=', ALPHA_LIB_TAU, '):', N_ALPHA_LIB, flush=True)   # E2PW:\n"
     "print('V1 inference complete;"),
]
for old, new in edits:
    assert c45.count(old) == 1, ('edit anchor', old[:60], c45.count(old))
    c45 = c45.replace(old, new, 1)
fz['cells'][45]['source'] = c45
new_raw = json.dumps(fz).encode()
new_sha = hashlib.sha256(new_raw).hexdigest()
outer = outer.replace(m.group(1), base64.b64encode(new_raw).decode())
outer, n = re.subn(r"FROZEN_SHA256 = '" + old_sha + r"'[^\n]*",
                   f"FROZEN_SHA256 = '{new_sha}'   # E2PW: re-pinned after the per-molecule ALPHA edit of frozen cell 45", outer)
assert n == 1
nb['cells'][oi]['source'] = outer
nb['cells'][0]['source'] = (f'# # E2PW probe (private): E2A + per-molecule Engine-2 fusion weight ({ALPHA_LIB} if lib_max >= {TAU}, '
                            'else 0.6); edits marked `# E2PW:`\n' + src_of(nb['cells'][0]))
name = KID.split('/')[1]
path = os.path.join(OUT, f'{name}.ipynb')
json.dump(nb, open(path, 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
meta = json.load(open(os.path.join(PKG, 'exp356_e2a', 'kernel-metadata.json')))
meta.update(id=KID, title=name, code_file=f'{name}.ipynb', is_private=True)
json.dump(meta, open(os.path.join(OUT, 'kernel-metadata.json'), 'w'), indent=1)
print(KID, os.path.getsize(path), 'bytes | sha', old_sha[:12], '->', new_sha[:12])
