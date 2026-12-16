"""Build E2PC = E2A + full-PubChem pool extension in Engine 2 (research/ttt_model_designs.md, PC). Private.

Only change vs E2A: in frozen cell 32, ENG_FILES['e2_engine.py'] (E2A's own copy) gets the PC block of
scripts/engine2/e2_engine.py (pc_extend + helpers, verbatim) and setup()/run_test() call it; ENG_FILES['eng_runner.py']
switches it on (E2_PC = our pubchem_full build from kernel output homeshwarrao/casmi26-data-build, E2_PC_K = K).
FROZEN_SHA256 re-pinned. COMMIT_MODE 'smoke' so the commit run exercises the PC path on 12 molecules.
Usage: python build_e2pc.py <K> [kernel-slug]
"""
import ast
import base64
import hashlib
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))
PKG = os.path.join(ROOT, 'kaggle_pkg')
SRC = os.path.join(PKG, 'exp356_e2a', 'casmi26-exp356-e2a.ipynb')
K = int(sys.argv[1])
KID = 'homeshwarrao/' + (sys.argv[2] if len(sys.argv) > 2 else 'casmi26-exp356-e2pc')
OUT = HERE if len(sys.argv) <= 2 else os.path.join(PKG, KID.split('/')[1].replace('casmi26-', '').replace('-', '_'))
os.makedirs(OUT, exist_ok=True)


def src_of(c):
    return ''.join(c['source']) if isinstance(c['source'], list) else c['source']


def sub1(s, old, new):
    assert s.count(old) == 1, (old[:60], s.count(old))
    return s.replace(old, new)


cur = open(os.path.join(ROOT, 'scripts', 'engine2', 'e2_engine.py'), encoding='utf-8').read().replace('\r\n', '\n')
a = cur.index('# ---------------------------------------------------------------------------------------------\n# PC: full-PubChem')
b = cur.index('\n\n# ---------------------------------------------------------------------------------------------\n# index (verbatim)')
PC_BLOCK = '\n\n' + cur[a:b]
PC_QUERIES = '''def pc_queries(fpm, te, efix_tims):   # PC: E2A engine's test_queries yields 6 fields (no instrument family)
    out = []
    for mid, raw_specs, precs, adducts, modes, ces in test_queries(te, efix_tims):
        nms = pv.neutral_mass(np.asarray(precs, np.float64), np.asarray(adducts, dtype=object))
        nms = nms[np.isfinite(nms)]
        if not len(nms): continue
        out.append((mid, float(np.median(nms)), fpm.logits(fpm.items(raw_specs, precs, adducts, modes, ces))))
    return out


'''

nb = json.load(open(SRC, encoding='utf-8'))
oi = next(i for i, c in enumerate(nb['cells']) if 'FROZEN_B64 = ' in src_of(c))
outer = src_of(nb['cells'][oi])
m = re.search(r"FROZEN_B64 = '([A-Za-z0-9+/=]+)'", outer)
raw = base64.b64decode(m.group(1))
old_sha = hashlib.sha256(raw).hexdigest()
assert old_sha in outer
fz = json.loads(raw)
c32 = src_of(fz['cells'][32])
lines = c32.split('\n')
li = next(i for i, l in enumerate(lines) if l.startswith('ENG_FILES = '))
ln = lines[li]
cut = ln.rindex('   # E2:')
files = ast.literal_eval(ln[len('ENG_FILES = '):cut])

e = files['e2_engine.py']
e = sub1(e, '\n\n# ---------------------------------------------------------------------------------------------\n# index (verbatim)',
         PC_BLOCK + '\n\n# ---------------------------------------------------------------------------------------------\n# index (verbatim)')
e = sub1(e, '''def setup(train_path, pool_dir, fp_paths, code_dir, exclude_rows=None):
    global POOL
    L = load_library(train_path, exclude_rows); log(f"library {len(L['prec']):,} spectra")
    POOL = load_pool(pool_dir, set(k for k in L["ik"] if k is not None))
    L["row_p"] = POOL["k2i"].reindex(L["ik"]).fillna(-1).values.astype(np.int64)
    I = build_index(L)
    fpm = FPModels(fp_paths, code_dir) if fp_paths else None
    return L, I, fpm''', PC_QUERIES + '''def setup(train_path, pool_dir, fp_paths, code_dir, exclude_rows=None, te=None, efix_tims=False, workers=4):
    global POOL
    L = load_library(train_path, exclude_rows); log(f"library {len(L['prec']):,} spectra")
    POOL = load_pool(pool_dir, set(k for k in L["ik"] if k is not None))
    fpm = FPModels(fp_paths, code_dir) if fp_paths else None
    if os.environ.get("E2_PC") and te is not None and fpm is not None:   # PC: full-PubChem extension
        try:   # POOL is only replaced at the very end of pc_extend, so a failure leaves the original pool
            pc_extend(os.environ["E2_PC"], pc_queries(fpm, te, efix_tims), int(os.environ.get("E2_PC_K", "50")), workers,
                      os.path.join(pool_dir, "bits.npy"), 0)
        except Exception as e:  # noqa: BLE001
            log(f"PC: extension failed, original pool kept: {type(e).__name__}: {e}")
    L["row_p"] = POOL["k2i"].reindex(L["ik"]).fillna(-1).values.astype(np.int64)
    I = build_index(L)
    return L, I, fpm''')
e = sub1(e, '''    L, I, fpm = setup(train_path, pool_dir, fp_paths, code_dir, exclude_rows)
    te = pq.read_table(test_path).to_pandas()
    if keep_mids is not None: te = te[te.molecule_id.isin(keep_mids)]
    if limit:
        keep = sorted(te.molecule_id.unique())[:limit]; te = te[te.molecule_id.isin(keep)]
''', '''    te = pq.read_table(test_path).to_pandas()
    if keep_mids is not None: te = te[te.molecule_id.isin(keep_mids)]
    if limit:
        keep = sorted(te.molecule_id.unique())[:limit]; te = te[te.molecule_id.isin(keep)]
    L, I, fpm = setup(train_path, pool_dir, fp_paths, code_dir, exclude_rows, te=te, efix_tims=efix_tims, workers=workers)
''')
if os.environ.get('PC_FLOOR'):   # PC_FLOOR=N: no PubChem addition among the first N positions of any Engine-2 list
    NF = int(os.environ['PC_FLOOR'])   # N=1 is E2PC1 (the best other candidate moved up, the rest unchanged)
    e = sub1(e, '''        order = np.argsort(-scores[mid], kind="mergesort")[:pre]
''', f'''        order = np.argsort(-scores[mid], kind="mergesort")[:pre]
        if "pc" in POOL and len(order):   # PC floor: the first {NF} non-PubChem candidates lead, the rest keep their order
            f = POOL["pc"][r["cand"][order]]
            h = np.where(~f)[0][:{NF}]
            order = np.concatenate([order[h], order[np.setdiff1d(np.arange(len(order)), h)]])
''')
files['e2_engine.py'] = e
r = files['eng_runner.py']
r = sub1(r, "    recs, S = E.run_test(", f"""    pcs = sorted(glob.glob('/kaggle/input/**/external_rebuilt/pubchem_full/index.json', recursive=True), key=len)
    if pcs:   # PC: full-PubChem pool extension, top {K} per molecule by fpnet2 log-likelihood
        os.environ['E2_PC'] = os.path.dirname(pcs[0]); os.environ['E2_PC_K'] = '{K}'
    print('E2 PC:', os.environ.get('E2_PC'), os.environ.get('E2_PC_K'), flush=True)
    recs, S = E.run_test(""")
files['eng_runner.py'] = r
lines[li] = 'ENG_FILES = ' + repr(files) + ln[cut:] + f'   # PC: e2_engine + eng_runner with the full-PubChem extension (K {K})'
fz['cells'][32]['source'] = '\n'.join(lines)
new_raw = json.dumps(fz).encode()
new_sha = hashlib.sha256(new_raw).hexdigest()
outer = outer.replace(m.group(1), base64.b64encode(new_raw).decode())
outer = re.sub(r"FROZEN_SHA256 = '" + old_sha + r"'[^\n]*",
               f"FROZEN_SHA256 = '{new_sha}'   # PC: re-pinned after the PC edit of frozen cell 32 (E2A pin was {old_sha[:12]})", outer)
assert new_sha in outer
nb['cells'][oi]['source'] = outer
for c in nb['cells']:
    s = src_of(c)
    if "COMMIT_MODE = 'fast'" in s:
        c['source'] = s.replace("COMMIT_MODE = 'fast'", "COMMIT_MODE = 'smoke'   # PC: commit run exercises the PC path", 1)
name = KID.split('/')[1]
nb['cells'][0]['source'] = f'# # E2PC probe (private): E2A + full-PubChem pool extension in Engine 2 (K {K})\n' + src_of(nb['cells'][0])
path = os.path.join(OUT, f'{name}.ipynb')
json.dump(nb, open(path, 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
meta = json.load(open(os.path.join(PKG, 'exp356_e2a', 'kernel-metadata.json')))
meta.update(id=KID, title=name, code_file=f'{name}.ipynb', is_private=True)
meta['kernel_sources'] = list(dict.fromkeys(meta['kernel_sources'] + ['homeshwarrao/casmi26-data-build']))
json.dump(meta, open(os.path.join(OUT, 'kernel-metadata.json'), 'w'), indent=1)
print(KID, os.path.getsize(path), 'bytes | sha', old_sha[:12], '->', new_sha[:12])
