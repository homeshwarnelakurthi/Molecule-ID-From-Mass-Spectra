"""Build E2FF100 = E2A (LB 0.472) + FragFormer re-rank of the Engine-2 top-100 list before the frozen fuse2 RRF.

Engine 2 runs in frozen cell 32 as a subprocess (ENG_FILES['eng_runner.py'] -> /kaggle/working/eng_lists.json, top 40
keys in blend order). The edit replaces only that runner: after e2_engine.run_test it takes the top 100 unique keys
in blend order, scores them with our FragFormer (M1, kernel output homeshwarrao/casmi26-train-fragformer) and
re-orders them by z(blend) + W * z(ff) under the CV-chosen class-1 guard (research/ttt_model_designs.md, E2FF100);
any error falls back to the unchanged Engine-2 lists. The FragFormer code (e2ff.py + scripts/features/frag.py +
fragformer_data.py, lzma) is written by a new outer cell to /kaggle/working/e2ff_code before the pipeline runs.
Edits are marked `# E2FF100:`; FROZEN_SHA256 is re-pinned. Private.
Usage: python build_e2ff100.py <w> <guard: none|lock1|margin> [t]
"""
import base64, hashlib, json, lzma, os, re, sys

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.abspath(os.path.join(HERE, '..'))
ROOT = os.path.abspath(os.path.join(PKG, '..'))
SRC = os.path.join(PKG, 'exp356_e2a', 'casmi26-exp356-e2a.ipynb')
W = float(sys.argv[1]); GUARD = sys.argv[2]; T = float(sys.argv[3]) if len(sys.argv) > 3 else None
assert GUARD in ('none', 'lock1', 'margin') and (GUARD != 'margin' or T is not None)
KID = 'homeshwarrao/casmi26-exp356-e2ff100'
CODE_DIR = '/kaggle/working/e2ff_code'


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

# ---- frozen cell 32: replace ENG_FILES['eng_runner.py'] (the runner string literal) ----
old_runner = open(os.path.join(ROOT, 'scripts', 'engine2', 'e2_runner.py'), encoding='utf-8').read()
old_lit = repr(old_runner)
assert c32.count(old_lit) == 1, 'runner literal not found in frozen cell 32'
anchor = "    res = E.top_lists(recs, S['blend'])\n"
assert old_runner.count(anchor) == 1
new_runner = old_runner.replace(anchor, anchor + (
    "    try:   # E2FF100: FragFormer re-rank of the top-100 Engine-2 list (falls back to the lists above on any error)\n"
    f"        sys.path.insert(0, {CODE_DIR!r})\n"
    "        import e2ff\n"
    f"        _res, _st = e2ff.rerank_lists(E, recs, S, test, E.find('fragformer.pt'), {W!r}, {GUARD!r}, {T!r}, workers=os.cpu_count() or 4)\n"
    "        assert len(_res) == len(res), (len(_res), len(res))\n"
    "        res = _res\n"
    f"        print('E2FF100: w', {W!r}, 'guard', {GUARD!r}, {T!r}, _st, f'{{time.time()-T0:.0f}}s', flush=True)\n"
    "    except Exception as _e:   # E2FF100:\n"
    "        import traceback; traceback.print_exc()\n"
    "        print('E2FF100 fallback: plain Engine-2 lists:', repr(_e), flush=True)\n"), 1)
c32 = c32.replace(old_lit, repr(new_runner), 1)
fz['cells'][32]['source'] = c32
new_raw = json.dumps(fz).encode()
new_sha = hashlib.sha256(new_raw).hexdigest()
outer = outer.replace(m.group(1), base64.b64encode(new_raw).decode())
outer, n = re.subn(r"FROZEN_SHA256 = '" + old_sha + r"'[^\n]*",
                   f"FROZEN_SHA256 = '{new_sha}'   # E2FF100: re-pinned after the Engine-2 runner edit of frozen cell 32", outer)
assert n == 1
nb['cells'][oi]['source'] = outer

# ---- new outer cell (before the pipeline runs): FragFormer code for the Engine-2 runner ----
blob = {n: open(p, 'rb').read().decode('utf-8') for n, p in (
    ('e2ff.py', os.path.join(HERE, 'e2ff.py')), ('frag.py', os.path.join(ROOT, 'scripts', 'features', 'frag.py')),
    ('fragformer_data.py', os.path.join(ROOT, 'scripts', 'features', 'fragformer_data.py')))}
packed = base64.b64encode(lzma.compress(json.dumps(blob).encode(), preset=9 | lzma.PRESET_EXTREME)).decode()
cell = ("# E2FF100: FragFormer code used by the Engine-2 runner (frozen cell 32) to re-rank its top-100 list.\n"
        "# e2ff.py (kaggle_pkg/exp356_e2ff100), frag.py + fragformer_data.py (scripts/features); lzma + base64.\n"
        "import base64 as _eb64, json as _ejs, lzma as _elz, os as _eos\n"
        f"_eos.makedirs({CODE_DIR!r}, exist_ok=True)\n"
        f"for _n, _s in _ejs.loads(_elz.decompress(_eb64.b64decode('{packed}'))).items():\n"
        f"    open(_eos.path.join({CODE_DIR!r}, _n), 'w', encoding='utf-8').write(_s)\n"
        f"print('E2FF100 code ->', {CODE_DIR!r}, sorted(_eos.listdir({CODE_DIR!r})), flush=True)\n")
nb['cells'].insert(oi + 1, dict(cell_type='code', execution_count=None, metadata={'jupyter': {'source_hidden': True}},
                                outputs=[], source=cell))
g = f'{GUARD}' + (f' {T}' if T is not None else '')
nb['cells'][0]['source'] = (f'# # E2FF100 probe (private): E2A + FragFormer re-rank of the Engine-2 top-100 list before fusion '
                            f'(w {W}, guard {g}); edits marked `# E2FF100:`\n' + src_of(nb['cells'][0]))
name = KID.split('/')[1]
path = os.path.join(HERE, f'{name}.ipynb')
json.dump(nb, open(path, 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
meta = json.load(open(os.path.join(PKG, 'exp356_e2a', 'kernel-metadata.json')))
meta.update(id=KID, title=name, code_file=f'{name}.ipynb', is_private=True)
meta['kernel_sources'] = list(dict.fromkeys(meta['kernel_sources'] + ['homeshwarrao/casmi26-train-fragformer']))
json.dump(meta, open(os.path.join(HERE, 'kernel-metadata.json'), 'w'), indent=1)
size = os.path.getsize(path)
print(KID, size, 'bytes (limit 1,048,576) | sha', old_sha[:12], '->', new_sha[:12])
assert size < 1_048_576, 'notebook over the 1 MiB limit'
