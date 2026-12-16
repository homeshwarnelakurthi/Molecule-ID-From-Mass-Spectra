"""Build E2A (= exp356-e2 v2, LB 0.449, + the ASR public asset switches) and E2AX (= E2A + FFX last cell, our FragFormer
re-order of ranks 2-25 with rank 1 locked). Private. Usage: python build_e2a.py"""
import base64, json, os, zlib

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))
PKG = os.path.join(ROOT, 'kaggle_pkg')
SRC = os.path.join(PKG, 'exp356_e2', 'casmi26-exp356-e2.ipynb')
EDITS = [("CLEAN_EXTLIB = 'ours'", "CLEAN_EXTLIB = 'public'   # E2A: restored"),
         ("CLEAN_FR325 = False", "CLEAN_FR325 = True   # E2A: restored"),
         ("CLEAN_VT = False", "CLEAN_VT = True   # E2A: restored"),
         ("COMMIT_MODE = 'smoke'", "COMMIT_MODE = 'fast'")]


def src_of(c):
    return ''.join(c['source']) if isinstance(c['source'], list) else c['source']


def build(kid, out_dir, ffx):
    name = kid.split('/')[1]
    nb = json.load(open(SRC, encoding='utf-8'))
    for old, new in EDITS:
        hits = [c for c in nb['cells'] if old in src_of(c)]
        assert len(hits) == 1, (old, len(hits))
        hits[0]['source'] = src_of(hits[0]).replace(old, new, 1)
    note = '# # E2A probe (private): E2 v2 + public asset switches restored (edits marked `# E2A:`)'
    if ffx:
        mods = {n: base64.b64encode(zlib.compress(open(os.path.join(ROOT, 'scripts', 'features', n), 'rb').read(), 9)).decode()
                for n in ('frag.py', 'fragformer_data.py')}
        cell = f'_FFX_MODS = {json.dumps(mods)}\n' + open(os.path.join(PKG, 'exp356_ffx', 'ffx_cell.py'), encoding='utf-8').read()
        nb['cells'].append(dict(cell_type='code', execution_count=None, metadata={'jupyter': {'source_hidden': True}},
                                outputs=[], source=cell))
        note += ' + FFX FragFormer re-order of ranks 2-25 (last cell)'
    nb['cells'][0]['source'] = note + '\n' + src_of(nb['cells'][0])
    path = os.path.join(out_dir, f'{name}.ipynb')
    json.dump(nb, open(path, 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    meta = json.load(open(os.path.join(PKG, 'exp356_e2', 'kernel-metadata.json')))
    asr = json.load(open(os.path.join(PKG, 'exp356_asr', 'kernel-metadata.json')))
    meta.update(id=kid, title=name, code_file=f'{name}.ipynb', is_private=True)
    meta['dataset_sources'] = list(dict.fromkeys(meta['dataset_sources'] + asr['dataset_sources']))
    ks = meta['kernel_sources'] + asr['kernel_sources'] + (['homeshwarrao/casmi26-train-fragformer'] if ffx else [])
    meta['kernel_sources'] = list(dict.fromkeys(ks))
    json.dump(meta, open(os.path.join(out_dir, 'kernel-metadata.json'), 'w'), indent=1)
    print(kid, os.path.getsize(path), 'bytes |', len(meta['dataset_sources']), 'datasets', len(meta['kernel_sources']), 'kernels')


build('homeshwarrao/casmi26-exp356-e2a', HERE, False)
build('homeshwarrao/casmi26-exp356-e2ax', os.path.join(PKG, 'exp356_e2ax'), True)
