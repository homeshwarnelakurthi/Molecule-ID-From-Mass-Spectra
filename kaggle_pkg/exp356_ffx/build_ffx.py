"""Build kaggle_pkg/exp356_ffx/casmi26-exp356-ffx.ipynb = exp356-asr (LB 0.432) + one final cell: FFX, our FragFormer
(M1) re-order of ranks 2-25 (rank 1 locked). Private. Usage: python build_ffx.py"""
import base64, json, os

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))
SRC = os.path.join(ROOT, 'kaggle_pkg', 'exp356_asr', 'casmi26-exp356-asr.ipynb')
KID = 'homeshwarrao/casmi26-exp356-ffx'
NAME = KID.split('/')[1]
import zlib
mods = {n: base64.b64encode(zlib.compress(open(os.path.join(ROOT, 'scripts', 'features', n), 'rb').read(), 9)).decode()
        for n in ('frag.py', 'fragformer_data.py')}
cell = f'_FFX_MODS = {json.dumps(mods)}\n' + open(os.path.join(HERE, 'ffx_cell.py'), encoding='utf-8').read()
nb = json.load(open(SRC, encoding='utf-8'))
nb['cells'].append(dict(cell_type='code', execution_count=None, metadata={'jupyter': {'source_hidden': True}},
                        outputs=[], source=cell))
c0 = nb['cells'][0]['source']; c0 = ''.join(c0) if isinstance(c0, list) else c0
nb['cells'][0]['source'] = '# # FFX probe (private): ASR + FragFormer re-order of ranks 2-25 (last cell)\n' + c0
json.dump(nb, open(os.path.join(HERE, f'{NAME}.ipynb'), 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
meta = json.load(open(os.path.join(ROOT, 'kaggle_pkg', 'exp356_asr', 'kernel-metadata.json')))
meta.update(id=KID, title=NAME, code_file=f'{NAME}.ipynb', is_private=True)
meta['kernel_sources'] = list(dict.fromkeys(meta['kernel_sources'] + ['homeshwarrao/casmi26-train-fragformer']))
json.dump(meta, open(os.path.join(HERE, 'kernel-metadata.json'), 'w'), indent=1)
print(KID, 'cells', len(nb['cells']))
