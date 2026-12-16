"""python make_kernels.py MODE LIMIT [rows kernel slugs...] -> kaggle_pkg/engine2_eval/<mode>[_lim]/"""
import json, os, subprocess, sys
here = os.path.dirname(os.path.abspath(__file__)); root = os.path.abspath(os.path.join(here, '..', '..'))
mode, limit, rows = sys.argv[1], int(sys.argv[2]), sys.argv[3:]
FP = os.environ.get('E2_FP', 'fpnet2')
PCK = os.environ.get('E2_PC_K', '0')   # PC: >0 = full-PubChem pool extension, top-K per molecule (kernel output homeshwarrao/casmi26-data-build)
FF = os.environ.get('E2_FF', '0')   # '1' = M1 FragFormer feature block (kernel output homeshwarrao/casmi26-train-fragformer)   # 'molset' = M2
name = mode + ('-molset' if FP == 'molset' else '') + ('-ff' if FF == '1' else '') + (f'-lim{limit}' if limit else '') + os.environ.get('E2_NAME', '')
d = os.path.join(here, name); os.makedirs(d, exist_ok=True)
src = open(os.path.join(here, 'driver_template.py')).read().replace('__MODE__', mode).replace('__LIMIT__', str(limit)).replace('__FP__', FP).replace('__FF__', FF).replace('__PCK__', PCK).replace('__PCDUMP__', os.environ.get('E2_PC_DUMP', '0'))
EXTRA = (['--dump-top', os.environ['E2_DUMP']] if os.environ.get('E2_DUMP') else []) + (['--shard', os.environ['E2_SHARD']] if os.environ.get('E2_SHARD') else []) + (['--classes', os.environ['E2_CLASSES']] if os.environ.get('E2_CLASSES') else [])
src = src.replace('__EXTRA__', repr(EXTRA))   # opt-in: E2_DUMP=<N> (top-N score dump), E2_SHARD=i/n (molecule shard)
open(os.path.join(d, 'driver.py'), 'w', newline='\n').write(src)
slug = f'casmi26-engine2-eval-{name}'
ds = ['metric/rdkit-2026-3-3-wheel', 'homeshwarrao/casmi26-holdout']
ks = []
extra = [os.path.join(root, 'scripts', 'baseline', 'fp_molset.py'), os.path.join(root, 'scripts', 'features', 'frag.py'), os.path.join(root, 'scripts', 'features', 'fragformer_data.py')]
if mode == 'ours':
    ds += ['homeshwarrao/casmi26-baseline-artifacts']; ks = ['homeshwarrao/casmi26-engine2-pool'] + rows + (['homeshwarrao/casmi26-train-molset'] if FP == 'molset' else []) + (['homeshwarrao/casmi26-train-fragformer'] if FF == '1' else []) + (['homeshwarrao/casmi26-data-build'] if PCK != '0' else [])
else:
    ds += ['prvsiyan/casmi26-ranker-features', 'megayak/casmi26-simulated-ranker-rows', 'prvsiyan/casmi26-fp-models-v2',
           'prvsiyan/coconut-casmi26-candidates', 'sergiomalv/casmi-chebi-lmsd-structures',
           'franciscoangulo/casmi26-pubchemlite-cc0-candidate-fingerprints']
    extra += [os.path.join(here, 'orig', 'casmi_engine.py'), os.path.join(here, 'orig', 'pv_fp.py')]
meta = dict(id=f'homeshwarrao/{slug}', title=slug, code_file=f'{slug}.py', language='python', kernel_type='script',
            is_private=True, enable_gpu=False, enable_internet=False, dataset_sources=ds,
            competition_sources=['enveda-CASMI26-molecule-id-mass-spectra'], kernel_sources=ks, model_sources=[])
json.dump(meta, open(os.path.join(d, 'kernel-metadata.json'), 'w'), indent=1)
subprocess.run([sys.executable, os.path.join(root, 'scripts', 'engine2', 'pack_kernel.py'), os.path.join(d, 'driver.py'),
                os.path.join(d, f'{slug}.py'), *extra], check=True)
print(d)
