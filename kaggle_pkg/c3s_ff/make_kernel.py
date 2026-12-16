"""python make_kernel.py -> kaggle_pkg/c3s_ff/kernel/ (private Kaggle CPU script kernel casmi26-c3s-ff)."""
import json, os, subprocess, sys
here = os.path.dirname(os.path.abspath(__file__)); root = os.path.abspath(os.path.join(here, '..', '..'))
d = os.path.join(here, 'kernel'); os.makedirs(d, exist_ok=True)
slug = 'casmi26-c3s-ff'
meta = dict(id=f'homeshwarrao/{slug}', title=slug, code_file=f'{slug}.py', language='python', kernel_type='script',
            is_private=True, enable_gpu=False, enable_internet=False,
            dataset_sources=['metric/rdkit-2026-3-3-wheel', 'homeshwarrao/casmi26-holdout', 'homeshwarrao/casmi26-c3s-cands'],
            competition_sources=[], kernel_sources=['homeshwarrao/casmi26-train-fragformer'], model_sources=[])
json.dump(meta, open(os.path.join(d, 'kernel-metadata.json'), 'w'), indent=1)
extra = [os.path.join(root, 'scripts', 'class3', 'c3_ffscore.py'), os.path.join(root, 'scripts', 'features', 'frag.py'),
         os.path.join(root, 'scripts', 'features', 'fragformer_data.py')]
subprocess.run([sys.executable, os.path.join(root, 'scripts', 'engine2', 'pack_kernel.py'), os.path.join(here, 'driver.py'),
                os.path.join(d, f'{slug}.py'), *extra], check=True)
print(d)
