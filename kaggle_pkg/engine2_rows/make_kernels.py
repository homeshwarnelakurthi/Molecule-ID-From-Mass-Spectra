"""Generate one Kaggle kernel folder per shard: python make_kernels.py TAG NSHARDS NQ BATCH HOURS [shards...]"""
import json, os, subprocess, sys
here = os.path.dirname(os.path.abspath(__file__)); root = os.path.abspath(os.path.join(here, '..', '..'))
tag, ns, nq, batch, hours = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), float(sys.argv[5])
shards = [int(x) for x in sys.argv[6:]] or list(range(ns))
for s in shards:
    d = os.path.join(here, f'{tag}_s{s}'); os.makedirs(d, exist_ok=True)
    src = open(os.path.join(here, 'driver_template.py')).read()
    for k, v in (('__SHARD__', s), ('__NSHARDS__', ns), ('__NQ__', nq), ('__BATCH__', batch), ('__HOURS__', hours), ('__TAG__', tag)):
        src = src.replace(k, str(v))
    open(os.path.join(d, 'driver.py'), 'w', newline='\n').write(src)
    slug = f'casmi26-engine2-rows-{tag}-s{s}'
    meta = dict(id=f'homeshwarrao/{slug}', title=slug, code_file=f'{slug}.py', language='python', kernel_type='script',
                is_private=True, enable_gpu=False, enable_internet=False,
                dataset_sources=['metric/rdkit-2026-3-3-wheel', 'homeshwarrao/casmi26-baseline-artifacts', 'homeshwarrao/casmi26-holdout'],
                competition_sources=['enveda-CASMI26-molecule-id-mass-spectra'],
                kernel_sources=['homeshwarrao/casmi26-engine2-pool'], model_sources=[])
    json.dump(meta, open(os.path.join(d, 'kernel-metadata.json'), 'w'), indent=1)
    subprocess.run([sys.executable, os.path.join(root, 'scripts', 'engine2', 'pack_kernel.py'), os.path.join(d, 'driver.py'),
                    os.path.join(d, f'{slug}.py')], check=True)
    print(d)
