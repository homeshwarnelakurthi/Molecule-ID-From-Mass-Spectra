import json, sys, pathlib
for d in sorted(pathlib.Path(sys.argv[1]).iterdir()):
    if not d.is_dir(): continue
    meta = json.load(open(d/'kernel-metadata.json', encoding='utf-8'))
    out = [f"# {meta.get('title')}  ({meta.get('id')})\n", f"datasets: {meta.get('dataset_sources')}\nkernels: {meta.get('kernel_sources')}\nmodels: {meta.get('model_sources')}\ngpu: {meta.get('enable_gpu')} internet: {meta.get('enable_internet')}\n"]
    for nb in d.glob('*.ipynb'):
        j = json.load(open(nb, encoding='utf-8'))
        for c in j['cells']:
            src = ''.join(c['source']) if isinstance(c['source'], list) else c['source']
            out.append(f"\n## [{c['cell_type']}]\n{src}\n")
            if c['cell_type']=='code':
                for o in c.get('outputs', []):
                    t = o.get('text') or (o.get('data') or {}).get('text/plain')
                    if t:
                        t = ''.join(t) if isinstance(t, list) else t
                        out.append('#OUT> ' + t[:1500].replace('\n', '\n#OUT> ') + '\n')
    for py in d.glob('*.py'):
        out.append(py.read_text(encoding='utf-8', errors='replace'))
    (d.parent / (d.name + '.txt')).write_text(''.join(out), encoding='utf-8')
