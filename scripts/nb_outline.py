import json, glob, sys
sys.stdout.reconfigure(encoding='utf-8')
d = sys.argv[1]; maxmd = int(sys.argv[2]) if len(sys.argv) > 2 else 6000
nb = glob.glob(d + '/*.ipynb')[0]; j = json.load(open(nb, encoding='utf-8'))
for c in j['cells']:
    s = ''.join(c['source'])
    if c['cell_type'] == 'markdown': print('[MD]', s[:maxmd])
    else:
        lines = [l for l in s.splitlines() if l.strip().startswith(('#', 'def ', 'class ')) or 'kaggle/input' in l]
        print('[CODE %d lines]' % len(s.splitlines()), '\n   '.join(lines[:40])[:2500])
