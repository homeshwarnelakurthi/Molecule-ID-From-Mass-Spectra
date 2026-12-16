"""Build kaggle_pkg/exp356_own/casmi26-exp356-own.ipynb from exp356_clean (read-only source).

One edit (marked `# OWN:`): frozen cell 37's engine FP bank loads our full-data FPNet (kernel
homeshwarrao/casmi26-train-fpnet-bank-full, built by kaggle_pkg/train_bank_full) instead of falling back to
fpnet_0. Same model class and fingerprint space as the engine expects, so it is a drop-in checkpoint.
COMMIT_MODE is 'fast'.
Usage: python build_own.py [source.ipynb] [kernel-id]
"""
import base64, hashlib, json, os, re, sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))
SRC = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, 'kaggle_pkg', 'exp356_clean', 'casmi26-exp356-clean.ipynb')
KID = sys.argv[2] if len(sys.argv) > 2 else 'homeshwarrao/casmi26-exp356-own'
SRC_META = os.path.join(os.path.dirname(SRC), 'kernel-metadata.json')
NAME = KID.split('/')[1]
TRAIN_KERNEL = 'homeshwarrao/casmi26-train-fpnet-bank-full'
OLD = "_FULL = glob.glob('/kaggle/input/**/casmi26-fpnet-full1/**/fpnet_full1.pt', recursive=True)   # v4m"
NEW = ("_FULL = glob.glob('/kaggle/input/**/casmi26-train-fpnet-bank-full/**/fpnet_bank_full.pt', recursive=True)"
       "   # OWN: our full-data FPNet (kaggle_pkg/train_bank_full)\n"
       "assert _FULL, 'OWN: fpnet_bank_full.pt not attached'")


def src_of(c):
    return ''.join(c['source']) if isinstance(c['source'], list) else c['source']


nb = json.load(open(SRC, encoding='utf-8'))
oi = next(i for i, c in enumerate(nb['cells']) if 'FROZEN_B64 = ' in src_of(c))
outer = src_of(nb['cells'][oi])
m = re.search(r"FROZEN_B64 = '([A-Za-z0-9+/=]+)'", outer)
raw = base64.b64decode(m.group(1))
old_sha = hashlib.sha256(raw).hexdigest()
assert old_sha in outer, 'source SHA pin not found'
fz = json.loads(raw)
c37 = src_of(fz['cells'][37])
assert c37.count(OLD) == 1, 'engine FP bank line not found in frozen cell 37'
fz['cells'][37]['source'] = c37.replace(OLD, NEW)
new_raw = json.dumps(fz).encode()
new_sha = hashlib.sha256(new_raw).hexdigest()
outer = outer.replace(m.group(1), base64.b64encode(new_raw).decode())
outer = re.sub(r"FROZEN_SHA256 = '" + old_sha + r"'[^\n]*",
               f"FROZEN_SHA256 = '{new_sha}'   # OWN: re-pinned after the OWN edit of frozen cell 37 (source pin {old_sha[:12]})",
               outer)
assert new_sha in outer
nb['cells'][oi]['source'] = outer
nb['cells'][0]['source'] = ('# # OWN variant (private): engine FP bank = our full-data FPNet; edit marked `# OWN:`\n'
                            + src_of(nb['cells'][0]))
n_fast = 0
for c in nb['cells']:
    s = src_of(c)
    if "COMMIT_MODE = 'smoke'" in s:
        c['source'] = s.replace("COMMIT_MODE = 'smoke'        #", "COMMIT_MODE = 'fast'         #"); n_fast += 1
json.dump(nb, open(os.path.join(HERE, f'{NAME}.ipynb'), 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
meta = json.load(open(SRC_META))
meta.update(id=KID, title=NAME, code_file=f'{NAME}.ipynb', is_private=True)
if os.environ.get('OWN_FROM_DATASET'):   # model trained on Colab and uploaded as a private dataset of the same slug
    meta['dataset_sources'] = list(meta.get('dataset_sources', [])) + [TRAIN_KERNEL]
else:
    meta['kernel_sources'] = list(meta.get('kernel_sources', [])) + [TRAIN_KERNEL]
json.dump(meta, open(os.path.join(HERE, 'kernel-metadata.json'), 'w'), indent=1)
print('frozen sha', old_sha[:12], '->', new_sha[:12], '| COMMIT_MODE fast edits', n_fast, '|', KID)
