"""Generate kaggle_pkg/recall_diag/casmi26-recall-diag.py (setup preamble copied from the pf2 holdout eval notebook,
plus the list of missed / control molecules from local_diag.csv and the diagnostic loop in diag_body.py)."""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
m = pd.read_csv(ROOT / 'scripts/recall_diag/local_diag.csv')
miss = m[(m.sim_class < 3) & ~m.in_pool].molecule_id.tolist()
f = m[(m.sim_class == 2) & m.in_pool]
samp = pd.concat([f[f.source == s].sample(n, random_state=0)
                  for s, n in [('e180', 40), ('np_ex', 10), ('public', 30)]]).molecule_id.tolist()
print(len(miss), len(samp))
head = (ROOT / 'kaggle_pkg/holdout_eval_pf2/casmi26-holdout-eval-pf2.py').read_text()
pre = head[head.index('import glob'):head.index("run('fp_features'")]
old = ("PARAMS = dict(MODEL_FILE=MODEL_FILE, MODEL_TYPE=MODEL_TYPE, MODEL_WEIGHTS=MODEL_WEIGHTS, MAX_PUBCHEM=MAX_PUBCHEM, "
       "PPM=PPM, PREFILTER=PREFILTER,\n              MAX_WINDOW=MAX_WINDOW, FP_WORKERS=FP_WORKERS, STAGE2_K=STAGE2_K, "
       "STAGE2_VARIANTS=STAGE2_VARIANTS)")
assert old in pre
pre = pre.replace(old, "PARAMS = dict(MODEL_FILE=MODEL_FILE, MODEL_TYPE=MODEL_TYPE, MAX_PUBCHEM=MAX_PUBCHEM, MAX_WINDOW=MAX_WINDOW)")
hdr = f'''# CASMI 2026: why are class-1/2 holdout answers missing from the candidate pool?  Kaggle CPU, internet OFF, private.
# Same inputs and the same first steps (build_library, build_candidates, features) as casmi26-holdout-eval-pf2; then,
# only for the molecules listed below (all {len(miss)} class-1/2 answers missed by that run + {len(samp)} found class-2
# molecules as a control), the full +-20 ppm PubChem window is fingerprinted and every missed answer is attributed to
# exactly one cause (not in PubChem / flagged / mass error / window cap / fp prefilter rank).
MODEL_FILE = 'fpnet2.pt,fpnet2_s1.pt'
MODEL_TYPE = '2,2'
MAX_PUBCHEM = 4000
MAX_WINDOW = 40000
FP_WORKERS = 4
MISSED = {miss!r}
FOUND_SAMPLE = {samp!r}
MISSED_SET = set(MISSED)
'''
body = (ROOT / 'scripts/recall_diag/diag_body.py').read_text()
out = ROOT / 'kaggle_pkg/recall_diag/casmi26-recall-diag.py'
out.parent.mkdir(exist_ok=True)
out.write_text(hdr + pre + body, newline='\n')
print('wrote', out)
