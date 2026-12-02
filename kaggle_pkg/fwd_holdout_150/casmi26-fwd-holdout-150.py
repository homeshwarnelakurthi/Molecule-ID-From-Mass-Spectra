# CASMI 2026: ICEBERG (MassSpecGym msg_all) forward-model features for the honest holdout. Kaggle GPU T4, internet OFF.
# Team homi. Inputs:
#   homeshwarrao/casmi26-fwd-models      runner (fwd_predict.py, shims, vendored ms-pred, official ckpts, wheels),
#                                        scripts/fwd_features.py, msg_ik14.txt
#   homeshwarrao/casmi26-baseline-artifacts  our pipeline code (features.py / common.py for query preprocessing)
#   homeshwarrao/casmi26-holdout         holdout test.parquet (query spectra), solution_meta.csv
#   kernel homeshwarrao/casmi26-holdout-eval-pf2   feats_holdout_pc_fp_oof.parquet (first-stage OOF scores)
#   kernel homeshwarrao/casmi26-data-build         rebuilt COCONUT / LOTUS / PubChem tables (ik14 -> SMILES)
#   competition data                     train.parquet (ik14 -> SMILES for train-tier candidates)
# Output (/kaggle/working): fwd_holdout_top150.parquet (+ .json summary), fwd_holdout_top150_pairs.parquet,
#   fwd_holdout_msg_flags.csv (holdout answers / candidates that are MassSpecGym structures), fwd_work/ (raw
#   predictions, resumable), runtime.json.
# ---- parameters ------------------------------------------------------------------------------------------------
TOPK = 150
BUDGET_SEC = 10 * 3600      # prediction budget (GPU session limit 12 h)
BS = 64
CHUNK = 4000
MAX_MOLS = 0                # debug: >0 -> first N molecules only
RUN_GLACIER = True          # second pass with the MassSpecGym GLACIER checkpoint ([M+H]+ and proxies only)
GL_BUDGET_SEC = 4 * 3600
# ----------------------------------------------------------------------------------------------------------------
import glob
import json
import os
import shutil
import subprocess
import sys
import time

T0 = time.time()
OUT = '/kaggle/working'


def log(msg):
    print(f'[{time.time() - T0:7.0f}s] {msg}', flush=True)


def find(pattern):
    hits = sorted(glob.glob(f'/kaggle/input/**/{pattern}', recursive=True), key=len)
    if not hits:
        raise FileNotFoundError(pattern)
    return hits[0]


FWD = os.path.dirname(find('fwd_predict.py'))
log(f'fwd package {FWD}: {sorted(os.listdir(FWD))}; wheels {sorted(os.listdir(FWD + "/wheels"))}')
PROJ = '/kaggle/temp/proj' if os.path.isdir('/kaggle/temp') else '/tmp/proj'
os.makedirs(f'{PROJ}/scripts/baseline', exist_ok=True)
os.makedirs(f'{PROJ}/data', exist_ok=True)
code = os.path.dirname(find('code/features.py'))
for f in glob.glob(f'{code}/*.py'):
    shutil.copy(f, f'{PROJ}/scripts/baseline/')
shutil.copy(f'{FWD}/scripts/fwd_features.py', f'{PROJ}/scripts/baseline/')
env = {**os.environ, 'CASMI_ROOT': PROJ, 'PYTHONUNBUFFERED': '1'}

feats = find('feats_holdout_pc_fp_oof.parquet')
queries = find('casmi26-holdout/test.parquet') if glob.glob('/kaggle/input/**/casmi26-holdout/test.parquet', recursive=True) \
    else find('test.parquet')
sol = find('solution_meta.csv')
src = [find('train.parquet'), find('coconut/coconut.parquet'), find('lotus/lotus.parquet'),
       os.path.dirname(find('pubchem_full/index.json'))]
log(f'feats {feats}\nqueries {queries}\nsmiles sources {src}')

cmd = [sys.executable, f'{PROJ}/scripts/baseline/fwd_features.py', '--feats', feats, '--queries', queries, '--holdout',
       '--smiles-src', *src, '--fwd-pkg', FWD, '--site', '/kaggle/temp/fwd_site' if os.path.isdir('/kaggle/temp') else '/tmp/fwd_site',
       '--work', f'{OUT}/fwd_work', '--out', f'{OUT}/fwd_holdout_top150.parquet', '--topk', str(TOPK),
       '--budget', str(BUDGET_SEC), '--bs', str(BS), '--chunk', str(CHUNK), '--device', 'cuda', '--save-pairs']
if MAX_MOLS:
    cmd += ['--max-mols', str(MAX_MOLS)]
log(' '.join(cmd))
r = subprocess.run(cmd, env=env)
log(f'fwd_features exit {r.returncode}')
TIMES = {'iceberg_sec': round(time.time() - T0, 1)}
if RUN_GLACIER:
    t = time.time()
    gb = max(600, min(GL_BUDGET_SEC, 11.3 * 3600 - (time.time() - T0)))
    gcmd = [c for c in cmd]
    gcmd[gcmd.index('--work') + 1] = f'{OUT}/fwd_work_gl'
    gcmd[gcmd.index('--out') + 1] = f'{OUT}/fwd_gl_holdout_top150.parquet'
    gcmd[gcmd.index('--budget') + 1] = str(gb)
    gcmd += ['--model', 'glacier']
    log(' '.join(gcmd))
    rg = subprocess.run(gcmd, env=env)
    log(f'GLACIER fwd_features exit {rg.returncode}')
    TIMES['glacier_sec'] = round(time.time() - t, 1)

# ---- MassSpecGym membership flags (msg_all was trained on all of MSG -> memorisation risk) ----------------------
import pandas as pd  # noqa: E402
msg = set(open(f'{FWD}/msg_ik14.txt').read().split())
s = pd.read_csv(sol)
s['answer_in_msg'] = s.ik14.isin(msg)
out = pd.read_parquet(f'{OUT}/fwd_holdout_top150.parquet')
out['cand_in_msg'] = out.ik14.isin(msg)
out.to_parquet(f'{OUT}/fwd_holdout_top150.parquet', index=False)
cov = out.groupby('molecule_id').fwd_n_cov.max().gt(0)
s['fwd_covered'] = s.molecule_id.map(cov).fillna(False).astype(bool)
ans = out.merge(s[['molecule_id', 'ik14']], on=['molecule_id', 'ik14'])
s['answer_in_top150'] = s.molecule_id.isin(ans.molecule_id)
s['answer_fwd_rk'] = s.molecule_id.map(ans.set_index('molecule_id').fwd_cos_rk)
keep = [c for c in ['molecule_id', 'ik14', 'sim_class', 'source', 'split', 'fold', 'in_msg', 'msg_clean_proxy',
                    'answer_in_msg', 'fwd_covered', 'answer_in_top150', 'answer_fwd_rk'] if c in s]
s[keep].to_csv(f'{OUT}/fwd_holdout_msg_flags.csv', index=False)
summ = json.load(open(f'{OUT}/fwd_holdout_top150.json'))
summ['msg_structures'] = len(msg)
summ['answers_in_msg'] = int(s.answer_in_msg.sum())
summ['answers_in_msg_by_class'] = s.groupby('sim_class').answer_in_msg.sum().astype(int).to_dict() if 'sim_class' in s else None
summ['candidates_in_msg_share'] = round(float(out.cand_in_msg.mean()), 4)
a = s[s.answer_in_top150 & s.fwd_covered]
summ['answer_fwd_top1'] = {'all': round(float((a.answer_fwd_rk == 1).mean()), 4) if len(a) else None,
                           'answer_in_msg': round(float((a[a.answer_in_msg].answer_fwd_rk == 1).mean()), 4) if a.answer_in_msg.any() else None,
                           'answer_not_in_msg': round(float((a[~a.answer_in_msg].answer_fwd_rk == 1).mean()), 4) if (~a.answer_in_msg).any() else None,
                           'n': int(len(a))}
summ['wall_sec'] = round(time.time() - T0, 1)
summ['stage_sec'] = TIMES
gl_json = f'{OUT}/fwd_gl_holdout_top150.json'
if os.path.exists(gl_json):
    summ['glacier'] = json.load(open(gl_json))
    g = pd.read_parquet(f'{OUT}/fwd_gl_holdout_top150.parquet')
    ga = g.merge(s[['molecule_id', 'ik14']], on=['molecule_id', 'ik14'])
    ga = ga[ga.fwd_gl_n_cov > 0].merge(s[['molecule_id', 'answer_in_msg']], on='molecule_id')
    summ['glacier']['answer_top1'] = {'all': round(float((ga.fwd_gl_cos_rk == 1).mean()), 4) if len(ga) else None,
                                      'answer_not_in_msg': round(float((ga[~ga.answer_in_msg].fwd_gl_cos_rk == 1).mean()), 4) if (~ga.answer_in_msg).any() else None,
                                      'n': int(len(ga))}
json.dump(summ, open(f'{OUT}/runtime.json', 'w'), indent=1)
log(json.dumps(summ, indent=1))
