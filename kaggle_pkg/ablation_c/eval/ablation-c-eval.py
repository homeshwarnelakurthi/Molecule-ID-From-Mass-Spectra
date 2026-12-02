# Ablation C evaluation (CPU): does the leak-free retrained scorer kit add to our ranking on our holdout top-300 lists?
# Same metric / bootstrap as ablation A (kaggle_pkg/ablation_a/evaluate.py): MRR@25 within the list, class weights .28/.20/.52,
# ties favourable to truth, subsets renormalised over the classes present, paired class-stratified bootstrap (2000 reps).
import glob, json, os, sys
import numpy as np, pandas as pd
def find(p, must=None):
    h = sorted(glob.glob(f'/kaggle/input/**/{p}', recursive=True), key=len)
    if must: h = [x for x in h if must in x]
    if not h: raise FileNotFoundError(f'{p} {must}')
    return h[0]
OUT = '/kaggle/working'
IN = os.path.dirname(find('s2_oof_scores.parquet', 'ablation-c-input'))
W = {1: .28, 2: .20, 3: .52}
L = []
def say(*a):
    s = ' '.join(str(x) for x in a); print(s, flush=True); L.append(s)
def md(df, ff='.4f'):
    df = df.reset_index()
    rows = ['| ' + ' | '.join(map(str, df.columns)) + ' |', '|' + '|'.join(['---'] * df.shape[1]) + '|']
    for r in df.itertuples(index=False):
        rows.append('| ' + ' | '.join(format(v, ff) if isinstance(v, (float, np.floating)) else str(v) for v in r) + ' |')
    return '\n'.join(rows)

# ---- data ------------------------------------------------------------------------------------------------------------------
A = pd.read_parquet(find('scores_kit16.parquet'))
B = pd.read_parquet(find('scores_kit80.parquet'))
CH = {t: json.load(open(find(f'checks_{t}.json'))) for t in ('kit16', 'kit80')}
S = A.merge(B.drop(columns=['orig_rank', 'is_truth', 'model_score']), on=['molecule_id', 'ik14'], how='inner')
assert len(S) == len(A) == len(B), (len(S), len(A), len(B))
G = pd.read_parquet(f'{IN}/s2_oof_scores.parquet')
G = G.sort_values(['molecule_id', 'model_score'], ascending=[True, False], kind='stable').drop_duplicates(['molecule_id', 'ik14'])
S = S.merge(G[['molecule_id', 'ik14', 'final_score', 'lib_max', 'model_score']].rename(columns={'model_score': 'ms_g'}), on=['molecule_id', 'ik14'], how='left')
say(f'rows {len(S)}; final_score coverage {S.final_score.notna().mean():.5f}; model_score agreement with s2 table {np.nanmax(np.abs(S.ms_g - S.model_score)):.2e}')
MF = pd.read_csv(f'{IN}/mol_fold.csv').set_index('molecule_id')
PM = pd.read_csv(f'{IN}/per_molecule.csv').set_index('molecule_id')
mols = MF.index; cls = MF.sim_class; src = MF.source
KIT = [c for c in S.columns if c.startswith('kit')]
say('kit columns', KIT)
for c in KIT + ['final_score']:
    say(f'  {c}: NaN rows {int(S[c].isna().sum())}')
    mn = S.groupby('molecule_id')[c].transform('min')
    S[c] = S[c].fillna(mn - 1).fillna(-1e6)
def z(c):
    g = S.groupby('molecule_id')[c]
    return (S[c] - g.transform('mean')) / g.transform('std').replace(0, 1).fillna(1)
for c in ['model_score', 'final_score'] + KIT:
    S['z_' + c] = z(c)
for var in ('strict', 'real'):
    for ck in ('final', 'best'):
        S[f'kens_{var}_{ck}'] = (S[f'z_kit16_{var}_{ck}'] + S[f'z_kit80_{var}_{ck}']) / 2
        S[f'z_kens_{var}_{ck}'] = z(f'kens_{var}_{ck}')
PRIMARY = 'kens_strict_final'
S['b'] = S.groupby('molecule_id').final_score.rank(ascending=False, method='first')

# ---- rankings --------------------------------------------------------------------------------------------------------------
R = {}      # name -> (key column, leader column or None)
def add(name, key, leader=None):
    R[name] = (key, leader)
add('ours model_score (first stage)', 'model_score')
add('ours final_score (stage-2 OOF)', 'final_score')
for t in ('kit16', 'kit80'):
    for var in ('strict', 'real'):
        for ck in ('final', 'best'):
            add(f'{t} {var} {ck}', f'{t}_{var}_{ck}')
for var in ('strict', 'real'):
    for ck in ('final', 'best'):
        add(f'kit ens z-mean {var} {ck}', f'kens_{var}_{ck}')
lead_fs = S.loc[S.groupby('molecule_id').final_score.idxmax(), ['molecule_id', 'ik14']].set_index('molecule_id').ik14
for kit, kn in ((PRIMARY, 'ens'), ('kit16_strict_final', 'k16'), ('kit80_strict_final', 'k80'), ('kens_real_final', 'ens-real')):
    for w in (0.25, 0.5, 1.0):
        S[f'f_ms_{kn}_{w}'] = S.z_model_score + w * S['z_' + kit]; add(f'z(ms)+{w}z({kn})', f'f_ms_{kn}_{w}')
        S[f'f_fs_{kn}_{w}'] = S.z_final_score + w * S['z_' + kit]; add(f'z(fs)+{w}z({kn})', f'f_fs_{kn}_{w}')
        add(f'leader-safe fs + {w}z({kn})', f'f_fs_{kn}_{w}', 'fs')
    # public recipe: 1/(3+b) + w/(3+n), w 0.25 for rank 1 and 0.75 for ranks 2-25 (b: pipeline rank, n: kit rank)
    n = S.groupby('molecule_id')[kit].rank(ascending=False, method='first')
    S[f'rrf_top_{kn}'] = 1 / (3 + S.b) + 0.25 / (3 + n); S[f'rrf_mid_{kn}'] = 1 / (3 + S.b) + 0.75 / (3 + n)
    S[f'lead_rrf_{kn}'] = S[f'rrf_top_{kn}']
    add(f'public RRF fs (0.25 top / 0.75 mid) {kn}', f'rrf_mid_{kn}', f'rrf_{kn}')
    S[f'rrfms_mid_{kn}'] = 1 / (3 + S.groupby('molecule_id').model_score.rank(ascending=False, method='first')) + 0.75 / (3 + n)
    add(f'RRF ms + 0.75 {kn} (no leader lock)', f'rrfms_mid_{kn}')
LEAD = {'fs': lead_fs}
for kn in ('ens', 'k16', 'k80', 'ens-real'):
    LEAD[f'rrf_{kn}'] = S.loc[S.groupby('molecule_id')[f'lead_rrf_{kn}'].idxmax(), ['molecule_id', 'ik14']].set_index('molecule_id').ik14

truth = S[S.is_truth].drop_duplicates('molecule_id').set_index('molecule_id')
def rank_of_truth(key, leader):
    sc = S[key].to_numpy(); tsc = truth[key].reindex(S.molecule_id).to_numpy()
    if leader is None:
        better = pd.Series((sc > tsc).astype(np.int32)).groupby(S.molecule_id.to_numpy()).sum()
        return (better + 1).reindex(truth.index)
    ld = LEAD[leader]
    isl = S.ik14.to_numpy() == ld.reindex(S.molecule_id).to_numpy()
    better = pd.Series(((sc > tsc) & ~isl).astype(np.int32)).groupby(S.molecule_id.to_numpy()).sum().reindex(truth.index)
    t_is_lead = truth.ik14 == ld.reindex(truth.index)
    return pd.Series(np.where(t_is_lead, 1, better + 2), index=truth.index)
RK = pd.DataFrame({n: rank_of_truth(k, l).reindex(mols) for n, (k, l) in R.items()})
RR = pd.DataFrame({n: pd.Series(np.where(RK[n] <= 25, 1.0 / RK[n].fillna(1e9), 0.0), index=mols) for n in R})

def wmrr(rr, mask=None, renorm=False):
    m = np.ones(len(rr), bool) if mask is None else np.asarray(mask)
    pc = rr[m].groupby(cls[m]).mean()
    w = {c: W[c] for c in pc.index} if renorm else W
    return sum(pc.get(c, 0.0) * wc for c, wc in w.items()) / (sum(w.values()) if renorm else 1.0)
rng = np.random.default_rng(0)
def boot(a, b, mask=None, n=2000, renorm=False):
    m = np.ones(len(a), bool) if mask is None else np.asarray(mask)
    d = (a - b)[m]; c = cls[m]
    g = {k: d[c == k].to_numpy() for k in W if (c == k).any()}
    w = {k: W[k] for k in g}; tot = sum(w.values()) if renorm else 1.0
    pt = sum(w[k] * g[k].mean() for k in g) / tot
    bs = [sum(w[k] * rng.choice(g[k], len(g[k])).mean() for k in g) / tot for _ in range(n)]
    return pt, *np.percentile(bs, [2.5, 97.5])
SUBS = {'ALL': None, 'np_ex': (src == 'np_ex').to_numpy(), 'e180': (src == 'e180').to_numpy(), 'public': (src == 'public').to_numpy()}
MS, FS = 'ours model_score (first stage)', 'ours final_score (stage-2 OOF)'
H = []
for nme in R:
    row = {'ranking': nme}
    for sn, m in SUBS.items(): row[f'wMRR {sn}'] = wmrr(RR[nme], m, sn != 'ALL')
    for c in (1, 2): row[f'MRR c{c}'] = RR[nme][cls == c].mean()
    for base, bn in ((MS, 'ms'), (FS, 'fs')):
        d, lo, hi = boot(RR[nme], RR[base]); row[f'd vs {bn} [95% CI]'] = f'{d:+.4f} [{lo:+.4f}, {hi:+.4f}]'
    H.append(row)
H = pd.DataFrame(H).set_index('ranking')
BT = []
for nme in R:
    if nme in (FS,): continue
    row = {'ranking': nme}
    for sn, m in SUBS.items():
        d, lo, hi = boot(RR[nme], RR[FS], m, renorm=sn != 'ALL'); row[f'vs fs {sn}'] = f'{d:+.4f} [{lo:+.4f}, {hi:+.4f}]'
    BT.append(row)
BT = pd.DataFrame(BT).set_index('ranking')
CS = pd.DataFrame({n: {f'c{c}/{s}': RR[n][(cls == c) & (src == s)].mean() for c in (1, 2) for s in ('public', 'e180', 'np_ex')
                       if ((cls == c) & (src == s)).any()} for n in R}).T
inl = RK[MS].notna()
REC = pd.DataFrame({n: {f'c{c} top{t}|in-list': (RK[n][inl & (cls == c)] <= t).mean() for c in (1, 2) for t in (1, 5, 25)}
                    | {'mean truth rank c1+2 in-list': RK[n][inl & cls.isin([1, 2])].mean()} for n in R}).T
# rank-1 changes of leader-safe vs final_score: should be zero by construction
ref = {'full shipped pipeline (stage 2, full list) wMRR': wmrr(PM.rr.reindex(mols)),
       'molecules with truth in list': f'{int(inl.sum())}/{len(mols)}'}
CHK = {}
for t, c in CH.items():
    for v in ('strict', 'real'):
        k = c.get(f'variant_{v}', {})
        if not isinstance(k, dict):
            CHK[f'{t} {v}'] = {'status': str(k)}; continue
        CHK[f'{t} {v}'] = {kk: (vv if not isinstance(vv, dict) else json.dumps(vv)) for kk, vv in k.items() if kk.startswith(('overlap', 'rows_', 'smiles_', 'prepared', 'kit_val', 'external'))} | \
            {'kit diag MRR@25 (kit val)': k.get('train_result', {}).get('best_diagnostic_mrr25'), 'best epoch': k.get('train_result', {}).get('best_epoch'),
             'completed epochs': k.get('train_result', {}).get('completed_epochs'), 'refit epochs': k.get('train_result', {}).get('refit', {}).get('completed_epochs'),
             'time budget hit': k.get('train_result', {}).get('time_budget_exhausted')}
    CHK[f'{t} misc'] = {kk: c.get(kk) for kk in ('holdout_kitkey_equals_ik14', 'class1_ik14_in_exclude_ik14_full', 'cand_kitkey_equals_ik14', 'cand_fp_failed_rows',
                                                  'spectra_scored', 'spectra_skipped', 'seconds')}
out = ['# Ablation C evaluation tables', '', f'Primary kit score: `{PRIMARY}` (z-mean of kit16 + kit80, strict exclusion, full-refit checkpoints).', '',
       '## Headline (wMRR within top-300 lists; subsets renormalised)', md(H),
       '\n## Bootstrap vs final_score by source', md(BT), '\n## MRR@25 by class x source', md(CS),
       '\n## Recall conditional on truth in list', md(REC, '.3f'), '\n## Reference', md(pd.Series(ref).to_frame('value')),
       '\n## Leak and training checks (from the training kernels)', '```', json.dumps(CHK, indent=1, default=str), '```', '\n## Log', '```'] + L + ['```']
open(f'{OUT}/eval_tables.md', 'w').write('\n'.join(out))
RR.assign(sim_class=cls, source=src).to_csv(f'{OUT}/rr_per_molecule.csv'); RK.to_csv(f'{OUT}/truth_rank_per_molecule.csv')
print('\n'.join(out))
