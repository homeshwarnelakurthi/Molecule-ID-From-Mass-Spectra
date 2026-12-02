"""Local evaluation of ablation A.  python -I kaggle_pkg/ablation_a/evaluate.py [scores.parquet]
Rankings are within the top-300 first-stage list of every molecule (class-3 molecules have no answer in the list by
construction, the answer is also missing for any class whose truth fell outside the list)."""
import sys
from pathlib import Path
import numpy as np, pandas as pd
sys.stdout.reconfigure(encoding='utf8')
ROOT = Path(__file__).resolve().parents[2]
SC = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / 'kaggle_pkg/out_ablation_a/ablation_a_scores.parquet'
RES = ROOT / 'kaggle_pkg/ablation_a/results'; RES.mkdir(exist_ok=True)
W = {1: .28, 2: .20, 3: .52}

def _fmt(v, ff):
    return format(v, ff) if isinstance(v, (float, np.floating)) else str(v)
def _to_md(self, floatfmt='.4f'):
    df = self.reset_index() if not isinstance(self.index, pd.RangeIndex) else self
    cols = [str(c) for c in df.columns]
    rows = ['| ' + ' | '.join(cols) + ' |', '|' + '|'.join(['---'] * len(cols)) + '|']
    for r in df.itertuples(index=False):
        rows.append('| ' + ' | '.join(_fmt(v, floatfmt) for v in r) + ' |')
    return chr(10).join(rows)
pd.DataFrame.to_markdown = _to_md
S = pd.read_parquet(SC)
MF = pd.read_csv(ROOT / 'kaggle_pkg/ablation_a/upload/mol_fold.csv').set_index('molecule_id')
PM = pd.read_csv(ROOT / 'kaggle_pkg/out_holdout_eval_pf2/per_molecule.csv').set_index('molecule_id')
mols = MF.index
if 'in_np_group' not in MF:      # identity group contains one of the NP-example structures -> excluded from ALL five models
    _sp = pd.read_parquet(ROOT / 'research/public_nb/dl/fsf/split.parquet')
    _sf = pd.read_parquet(ROOT / 'research/public_nb/dl/folds/spectra_folds.parquet', columns=['inchikey14', 'identity_group']).drop_duplicates('inchikey14').set_index('inchikey14')
    MF['in_np_group'] = MF.identity_group.isin(set(_sf.identity_group.reindex(_sp.inchikey14[_sp.fold == 'np'])))

def z(c):   # z-score within molecule
    g = S.groupby('molecule_id')[c]
    return (S[c] - g.transform('mean')) / g.transform('std').replace(0, 1).fillna(1)
S['z_fpll'] = z('fp_ll'); S['z_ms'] = z('model_score'); S['z_dot'] = z('dot_mode_fix')
S['fuse_dot_fpll'] = S.z_dot + S.z_fpll
S['fuse_dot_ms'] = S.z_dot + S.z_ms
S['fuse_dot_ms_w2'] = 2 * S.z_dot + S.z_ms
S['z_ens'] = z('dot_ens5'); S['fuse_ens_fpll'] = S.z_ens + S.z_fpll
S['rankfuse_dot_ms'] = 1 / (3 + S.groupby('molecule_id').dot_mode_fix.rank(ascending=False)) + 1 / (3 + S.groupby('molecule_id').model_score.rank(ascending=False))

SCORES = {'ours fp_ll': 'fp_ll', 'ours model_score (LambdaRank)': 'model_score', 'ours fp_cos': 'fp_cos',
          'theirs f.z [primary: mode-merged, fold model k]': 'dot_mode_fix', 'theirs f.z single-spectrum mean': 'dot_single_fix',
          'theirs f.z merged by (mode,adduct)': 'dot_madd_fix', 'theirs f.z mode-merged, electron offset kept': 'dot_mode_asis',
          'theirs sigmoid log-lik (== f.z + const)': 'll_mode_fix', 'theirs cosine(bits, sigmoid(z))': 'cosp_mode_fix',
          'theirs soft Tanimoto(bits, sigmoid(z))': 'tanp_mode_fix',
          'fusion z(f.z)+z(fp_ll)': 'fuse_dot_fpll', 'fusion z(f.z)+z(model_score)': 'fuse_dot_ms',
          'fusion 2z(f.z)+z(model_score)': 'fuse_dot_ms_w2', 'rank-fusion 1/(3+r) f.z + model_score': 'rankfuse_dot_ms',
          'theirs 5-model mean f.z [LEAKY except NP-excluded]': 'dot_ens5',
          'fusion z(ens5)+z(fp_ll) [LEAKY except NP-excluded]': 'fuse_ens_fpll'}
for k in range(5): SCORES[f'theirs f.z model {k} only [diagnostic]'] = f'dot_m{k}'

truth = S[S.is_truth].set_index('molecule_id')
def ranks(col):
    sc = S[col].to_numpy()
    tsc = truth[col].reindex(S.molecule_id).to_numpy()
    better = pd.Series((sc > tsc).astype(np.int32)).groupby(S.molecule_id.to_numpy()).sum()
    return (better + 1).reindex(truth.index)     # rank of the truth among the molecule's candidates (ties favour truth like the reference eval)

R = {}; RR = {}
for name, col in SCORES.items():
    r = ranks(col).reindex(mols)
    R[name] = r
    RR[name] = pd.Series(np.where(r <= 25, 1.0 / r.fillna(1e9), 0.0), index=mols)
RR = pd.DataFrame(RR); R = pd.DataFrame(R)
cls = MF.sim_class; src = MF.source

def wmrr(rr, mask=None, renorm=False):
    m = np.ones(len(rr), bool) if mask is None else np.asarray(mask)
    pc = rr[m].groupby(cls[m]).mean()
    w = {c: W[c] for c in pc.index} if renorm else W
    tot = sum(w.values())
    return sum(pc.get(c, 0.0) * wc for c, wc in w.items()) / (tot if renorm else 1.0)

rng = np.random.default_rng(0)
def boot_delta(a, b, mask=None, n=2000, renorm=False):
    """paired class-stratified bootstrap of wMRR(a)-wMRR(b); returns (delta, lo, hi)."""
    m = np.ones(len(a), bool) if mask is None else np.asarray(mask)
    d = (a - b)[m]; c = cls[m]
    groups = {k: d[c == k].to_numpy() for k in W if (c == k).any()}
    w = {k: W[k] for k in groups}; tot = sum(w.values()) if renorm else 1.0
    pt = sum(w[k] * groups[k].mean() for k in groups) / tot
    bs = [sum(w[k] * rng.choice(groups[k], len(groups[k])).mean() for k in groups) / tot for _ in range(n)]
    return pt, *np.percentile(bs, [2.5, 97.5])

SUBS = {'ALL': None, 'np_ex': src == 'np_ex', 'e180': src == 'e180', 'public': src == 'public'}
out = []
out.append('# per-molecule table written to results/rr_per_molecule.csv\n')
lines = []
def tab(title, df):
    lines.append(f'\n### {title}\n'); lines.append(df.to_markdown(floatfmt='.4f') if hasattr(df, 'to_markdown') else df.to_string())

# headline table
head = []
for name in SCORES:
    row = {'score': name}
    for sn, m in SUBS.items():
        row[f'wMRR {sn}'] = wmrr(RR[name], m, renorm=(sn != 'ALL'))
    for c in (1, 2, 3):
        row[f'MRR c{c}'] = RR[name][cls == c].mean()
    d, lo, hi = boot_delta(RR[name], RR['ours fp_ll'])
    row['d vs fp_ll'] = d; row['CI lo'] = lo; row['CI hi'] = hi
    head.append(row)
H = pd.DataFrame(head).set_index('score')
# per class x source
cs = {}
for name in SCORES:
    cs[name] = {f'c{c}/{s}': RR[name][(cls == c) & (src == s)].mean() for c in (1, 2, 3) for s in ('public', 'e180', 'np_ex') if ((cls == c) & (src == s)).any()}
CS = pd.DataFrame(cs).T
# bootstrap vs fp_ll per subset
bt = []
for name in SCORES:
    if name == 'ours fp_ll': continue
    row = {'score': name}
    for sn, m in SUBS.items():
        d, lo, hi = boot_delta(RR[name], RR['ours fp_ll'], m, renorm=(sn != 'ALL'))
        row[sn] = f'{d:+.4f} [{lo:+.4f},{hi:+.4f}]'
    bt.append(row)
BT = pd.DataFrame(bt).set_index('score')
bt2 = []
for name in SCORES:
    if name == 'ours model_score (LambdaRank)': continue
    row = {'score': name}
    for sn, m in SUBS.items():
        d, lo, hi = boot_delta(RR[name], RR['ours model_score (LambdaRank)'], m, renorm=(sn != 'ALL'))
        row[sn] = f'{d:+.4f} [{lo:+.4f},{hi:+.4f}]'
    bt2.append(row)
BT2 = pd.DataFrame(bt2).set_index('score')
# recall within the top-300 list
rec = []
for name in SCORES:
    r = R[name]
    row = {'score': name}
    for c in (1, 2, 3):
        mk = (cls == c)
        for t in (1, 5, 25):
            row[f'c{c} top{t}'] = ((r <= t) & mk).sum() / mk.sum()
    row['in-list n/N'] = f'{int(r.notna().sum())}/{len(r)}'
    rec.append(row)
REC = pd.DataFrame(rec).set_index('score')
inlist = R['ours fp_ll'].notna()
cond = {}
for name in SCORES:
    r = R[name]
    cond[name] = {f'c{c} top{t}|in-list': (r[inlist & (cls == c)] <= t).mean() for c in (1, 2) for t in (1, 5, 25)} | \
                 {'mean rr | in-list c1+2': RR[name][inlist & cls.isin([1, 2])].mean()}
COND = pd.DataFrame(cond).T
# fold breakdown (primary vs ours)
FO = pd.DataFrame({f: {'theirs f.z': wmrr(RR['theirs f.z [primary: mode-merged, fold model k]'], (MF.fold_identity == f).to_numpy()),
                       'ours fp_ll': wmrr(RR['ours fp_ll'], (MF.fold_identity == f).to_numpy()),
                       'ours model_score': wmrr(RR['ours model_score (LambdaRank)'], (MF.fold_identity == f).to_numpy())} for f in range(5)}).T
# NP-excluded subset (all five models unseen): ensemble comparison
npm = (MF.in_np_group).to_numpy()
ens = {}
for name in ('ours fp_ll', 'ours model_score (LambdaRank)', 'theirs f.z [primary: mode-merged, fold model k]', 'theirs 5-model mean f.z [LEAKY except NP-excluded]',
             'fusion z(f.z)+z(fp_ll)', 'fusion z(ens5)+z(fp_ll) [LEAKY except NP-excluded]'):
    ens[name] = {f'wMRR NP-groups (n={npm.sum()})': wmrr(RR[name], npm, True),
                 'c1': RR[name][npm & (cls == 1)].mean(), 'c2': RR[name][npm & (cls == 2)].mean(), 'c3': RR[name][npm & (cls == 3)].mean()}
ENS = pd.DataFrame(ens).T
# candidate-set bias diagnostics
orig = S[S.is_truth].set_index('molecule_id').orig_rank.reindex(mols)
th = R['theirs f.z [primary: mode-merged, fold model k]']; fl = R['ours fp_ll']
bias = {
    'molecules with truth in top-300 (all classes)': f'{int(inlist.sum())}/{len(mols)}',
    'class1 in-list': f"{int(inlist[cls == 1].sum())}/{int((cls == 1).sum())}", 'class2 in-list': f"{int(inlist[cls == 2].sum())}/{int((cls == 2).sum())}",
    'class3 in-list': f"{int(inlist[cls == 3].sum())}/{int((cls == 3).sum())}",
    'median first-stage orig_rank of truth (c1/c2 in-list)': float(orig[inlist & cls.isin([1, 2])].median()),
    'share of in-list c1/c2 truths at orig_rank>100': float((orig[inlist & cls.isin([1, 2])] > 100).mean()),
    'theirs f.z top-25 among those with orig_rank>100': float((th[inlist & cls.isin([1, 2]) & (orig > 100)] <= 25).mean()),
    'ours fp_ll top-25 among those with orig_rank>100': float((fl[inlist & cls.isin([1, 2]) & (orig > 100)] <= 25).mean()),
    'mean rank of truth in list, ours fp_ll (c1/c2 in-list)': float(fl[inlist & cls.isin([1, 2])].mean()),
    'mean rank of truth in list, theirs f.z': float(th[inlist & cls.isin([1, 2])].mean()),
    'mean rank of truth in list, ours model_score': float(R['ours model_score (LambdaRank)'][inlist & cls.isin([1, 2])].mean()),
}
BIAS = pd.Series(bias)
# reference: full pipeline (stage 2 etc.) per-molecule rr
ref = {'full shipped pipeline (stage-2) wMRR': wmrr(PM.rr.reindex(mols))}
for sn, m in SUBS.items():
    if m is not None: ref[f'full pipeline wMRR {sn} (renorm)'] = wmrr(PM.rr.reindex(mols), m, True)
REF = pd.Series(ref)
RR.assign(sim_class=cls, source=src, fold=MF.fold_identity, in_np_group=MF.in_np_group, orig_rank_truth=orig, full_pipeline_rr=PM.rr.reindex(mols)).to_csv(RES / 'rr_per_molecule.csv')
R.to_csv(RES / 'truth_rank_per_molecule.csv')
md = ['## Headline (wMRR = 0.28/0.20/0.52 class-weighted MRR@25 over the top-300 list; subsets renormalised over the classes present)', H.to_markdown(floatfmt='.4f'),
      '\n## Paired class-stratified bootstrap (2000 reps) of wMRR difference vs ours fp_ll [95% CI]', BT.to_markdown(),
      '\n## Paired bootstrap of wMRR difference vs ours model_score (first-stage LambdaRank) [95% CI]', BT2.to_markdown(),
      '\n## MRR@25 by class x source', CS.to_markdown(floatfmt='.4f'),
      '\n## Recall of truth at 1/5/25 (denominator = all molecules of the class; class 3 has no answer in the list by construction)', REC.to_markdown(floatfmt='.3f'),
      '\n## Recall at 1/5/25 conditional on the truth being in the top-300 list (class 1 and 2)', COND.to_markdown(floatfmt='.3f'),
      '\n## Per identity fold (wMRR)', FO.to_markdown(floatfmt='.4f'),
      '\n## NP-excluded molecules (unseen by all five models): ensemble comparison', ENS.to_markdown(floatfmt='.4f'),
      '\n## Candidate-set diagnostics', BIAS.to_frame('value').to_markdown(), '\n## Reference', REF.to_frame('value').to_markdown(floatfmt='.4f')]
(RES / 'eval_tables.md').write_text('\n'.join(md), encoding='utf8')
print('\n'.join(md))
