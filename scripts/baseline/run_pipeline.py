"""End-to-end inference on a query file (real test.parquet) -> submission.csv.

Assumes data/work/<tag>/ holds: lib_meta.parquet, lib_spec.npz, structs.parquet, cands.parquet, cand_fp.npy,
fpnet.pt, ranker.txt and either data/work/pubchem_ext.parquet (--pubchem-src ext; build_pubchem_ext.py) or
data/external_rebuilt/pubchem_full/ (--pubchem-src full; scripts/data/build_candidate_dbs.py pubchem_full).

python -I scripts/baseline/run_pipeline.py --tag full --queries data/test.parquet --ranker-tag holdout --out submission.csv
"""
import argparse
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from common import WORK  # noqa: E402
from rank import write_submission  # noqa: E402
import rank  # noqa: E402
from ranker import predict  # noqa: E402


def run(*args):
    print('>>', ' '.join(args), flush=True)
    subprocess.run([sys.executable, '-I', *args], check=True)


def run_stage2(F, a):
    """Re-rank the top-K with the stage-2 model; returns the final sort key (falls back to model_score on error)."""
    import time
    import traceback
    import stage2
    t0 = time.time()
    mp = Path(a.stage2) if Path(a.stage2).exists() else WORK / a.ranker_tag / a.stage2
    try:
        Q = pd.read_parquet(a.queries)
        G = stage2.predict(F, Q, mp, k=a.stage2_k, holdout_fix=a.stage2_holdout_fix, workers=a.stage2_workers,
                           tag=a.tag, fwd=run_fwd(F, a) if a.fwd_pkg else None, pop=a.pop_table)
        assert len(G) == len(F) and G.final_score.notna().all()
        print(f'stage 2 done in {time.time() - t0:.0f}s', flush=True)
        return G.final_score.to_numpy()
    except Exception:
        if a.stage2_strict:
            raise
        traceback.print_exc()
        print('WARNING: stage 2 failed -> first-stage order is used', flush=True)
        return F.model_score


def run_fwd(F, a):
    """Forward-model features (fwd_features.py: ICEBERG, then GLACIER) for the first-stage top-K. Each model runs in its
    own subprocess (its RDKit lives in --fwd-site); a failed / timed-out model just leaves its features NaN."""
    import time
    t0 = time.time()
    d = WORK / a.tag
    inp = d / 'fwd_in.parquet'
    keep = [c for c in ['molecule_id', 'ik14', 'cand_id', 'model_score', 'smiles'] if c in F]
    F[keep].to_parquet(inp, index=False)
    outs = []
    for model, budget in [('iceberg', a.fwd_budget), ('glacier', a.fwd_budget_gl)]:
        out = d / f'fwd_{model}.parquet'
        cmd = [sys.executable, str(HERE / 'fwd_features.py'), '--feats', str(inp), '--queries', a.queries,
               '--tag', a.tag, '--smiles-src', *a.fwd_src, '--fwd-pkg', a.fwd_pkg, '--site', a.fwd_site,
               '--work', str(d / f'fwd_work_{model}'), '--out', str(out), '--topk', str(a.fwd_topk),
               '--budget', str(budget), '--device', 'cuda', '--model', model]
        if a.stage2_holdout_fix:
            cmd.append('--holdout')
        print('>>', ' '.join(cmd), flush=True)
        r = subprocess.run(cmd)
        if r.returncode == 0 and out.exists():
            outs.append(str(out))
        else:
            print(f'WARNING: forward model {model} failed (exit {r.returncode}) -> its features are NaN', flush=True)
    print(f'forward models done in {time.time() - t0:.0f}s: {outs}', flush=True)
    return outs or None


def run_gen_tier(F, score, a):
    """Insert generated class-3 candidates (gen_tier.py); falls back to the unchanged ranking on error."""
    import importlib
    import time
    import traceback
    gen_tier = importlib.import_module(a.gen_tier_module)     # gen_tier (always insert) / gen_tier2 (evidence gate)
    t0 = time.time()
    try:
        mp = Path(a.gen_model) if Path(a.gen_model).exists() else WORK / a.tag / a.gen_model
        Gen = gen_tier.generate(a.queries, a.tag, mp, holdout_fix=a.stage2_holdout_fix)
        cmap = None
        if 'smiles' not in F:
            c = pd.read_parquet(WORK / a.tag / 'cands.parquet', columns=['cand_id', 'smiles'])
            cmap = dict(zip(c.cand_id, c.smiles))
        kw = {}
        if a.gen_tier_module == 'gen_tier3':                     # class-3 detector: stage-2 evidence table + detector file
            import stage2
            cm = Path(a.class3_model) if a.class3_model else None
            if cm is not None and not cm.exists():
                cm = WORK / a.tag / a.class3_model
            kw = dict(evidence=stage2.LAST_TABLE, detector=cm)
        T = gen_tier.insert(F, score, Gen, lambda d: d.smiles if cmap is None else d.cand_id.map(cmap), **kw)
        assert len(T) and T.smiles.notna().all()
        print(f'gen tier done in {time.time() - t0:.0f}s', flush=True)
        return T, T._s.to_numpy()
    except Exception:
        if a.stage2_strict:
            raise
        traceback.print_exc()
        print('WARNING: gen tier failed -> ranking without generated candidates is used', flush=True)
        return F, score


def run_ext_lib(F, score, a, own_best):
    """External-library rank-1 rule (ext_lib.py); falls back to the unchanged ranking on error."""
    import time
    import traceback
    import ext_lib
    t0 = time.time()
    try:
        H = ext_lib.search(a.queries, a.ext_lib, holdout_fix=a.stage2_holdout_fix)
        if 'smiles' not in F:
            c = pd.read_parquet(WORK / a.tag / 'cands.parquet', columns=['cand_id', 'smiles'])
            F = F.assign(smiles=F.cand_id.map(dict(zip(c.cand_id, c.smiles))))
        T = F[['molecule_id', 'ik14', 'smiles']].assign(_s=np.asarray(score, dtype=np.float64))
        T = T.sort_values(['molecule_id', '_s'], ascending=[True, False]).drop_duplicates(['molecule_id', 'ik14'])
        T = T.groupby('molecule_id', sort=False).head(25)
        T, n = ext_lib.apply_rule(T, H, own_best)
        assert len(T) and T.smiles.notna().all()
        print(f'ext lib done in {time.time() - t0:.0f}s: rank-1 hit promoted for {n} molecules', flush=True)
        return T, T._s.to_numpy()
    except Exception:
        if a.stage2_strict:
            raise
        traceback.print_exc()
        print('WARNING: ext lib failed -> ranking without external-library hits is used', flush=True)
        return F, score


def apply_lead_first(F, score, wt):
    """Rank-1 policy: the final leader is chosen with the first-stage rank b and the stage-2 rank n; ranks 2.. keep the
    stage-2 order. wt None -> leader = first-stage leader; else leader = argmax 1/(3+b) + wt/(3+n)."""
    D = pd.DataFrame({'molecule_id': F.molecule_id.to_numpy(), 'm': F.model_score.to_numpy(float),
                      's': np.asarray(score, dtype=np.float64), 'i': np.arange(len(F))})
    D['b'] = D.groupby('molecule_id').m.rank(ascending=False, method='first')
    D['n'] = D.groupby('molecule_id').s.rank(ascending=False, method='first')
    D['k'] = -D.b if wt is None else 1.0 / (3 + D.b) + wt / (3 + D.n)
    lead = D.loc[D.groupby('molecule_id').k.idxmax()]
    out = D.s.to_numpy().copy()
    top = D.groupby('molecule_id').s.max()
    out[lead.i.to_numpy()] = top.reindex(lead.molecule_id).to_numpy() + 1.0
    print(f'lead-first (wt={wt}): rank-1 changed for {int((lead.n > 1).sum())}/{len(lead)} molecules', flush=True)
    return out


def run_dup_lib(F, score, a):
    """Exact library-duplicate rule (dup_lib.py); falls back to the unchanged ranking on error."""
    import time
    import traceback
    import dup_lib
    t0 = time.time()
    try:
        H = dup_lib.search(a.queries, a.tag, holdout_fix=a.stage2_holdout_fix)
        if 'smiles' not in F:
            c = pd.read_parquet(WORK / a.tag / 'cands.parquet', columns=['cand_id', 'smiles'])
            F = F.assign(smiles=F.cand_id.map(dict(zip(c.cand_id, c.smiles))))
        T = F[['molecule_id', 'ik14', 'smiles']].assign(_s=np.asarray(score, dtype=np.float64))
        T = T.sort_values(['molecule_id', '_s'], ascending=[True, False]).drop_duplicates(['molecule_id', 'ik14'])
        T = T.groupby('molecule_id', sort=False).head(25)
        T, n = dup_lib.apply_rule(T, H)
        assert len(T) and T.smiles.notna().all()
        print(f'dup lib done in {time.time() - t0:.0f}s: rank-1 changed for {n} molecules', flush=True)
        return T, T._s.to_numpy()
    except Exception:
        if a.stage2_strict:
            raise
        traceback.print_exc()
        print('WARNING: dup lib failed -> ranking without the duplicate rule is used', flush=True)
        return F, score


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tag', default='full')
    ap.add_argument('--queries', required=True)
    ap.add_argument('--ranker-tag', default='holdout')
    ap.add_argument('--ranker', default='ranker.txt')
    ap.add_argument('--out', default='submission.csv')
    ap.add_argument('--rule', default='model', help="'model' (LambdaRank) or a rank.score_rule name for probes")
    # passed through to fp_features.py (defaults = previous behaviour: legacy pubchem_ext tier, fpnet.pt type 1)
    ap.add_argument('--pubchem-src', choices=['ext', 'full'], default='ext')
    ap.add_argument('--max-pubchem', type=int, default=2000)
    ap.add_argument('--model', default='fpnet.pt')
    ap.add_argument('--model-type', default='1', help='per --model entry, comma-separated (ensemble)')
    ap.add_argument('--model-weights', default='')
    ap.add_argument('--ppm', type=float, default=10.0)
    ap.add_argument('--prefilter', choices=['mass', 'fp'], default='mass')
    ap.add_argument('--max-window', type=int, default=40000)
    ap.add_argument('--fp-workers', type=int, default=1)
    # optional stage-2 re-ranker (stage2.py: fragment-explanation + analog features on the top-K); off by default
    ap.add_argument('--stage2', default=None, help='stage-2 model file (path, or name in data/work/<ranker-tag>/)')
    ap.add_argument('--stage2-k', type=int, default=300)
    ap.add_argument('--stage2-workers', type=int, default=4)
    ap.add_argument('--stage2-holdout-fix', action='store_true',
                    help='only for holdout queries (enveda electron offset); the real test is already corrected')
    ap.add_argument('--stage2-strict', action='store_true', help='fail instead of falling back to the first stage')
    # optional class-3 generated-candidate tier (gen_tier.py), inserted after the final ranking; off by default
    ap.add_argument('--gen-tier', action='store_true')
    ap.add_argument('--gen-tier-module', default='gen_tier', choices=['gen_tier', 'gen_tier2', 'gen_tier3'])
    ap.add_argument('--class3-model', default=None, help='gen_tier3: class-3 detector file (class3_detector.txt; sidecar .json next to it)')
    ap.add_argument('--gen-model', default='fpnet.pt', help='type-1 FP model used to score generated candidates')
    ap.add_argument('--pop-table', default=None, help='PubChem popularity table (pubchem_pop.parquet) -> stage-2 pop feature')
    ap.add_argument('--fwd-pkg', default=None, help='casmi26-fwd-models dir -> forward-model stage-2 features')
    ap.add_argument('--fwd-src', nargs='*', default=[], help='smiles sources by ik14 (train / COCONUT / LOTUS / PubChem)')
    ap.add_argument('--fwd-site', default='/tmp/fwd_site')
    ap.add_argument('--fwd-topk', type=int, default=60)
    ap.add_argument('--fwd-budget', type=float, default=3 * 3600)
    ap.add_argument('--fwd-budget-gl', type=float, default=2 * 3600)
    ap.add_argument('--ext-lib', default=None, help='dir with ext_meta.parquet + ext_spec.npz -> rank-1 rule (ext_lib.py)')
    ap.add_argument('--lead-first', default=None, help="rank-1 policy after stage 2: 'first' = first-stage leader, or a stage-2 "
                    "weight like '0.25' (leader = argmax 1/(3+b) + w/(3+n)); ranks 2.. keep the stage-2 order")
    ap.add_argument('--dup-lib', action='store_true', help='exact library-duplicate rule (dup_lib.py), applied last')
    a = ap.parse_args()
    run(str(HERE / 'features.py'), '--tag', a.tag, '--queries', a.queries, '--name', 'test')
    run(str(HERE / 'fp_features.py'), '--tag', a.tag, '--feats', 'feats_test.parquet', '--queries', a.queries, '--pubchem',
        '--pubchem-src', a.pubchem_src, '--max-pubchem', str(a.max_pubchem), '--model', a.model,
        '--model-type', str(a.model_type), '--model-weights', a.model_weights, '--ppm', str(a.ppm), '--prefilter', a.prefilter,
        '--max-window', str(a.max_window), '--fp-workers', str(a.fp_workers))
    F = pd.read_parquet(WORK / a.tag / 'feats_test_pc_fp.parquet')
    rank.ARGS = argparse.Namespace(tag=a.tag)
    if a.rule == 'model':
        F = predict(F, WORK / a.ranker_tag / a.ranker)
        score = F.model_score
        if a.stage2:
            score = run_stage2(F, a)
            if a.lead_first:
                score = apply_lead_first(F, score, None if a.lead_first == 'first' else float(a.lead_first))
    else:                                   # diagnostic probes, e.g. 'lib' = library match only (class-1 probe)
        score = rank.score_rule(F, a.rule)
    mids = pd.read_parquet(a.queries, columns=['molecule_id']).molecule_id.drop_duplicates().tolist()
    own_best = F.groupby('molecule_id').lib_max.max() if 'lib_max' in F else None
    if a.gen_tier and a.rule == 'model':
        F, score = run_gen_tier(F, score, a)
    if a.ext_lib and a.rule == 'model':
        F, score = run_ext_lib(F, score, a, own_best)
    if a.dup_lib and a.rule == 'model':
        F, score = run_dup_lib(F, score, a)
    sub =write_submission(F, score, a.out, mids)
    n = sub.smiles.str.count(';') + 1
    print(f'wrote {a.out}: {len(sub)} molecules, guesses per molecule median {n.median():.0f}, '
          f'placeholder rows {(sub.smiles == rank.FALLBACK).sum()}')


if __name__ == '__main__':
    main()
