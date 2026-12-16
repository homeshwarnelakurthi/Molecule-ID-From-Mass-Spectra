# ===== Ours: E2C3 - class-3 generated candidates (analog edits, SAFE rule) after the final list =====
# Novel (class-3) answers are in no database, so only generated structures can hit them. This cell runs our own generator
# (gen_tier2: modified-cosine analog search of a library built from train.parquet, seed pool train + COCONUT + LOTUS,
# reaction-SMARTS edits, products within 10 ppm of the query neutral mass, ordered by gen_score) and inserts at most 3
# generated structures per molecule after rank 3, only those with strong evidence (best library-seed modified cosine
# >= 0.8 and one modification step, among the 12 best by gen_score). Ranks 1-3 never change. Holdout (v7 lists, K = 3):
# weighted +0.005 / +0.010 / +0.018 (strict / medium / lenient class-3 variants), class 1 / 2 within +-0.0005.
# Code and fpnet.pt: homeshwarrao/casmi26-baseline-artifacts (sha256-checked); COCONUT / LOTUS tables: kernel output
# homeshwarrao/casmi26-data-build. Any exception, failed check or time / memory guard keeps submission.csv unchanged.
import glob as _c3_glob, hashlib as _c3_hl, json as _c3_json, os as _c3_os, shutil as _c3_sh, signal as _c3_sig
import subprocess as _c3_sp, sys as _c3_sys, time as _c3_time, traceback as _c3_tb
from pathlib import Path as _C3P

E2C3 = dict(LIB_MIN=0.8, STEPS_MAX=1, TOPN=12, G=3, K=3, PPM=10.0, MIN_MEM_GB=10.0, SESSION_S=8.0 * 3600, STEP_S=2400.0,
            SMOKE_N=12)
_C3_CODE = ['common.py', 'features.py', 'analog.py', 'generate.py', 'reactions.py', 'gen_tier.py', 'gen_tier2.py',
            'fp_model.py', 'build_library.py', 'build_candidates.py']
_C3_SHA = {}   # filled by build_e2c3.py: sha256 of the artifacts-dataset code files the holdout numbers were made with
_C3_RUNNER = r'''
import json, sys, time
import numpy as np, pandas as pd
sb, q_path, mols_path, model, out_gen, out_m = sys.argv[1:7]
tag = sys.argv[7] if len(sys.argv) > 7 else 'full'
sys.path.insert(0, sb)
import features as fe
import gen_tier2
mols = json.load(open(mols_path))
t0 = time.time()
G = gen_tier2.generate(q_path, tag, model, holdout_fix=False, mols=mols)
G.to_parquet(out_gen, index=False)
fe.HOLDOUT_FIX = False
q = pd.read_parquet(q_path)
q = fe.prepare_queries(q[q.molecule_id.isin(set(mols))])
q.groupby('molecule_id').M.median().rename('M').reset_index().to_parquet(out_m, index=False)
print(f'runner done: {len(G)} generated rows, {G.molecule_id.nunique() if len(G) else 0} molecules, {time.time() - t0:.0f}s', flush=True)
'''


def _c3_log(msg):
    print(f'E2C3: {msg}', flush=True)


def _c3_find(pattern):
    hits = sorted(_c3_glob.glob(f'/kaggle/input/**/{pattern}', recursive=True), key=len)
    if not hits:
        raise FileNotFoundError(pattern)
    return hits[0]


def _c3_mem_gb():
    try:
        for ln in open('/proc/meminfo'):
            if ln.startswith('MemAvailable:'):
                return int(ln.split()[1]) / 1e6
    except Exception:
        pass
    return float('nan')


def _c3_oom_first():
    try:            # the step's processes are the first the kernel kills if memory runs out, never the notebook
        with open('/proc/self/oom_score_adj', 'w') as f:
            f.write('1000')
    except Exception:
        pass


def _c3_run(args, logf, env, deadline, name, timings):
    t = _c3_time.time()
    left = deadline - t
    if left < 60:
        raise TimeoutError(f'{name}: no time left ({left:.0f}s)')
    with open(logf, 'a') as fh:
        fh.write(f'\n>> {name}: {" ".join(args)}\n'); fh.flush()
        p = _c3_sp.Popen([_c3_sys.executable, '-I', *args], stdout=fh, stderr=_c3_sp.STDOUT, env=env,
                         start_new_session=True, preexec_fn=_c3_oom_first)
        try:
            rc = p.wait(timeout=left)
        except _c3_sp.TimeoutExpired:
            _c3_os.killpg(p.pid, _c3_sig.SIGKILL); p.wait()
            raise TimeoutError(f'{name}: killed at the deadline')
    timings[name] = round(_c3_time.time() - t, 1)
    if rc != 0:
        tail = open(logf).read()[-3000:]
        raise RuntimeError(f'{name} exit code {rc}; log tail:\n{tail}')


def _c3_insert(sub, Gn, Mq):
    """SAFE insertion on the final lists: returns (new submission frame, {molecule: new list}, counters)."""
    import pandas as pd
    from rdkit import Chem, RDLogger
    from rdkit.Chem.Descriptors import ExactMolWt
    from rdkit.Chem.MolStandardize import rdMolStandardize
    RDLogger.DisableLog('rdApp.*')
    # --- SAFE selection: top TOPN by gen_score, lib_s >= LIB_MIN, steps <= STEPS_MAX, at most G in gen_score order ---
    C = dict(live=0, with_gen=0, fired=0, inserted=0, moved_up=0, dup_top3=0, mass_reject=0, bad_smiles=0,
             rank1_changes=0, top3_changes=0, len_violations=0, check_fail=0)
    taut = rdMolStandardize.TautomerEnumerator()

    def ident(s):   # the metric's identity: stereo removed, canonical tautomer, InChIKey first block
        try:
            m = Chem.MolFromSmiles(s)
            if m is None:
                return None
            Chem.RemoveStereochemistry(m)
            return Chem.MolToInchiKey(taut.Canonicalize(m))[:14] or None
        except Exception:
            return None

    sel = {}
    if len(Gn):
        Gn = Gn.sort_values(['molecule_id', 'gen_score'], ascending=[True, False])
        C['with_gen'] = int(Gn.molecule_id.nunique())
        Gn = Gn[Gn.groupby('molecule_id', sort=False).cumcount() < E2C3['TOPN']]
        ok = (Gn.lib_s >= E2C3['LIB_MIN']) & (Gn.steps <= E2C3['STEPS_MAX']) & Gn.smiles.map(lambda s: isinstance(s, str))
        for mid, d in Gn[ok].groupby('molecule_id', sort=False):
            sel[str(mid)] = d.smiles.tolist()
    new_lists = {}
    for mid, raw in zip(sub.molecule_id, sub.smiles):
        L = [x for x in raw.split(';') if x]
        cands = sel.get(mid)
        if not cands or len(L) < 1:
            continue
        K = min(E2C3['K'], len(L))      # a list shorter than K gets the rows appended
        Lid = [ident(x) for x in L]
        head_ids = set(i for i in Lid[:K] if i)
        ins, ins_ids = [], set()
        for s in cands:
            m = Chem.MolFromSmiles(s)
            if m is None:
                C['bad_smiles'] += 1; continue
            M = Mq.get(mid)
            if M is None or abs(ExactMolWt(m) - M) / M * 1e6 > E2C3['PPM']:
                C['mass_reject'] += 1; continue
            i = ident(s)
            if i is None:
                C['bad_smiles'] += 1; continue
            if i in head_ids:
                C['dup_top3'] += 1; continue
            if i in ins_ids:
                continue
            ins.append(s); ins_ids.add(i)
            if len(ins) == E2C3['G']:
                break
        if not ins:
            continue
        rest = [x for x, i in zip(L[K:], Lid[K:]) if i not in ins_ids]
        moved = sum(1 for i in Lid[K:] if i in ins_ids)
        L2 = (L[:K] + ins + rest)[:25]
        # per-molecule checks: ranks 1..K byte-identical, length 1..25, no new duplicate identity, E2A order kept
        good = (L2[:K] == L[:K] and 1 <= len(L2) <= 25 and all(x.strip() for x in L2)
                and L2[K:K + len(ins)] == ins
                and L2[:K] + L2[K + len(ins):] == [x for x, i in zip(L, Lid) if i is None or i not in ins_ids][:len(L2) - len(ins)])
        if not good:
            C['check_fail'] += 1; continue
        C['fired'] += 1; C['inserted'] += len(ins); C['moved_up'] += moved
        new_lists[mid] = ';'.join(L2)
    out = sub.copy()
    out['smiles'] = [new_lists.get(m, s) for m, s in zip(sub.molecule_id, sub.smiles)]
    o1 = [s.split(';')[0] for s in out.smiles]; b1 = [s.split(';')[0] for s in sub.smiles]
    C['rank1_changes'] = int(sum(a != b for a, b in zip(o1, b1)))
    C['top3_changes'] = int(sum(a.split(';')[:len(b.split(';')[:3])] != b.split(';')[:3] for a, b in zip(out.smiles, sub.smiles)))
    C['len_violations'] = int((~out.smiles.str.split(';').map(len).between(1, 25)).sum())
    return out, new_lists, C


def _c3_main():
    import pandas as pd, resource
    t0 = _c3_time.time()
    work = _C3P('/kaggle/working'); sub_path = work / 'submission.csv'
    if not sub_path.is_file():
        _c3_log('skipped: no submission.csv'); return
    is_rerun = bool(globals().get('IS_RERUN', True)); mode = globals().get('COMMIT_MODE', 'fast')
    if not is_rerun and mode == 'fast':
        _c3_log('skipped: fast commit (placeholder submission)'); return
    elapsed = t0 - float(globals().get('NB_T0', t0))
    if elapsed > E2C3['SESSION_S']:
        _c3_log(f'skipped: session time {elapsed / 3600:.2f} h > {E2C3["SESSION_S"] / 3600:.1f} h'); return
    deadline = t0 + min(E2C3['STEP_S'], E2C3['SESSION_S'] + 1800 - elapsed)
    mem0 = _c3_mem_gb()
    if mem0 < E2C3['MIN_MEM_GB']:
        _c3_log(f'skipped: MemAvailable {mem0:.1f} GB < {E2C3["MIN_MEM_GB"]} GB'); return
    raw0 = sub_path.read_bytes()
    sub = pd.read_csv(sub_path, dtype=str, keep_default_na=False)
    assert list(sub.columns) == ['molecule_id', 'smiles'], list(sub.columns)
    comp = _C3P(str(globals().get('COMP', _C3P(_c3_find('sample_submission.csv')).parent)))
    test_path = comp / 'test.parquet'
    tids = sorted(pd.read_parquet(test_path, columns=['molecule_id']).molecule_id.astype(str).unique())
    live = tids if is_rerun else tids[:E2C3['SMOKE_N']]          # the commit smoke run processes these 12 molecules
    live = [m for m in live if m in set(sub.molecule_id)]
    # --- project layout (same as our v12 pipeline kernel) ---
    proj = work / 'e2c3_proj'; sb = proj / 'scripts' / 'baseline'; data = proj / 'data'; wk = data / 'work' / 'full'
    for d in (sb, wk):
        d.mkdir(parents=True, exist_ok=True)
    code_dir = _C3P(_c3_find('code/gen_tier2.py')).parent
    bad = []
    for n in _C3_CODE:
        b = (code_dir / n).read_bytes()
        if _C3_SHA and _c3_hl.sha256(b).hexdigest() != _C3_SHA.get(n):
            bad.append(n)
        (sb / n).write_bytes(b)
    if bad:
        _c3_log(f'skipped: code files differ from the holdout version: {bad}'); return
    for src, dst in ((comp / 'train.parquet', data / 'train.parquet'),
                     (_C3P(_c3_find('external_rebuilt/coconut/coconut.parquet')).parents[1], data / 'external_rebuilt'),
                     (_C3P(_c3_find('casmi26-baseline-artifacts/**/fpnet.pt')), wk / 'fpnet.pt')):
        if not dst.exists():
            _c3_os.symlink(src, dst)
    (proj / 'e2c3_mols.json').write_text(_c3_json.dumps(live))
    (sb / 'e2c3_runner.py').write_text(_C3_RUNNER)
    env = dict(_c3_os.environ, CASMI_ROOT=str(proj), OMP_NUM_THREADS='1')
    env.pop('PYTHONPATH', None)
    logf = str(work / 'e2c3_steps.log'); ncpu = str(_c3_os.cpu_count() or 4); timings = {}
    _c3_log(f'start: {len(live)} live molecules, MemAvailable {mem0:.1f} GB, session {elapsed / 3600:.2f} h, '
            f'budget {deadline - t0:.0f}s, code {code_dir}')
    _c3_run([str(sb / 'build_library.py'), '--tag', 'full', '--workers', ncpu], logf, env, deadline, 'library', timings)
    _c3_run([str(sb / 'build_candidates.py'), '--tag', 'full', '--sources', 'rebuilt', '--workers', ncpu], logf, env,
            deadline, 'seed_pool', timings)
    gen_p, m_p = str(proj / 'e2c3_gen.parquet'), str(proj / 'e2c3_M.parquet')
    _c3_run([str(sb / 'e2c3_runner.py'), str(sb), str(test_path), str(proj / 'e2c3_mols.json'), str(wk / 'fpnet.pt'),
             gen_p, m_p], logf, env, deadline, 'generate', timings)
    peak = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 1e6
    with open(logf) as fh:
        for ln in fh:
            if ln.startswith(('done', 'pool ', 'seed pool', '[gen_tier2]', 'runner done')):
                print('  ' + ln.rstrip()[:200], flush=True)
    Gn = pd.read_parquet(gen_p); Mq = dict(pd.read_parquet(m_p).values)
    out, new_lists, C = _c3_insert(sub, Gn, Mq)
    C['live'] = len(live)
    assert out.molecule_id.tolist() == sub.molecule_id.tolist() and out.molecule_id.is_unique
    assert C['rank1_changes'] == 0 and C['top3_changes'] == 0 and C['len_violations'] == 0, C
    if sub_path.read_bytes() != raw0:
        raise RuntimeError('submission.csv changed while E2C3 ran')
    if _c3_time.time() > deadline + 300:
        raise TimeoutError('past the deadline before the write')
    if new_lists:
        tmp = work / 'submission.e2c3.tmp'
        out.to_csv(tmp, index=False)
        chk = pd.read_csv(tmp, dtype=str, keep_default_na=False)
        assert chk.shape == sub.shape and chk.smiles.str.split(';').map(len).between(1, 25).all()
        _c3_sh.copy2(sub_path, work / 'submission_before_e2c3.csv')
        _c3_os.replace(tmp, sub_path)
    C.update(timings=timings, children_peak_rss_gb=round(peak, 1), mem_start_gb=round(mem0, 1),
             mem_end_gb=round(_c3_mem_gb(), 1), seconds=round(_c3_time.time() - t0))
    _c3_json.dump(C, open(work / 'e2c3_audit.json', 'w'), indent=1)
    _c3_log('done ' + _c3_json.dumps(C))


try:
    _c3_main()
except Exception as _c3_e:
    _c3_tb.print_exc()
    print(f'E2C3 fallback (non-fatal, submission.csv unchanged): {type(_c3_e).__name__}: {_c3_e}', flush=True)
