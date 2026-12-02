"""Engine-2 entry point for the exp356_e2 notebook (replaces the public eng_runner.py in frozen cell 32).

python e2_runner.py <test.parquet> <train.parquet> <sample_submission.csv> <out.json>
-> {molecule_id: {smiles: [...], keys: [...]}} in blend order, top 40 unique tautomer-canonical InChIKey14
   (same contract as eng_runner.py, so every downstream cell is unchanged).
Inputs found under /kaggle/input: e2pool/ (homeshwarrao/casmi26-engine2-pool), rows/rows_*.npz
(homeshwarrao/casmi26-engine2-rows-* kernels), fpnet2*.pt + code/ (homeshwarrao/casmi26-baseline-artifacts).
"""
import glob
import json
import os
import sys
import time

if __name__ == '__main__':
    here = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, here)
    test, train, sample, out = sys.argv[1:5]
    import e2_engine as E
    T0 = time.time()
    fps = [E.find('fpnet2.pt'), E.find('fpnet2_s1.pt'), E.find('fpnet2_s2.pt')]
    pool = os.path.dirname(E.find(os.path.join('e2pool', 'pool.parquet')))
    rows, seen = [], set()
    for p in sorted(glob.glob('/kaggle/input/**/rows/rows_*.npz', recursive=True), key=len):
        if os.path.basename(p) not in seen:
            seen.add(os.path.basename(p)); rows.append(p)
    code = os.path.dirname(E.find(os.path.join('code', 'fp_model2.py')))
    print('E2 engine inputs: pool', pool, '| rows', rows, '| fp', fps, flush=True)
    assert rows, 'no Engine-2 training rows attached'
    recs, S = E.run_test(test, train, pool, rows, fps, code, workers=os.cpu_count() or 4)
    res = E.top_lists(recs, S['blend'])
    json.dump(res, open(out, 'w'))
    print('engine lists', len(res), f'{time.time()-T0:.0f}s', flush=True)
