"""End-to-end inference on a query file (real test.parquet) -> submission.csv.

Assumes data/work/<tag>/ holds: lib_meta.parquet, lib_spec.npz, structs.parquet, cands.parquet, cand_fp.npy,
fpnet.pt, ranker.txt and data/work/pubchem_ext.parquet (build them with build_library.py --tag full,
build_candidates.py, build_pubchem_ext.py, fp_model.py train, ranker.py fit).

python -I scripts/baseline/run_pipeline.py --tag full --queries data/test.parquet --ranker-tag holdout --out submission.csv
"""
import argparse
import subprocess
import sys
from pathlib import Path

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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tag', default='full')
    ap.add_argument('--queries', required=True)
    ap.add_argument('--ranker-tag', default='holdout')
    ap.add_argument('--ranker', default='ranker.txt')
    ap.add_argument('--out', default='submission.csv')
    a = ap.parse_args()
    run(str(HERE / 'features.py'), '--tag', a.tag, '--queries', a.queries, '--name', 'test')
    run(str(HERE / 'fp_features.py'), '--tag', a.tag, '--feats', 'feats_test.parquet', '--queries', a.queries, '--pubchem')
    F = pd.read_parquet(WORK / a.tag / 'feats_test_pc_fp.parquet')
    F = predict(F, WORK / a.ranker_tag / a.ranker)
    rank.ARGS = argparse.Namespace(tag=a.tag)
    mids = pd.read_parquet(a.queries, columns=['molecule_id']).molecule_id.drop_duplicates().tolist()
    sub = write_submission(F, F.model_score, a.out, mids)
    n = sub.smiles.str.count(';') + 1
    print(f'wrote {a.out}: {len(sub)} molecules, guesses per molecule median {n.median():.0f}, '
          f'placeholder rows {(sub.smiles == rank.FALLBACK).sum()}')


if __name__ == '__main__':
    main()
