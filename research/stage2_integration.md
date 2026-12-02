# Stage-2 re-ranker (fragment + analog features): integration and Kaggle validation

Date 2026-11-09/10. Code: `scripts/baseline/stage2.py` (new), `scripts/baseline/run_pipeline.py` (new optional
`--stage2*` flags), `kaggle_pkg/holdout_eval/casmi26-holdout-eval.py` (stage-2 step), `kaggle_pkg/kernel/casmi26-baseline.py`
(prepared, NOT pushed). Kaggle outputs: `kaggle_pkg/out_holdout_eval_v2/`.

## Method

1. First stage unchanged: `ranker.py` LambdaRank on the full candidate pool (train + COCONUT + LOTUS + full PubChem,
   `--ppm 5 --prefilter fp --max-pubchem 4000`).
2. Take the top K = 300 candidates per molecule by first-stage `model_score`.
3. Features per top-K candidate (`stage2.FEATURES` by variant):
   * first-stage signals (`BASE`): `model_score`, `ms_gap` (max − score), `ms_z` (within-molecule z), `orig_rank`, `fp_ll`,
     `fp_ll_z`, `fp_gap`, `lib_max`, `mol_lib_best`, `abs_ppm`, `in_pubchem/coconut/lotus/train`, `n_cands`;
   * fragment explanation (`scripts/features/frag.py`, neutral-loss features dropped): `frag_ei, frag_ei2, frag_np,
     frag_top10, frag_score, frag_nfrag, frag_dens, frag_ei_x` + within-molecule `_rk`/`_gap` of six of them;
   * analog (`scripts/class3/analog.py` search + `analog_auc.analog_features`, reused unchanged): modified-cosine
     search of the molecule's spectra (prepared with `features.prepare_queries`) against the **same library as the
     first stage** (tag `holdout` = strict exclusions on the holdout, `full` on the test), top-10 hits;
     `an_tc_max, an_tc_w, an_tc_mod, an_tc_avg`, `an_top_mcos`, `an_n_mod`, `an_n_hits`, `an_tc_w_rk/_gap`,
     `an_tc_max_gap`. **No generated (class-3) candidates** are added in this step.
4. Second LambdaRank (lr 0.03, 15 leaves, min_data 50, 300 rounds, truncation 25), trained only on molecules whose
   answer is in the top-K.
5. Final order: top-K by stage-2 score, then the remaining candidates in first-stage order; `rank.write_submission`
   dedupes by ik14 and keeps ≤ 25 (verified: 25 guesses for every molecule).
6. Spectra: holdout = `holdout_fix=True` (enveda electron offset), real test = `False` (run_pipeline default).

Variants: `frag` = BASE + frag; `frag_analog` = BASE + frag + analog; `analog` = BASE + analog.

## Holdout results (Kaggle `casmi26-holdout-eval` v2, official metric via `score.py`, 1,750 structures)

OOF everywhere: first stage OOF by `solution_meta.fold`, stage 2 OOF by the same structure-grouped folds.
Shares 0.28 / 0.20 / 0.52; paired = `score.py --baseline`, stratified bootstrap, 1,000 draws.

| | class 1 | class 2 | class 3 | weighted [95 % CI] | Δ vs first stage [95 % CI] |
|---|---:|---:|---:|---:|---:|
| first stage only | 0.847 | 0.147 | 0.030 | 0.282 [0.270, 0.296] | – |
| + frag | 0.848 | 0.325 | 0.034 | 0.320 [0.307, 0.334] | **+0.038 [+0.033, +0.044]** |
| + analog | 0.845 | 0.410 | 0.038 | 0.338 [0.324, 0.351] | +0.056 [+0.048, +0.064] |
| **+ frag + analog** | 0.850 | **0.454** | 0.043 | **0.351 [0.337, 0.365]** | **+0.069 [+0.060, +0.078]** |

frag + analog vs frag (paired): **+0.031 [+0.024, +0.037]** (c1 +0.001, c2 +0.130, c3 +0.008).

Per class × source (MRR):

| class / source (n) | first stage | + frag | + frag + analog |
|---|---:|---:|---:|
| 1 np_ex (71) | 0.941 | 0.935 | 0.955 |
| 1 public (300) | 0.825 | 0.828 | 0.825 |
| 2 e180 (600) | 0.078 | 0.294 | **0.445** |
| 2 np_ex (96) | 0.437 | 0.512 | **0.623** |
| 2 public (150) | 0.236 | 0.327 | **0.383** |
| 3 e180 (150) | 0.000 | 0.003 | 0.007 |
| 3 np_ex (83) | 0.026 | 0.033 | 0.047 |
| 3 public (300) | 0.047 | 0.050 | 0.059 |

Paired Δ by source (frag + analog vs first stage): e180 +0.295, np_ex +0.083, public +0.034.
Class 1 is flat in all variants (no guard needed). Pseudo-public / pseudo-private: 0.270 → 0.347 / 0.288 → 0.352;
dev / lockbox 0.281 → 0.348 / 0.285 → 0.358 — consistent across splits.
Answer within the first-stage top-300: 885 / 1,750 molecules (class-1 97.6 %, class-2 86.5 % are in the pool at all).

Feature gain (frag + analog, last fold): `an_tc_w_rk` 0.48, `orig_rank` 0.10, `an_tc_max` 0.07, `frag_score_gap`,
`ms_gap`, `ms_z`, `frag_score_rk` 0.03–0.04 each.

Caveat (from `research/class3_analogs.md`): the large e180 class-2 gain depends on the test's class-2 molecules having
library siblings, as the e180 holdout does; one LB probe confirms it. The first-stage numbers of this run (0.282) are the
same pipeline as v1 (0.278), within run-to-run noise (LightGBM threads).

## Runtime

Kaggle CPU (4 cores), holdout 1,750 molecules, run total 94.8 min (incl. 4 extra paired scorings ≈ 40 min):
fp_features 1,083 s, ranker cv 445 s, stage2 cv 1,057 s = frag 448 s (487,595 candidates, 3.7 ms/candidate CPU) +
analog 442 s (library load 6 s, ~0.25 s/molecule) + 3 variants × 5 folds LightGBM; stage2 fit 43 s.

Estimate for the hidden test, 400 molecules: build_library + build_candidates ≈ 3 min, features + fp_features
≈ 0.62 s/molecule ≈ 4–5 min, first-stage predict < 1 min, stage 2 ≈ 110k candidates × 3.7 ms / 4 ≈ 2 min frag +
≈ 2 min analog ⇒ **≈ 15 min total** (×4 safety margin ⇒ < 1 h), far below the 9 h limit.

## Files

* `kaggle_pkg/out_holdout_eval_v2/`: `holdout_summary.json` (incl. `first_stage`, `stage2.<variant>` with per-class,
  per-class-source and paired Δ/CI), `score*.txt`, `per_molecule*.csv`, `oof_submission.csv`, `oof_stage2_<v>.csv`,
  `ranker.txt` (first stage fitted on the prefilter-fp features), `stage2_{frag,frag_analog,analog}.txt`,
  `frag_ranker.txt` (= `stage2_frag.txt`), `stage2_feats_top300.parquet` (frag + analog feature cache, no SMILES),
  `feats_holdout_pc_fp_oof.parquet`, `stage2_cv.txt`, log.
* Artifacts dataset `homeshwarrao/casmi26-baseline-artifacts` (versioned twice; now lists): `code/stage2.py`,
  `code/frag.py`, `code/analog.py`, `code/analog_auc.py`, new `code/run_pipeline.py`; `ranker.txt` = the new
  first-stage ranker (1,430,498 B; replaces the legacy ext-tier one), `stage2_frag_analog.txt`, `stage2_frag.txt`,
  `frag_ranker.txt`.

## How to run

```bash
# holdout (Kaggle notebook does exactly this after ranker cv/fit)
python -I scripts/baseline/stage2.py cv  --tag holdout --feats feats_holdout_pc_fp_oof.parquet --holdout-fix --k 300 \
       --workers 4 --variants frag,frag_analog,analog --sub-prefix OUT/oof_stage2
python -I scripts/validation/score.py OUT/oof_stage2_frag_analog.csv --baseline OUT/oof_submission.csv
python -I scripts/baseline/stage2.py fit --tag holdout --feats feats_holdout_pc_fp_oof.parquet --holdout-fix --k 300 \
       --variants frag,frag_analog            # -> data/work/holdout/stage2_<variant>.txt
# real test (default behaviour unchanged when --stage2 is not given)
python -I scripts/baseline/run_pipeline.py --tag full --queries data/test.parquet --ranker-tag full ... \
       --stage2 stage2_frag_analog.txt --stage2-k 300 --stage2-workers 4
```
`run_pipeline --stage2` falls back to the first-stage order (with a WARNING + traceback in the log) if stage 2 raises;
`--stage2-strict` makes it fail instead. Use `--stage2-holdout-fix` only for holdout queries.

## Submission notebook (prepared, not pushed, not submitted)

`kaggle_pkg/kernel/casmi26-baseline.py`: parameters `STAGE2_MODEL = 'stage2_frag_analog.txt'`, `STAGE2_K = 300`,
`STAGE2_WORKERS = 4` (set `STAGE2_MODEL = 'stage2_frag.txt'` for fragment-only, `None` for first stage only); copies the
model from the artifacts dataset and passes `--stage2 ...` to `run_pipeline.py` (no holdout fix). First-stage
parameters match the holdout-eval run (fpnet.pt type 1, ppm 5, fp prefilter, 4000, window 40000). Inputs unchanged:
artifacts (now with the new `ranker.txt` and stage-2 models), RDKit wheel, competition data, kernel source
`casmi26-data-build`. To submit: `kaggle kernels push -p kaggle_pkg/kernel`, check the log for
`stage 2 (stage2_frag_analog.txt, 45 features)` and no `WARNING: stage 2 failed`, then submit `submission.csv`.

## Next

* Generated class-3 candidate tier (separate step; analog code already in the artifacts).
* Larger K (answer is in top-300 for 885/1,217 class-1/2 molecules) or analog features in the first-stage ranker.
