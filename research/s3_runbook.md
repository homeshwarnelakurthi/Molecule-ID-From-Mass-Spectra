# s3 runbook: 3-seed first stage + forward models at top-150 + popularity (target: v13)

Prepared (not yet run): `kaggle_pkg/holdout_eval_s3/` (script + kernel-metadata, id `homeshwarrao/casmi26-holdout-eval-s3`, private, CPU).

## What the kernel does
Same pipeline as `holdout_eval_pf2` (library -> candidates -> features -> fp_features -> ranker cv/fit -> stage-2 cv/fit), with:
1. `MODEL_FILE='fpnet2.pt,fpnet2_s1.pt,fpnet2_s2.pt'`, `MODEL_TYPE='2,2,2'` (3-seed per-bit average) -> new `ranker.txt`.
2. CLI stage 2 for `frag_analog` only (3-seed baseline, also writes the frag/analog cache `stage2_feats_top300.parquet`).
3. In-kernel step (`s3_fwdpop.py`, written by the kernel; the `stage2.py` CLI cannot pass fwd / pop to `build_table`):
   `build_table(..., fwd=[fwd_holdout_top150, fwd_gl_holdout_top150], pop=pubchem_pop.parquet)`, then cv + fit of
   `frag_analog_fwd` and `frag_analog_fwd_pop`. Outputs `stage2_frag_analog_fwd_s3.txt`, `stage2_frag_analog_fwd_pop_s3.txt`
   (the shipped candidate for v13), OOF submissions `oof_stage2_*_s3.csv`, paired scores vs the 3-seed `frag_analog`
   (`score_stage2_*_s3_vs_frag_analog.txt`) and fwd+pop vs fwd (`score_stage2_fwd_pop_vs_fwd_s3.txt`).
4. `holdout_summary.json` carries all variants. The gate number is `stage2.frag_analog_fwd_pop_s3.paired_vs_stage2_frag_analog`
   (needs 95% CI > 0), plus a no-regression check against the shipped v12 stack's holdout weighted score (pf2 fwd+pop: see
   `kaggle_pkg/out_pop_build/pop_cv_report.txt`; plain-ik14 CV, class 3 reads 0 for every variant, compare variants not levels).

## Decision: REUSE the fwd150 holdout features (do not re-run forward models on the 3-seed top-150)
- `casmi26-fwd-holdout-150` scores the **2-seed** pf2 OOF top-150. The 3-seed top-150 mostly overlaps (same data, one more seed of
  the same architecture; at rank <= 150 the sets differ only near the cut-off), so re-running ICEBERG+GLACIER (about 4-5 GPU hours
  at T4) is not justified for the gate.
- Consistency with test time (`--fwd-topk 150`, run on the 3-seed top-150 at test): the kernel (a) masks all forward features to NaN
  where the 3-seed first-stage rank > 150 (test-time coverage rule), (b) leaves rows of the 3-seed top-150 that the old table lacks
  as NaN (this is the only deviation; logged as `[s3] 3-seed top-150 rows ...: ICEBERG covered x`). `fwd_cos_z`, `fwd_cos_rk`,
  `fwd_n_cov` were computed inside the 2-seed top-150 set; at test time they are computed inside the 3-seed top-150 set. Expected
  effect: small noise in those three features. If the logged coverage of the 3-seed top-150 is < ~0.93, or the answer rows covered
  fraction is clearly below the 2-seed value, re-run `fwd_holdout_150` on the new 3-seed OOF (see "If coverage is low").
- stage2.py needs no change for topk 150: `add_fwd` merges on (molecule_id, ik14) whatever the table size and `FWD` columns are the
  same as for top-60; the stage-2 candidate window stays K=300 (150 < 300).
  Test-time `run_pipeline.py --fwd-topk 150` -> `fwd_features.py --topk 150`; note its rank/z features are within the top-150.
- Popularity: the holdout uses the full `pubchem_pop.parquet` through `stage2.add_pop` (same code path and default `ln 2` / 0 rule as
  test time), not the `pubchem_pop_keys` subset used by `pop_cv.py`.

## Steps (after seed 2 finishes)
1. Seed 2 output: `kaggle kernels output homeshwarrao/casmi26-train-fpnet2-s2 -p kaggle_pkg/out_fpnet2_s2`. Its weights file is
   named `fpnet2.pt` (same as seed 0): **rename** to `fpnet2_s2.pt`
   (`cp kaggle_pkg/out_fpnet2_s2/fpnet2.pt kaggle_pkg/artifacts/fpnet2_s2.pt`). Check val Tanimoto in the log (seed 1: 0.409).
2. Version the artifacts dataset (`kaggle datasets version -p kaggle_pkg/artifacts -m "add fpnet2_s2.pt" --dir-mode zip`), wait until ready.
3. Confirm `homeshwarrao/casmi26-fwd-holdout-150` is COMPLETE; output contains `fwd_holdout_top150.parquet` and
   `fwd_gl_holdout_top150.parquet` (kernel_sources fetch them; `find()` resolves by file name).
4. `cd kaggle_pkg && kaggle kernels push -p holdout_eval_s3`; watch with `INTERVAL=600 bash scripts/watch_kaggle.sh homeshwarrao/casmi26-holdout-eval-s3`.
5. `kaggle kernels output homeshwarrao/casmi26-holdout-eval-s3 -p kaggle_pkg/out_holdout_eval_s3`. Verify: log has `[s3] ... covered`,
   `stage2_fwd_pop` ran, no `failed`; read `holdout_summary.json`.
6. Gate for v13: paired delta of `frag_analog_fwd_pop_s3` vs `frag_analog` (3-seed) 95% CI > 0 and weighted not below the
   v12-stack holdout figure. Then copy `ranker.txt` -> `ranker_pf3.txt`, `stage2_frag_analog_fwd_pop_s3.txt` ->
   `stage2_frag_analog_fwd_pop_pf3.txt` into `kaggle_pkg/artifacts/`, sync `code/`, set in `kaggle_pkg/kernel/casmi26-baseline.py`:
   `MODEL_FILE='fpnet2.pt,fpnet2_s1.pt,fpnet2_s2.pt'`, `MODEL_TYPE='2,2,2'`, `RANKER_FILE='ranker_pf3.txt'`,
   `STAGE2_MODEL='stage2_frag_analog_fwd_pop_pf3.txt'`, `FWD_TOPK=150`; push (T4 GPU; expect about 2 h: fp 3 models + fwd 150 + gen tier).
   Keep `GEN_TIER=True` (gen_tier2 SAFE) as in v12.

## If coverage is low
Re-run `kaggle_pkg/fwd_holdout_150` pointing `kernel_sources` at `homeshwarrao/casmi26-holdout-eval-s3` (its
`feats_holdout_pc_fp_oof.parquet` is the 3-seed OOF; the fwd script reads it), then re-run step 4 with the new fwd kernel as source.
(The fwd-150 kernel's source kernel is currently `homeshwarrao/casmi26-holdout-eval-pf2`; the eval-s3 kernel itself outputs
`feats_holdout_pc_fp_oof.parquet` when `SAVE_FEATS=True`, so the loop is closed.)

## Unverified
Nothing here has been executed: the kernel script passes a syntax check and its generated sub-script compiles, but it has not run on
Kaggle. Likeliest failure points: output file names inside the fwd-150 kernel (`fwd_holdout_top150.parquet`, produced by the same
sed rename as the top60 names) and the `fold` column surviving in the OOF table for `_labels` (it does in `pop_cv.py`).
