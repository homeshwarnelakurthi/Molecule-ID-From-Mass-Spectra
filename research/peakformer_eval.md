# PeakFormer (fpnet2) in the full pipeline — honest holdout evaluation (2026-11-10)

## Setup

- Model: PeakFormer `fpnet2.pt` (fp_model2, d=384, 6 layers, 13.0 M params, best val Tanimoto 0.409 vs 0.266 for
  `fpnet.pt` type 1), trained on Kaggle GPU (`homeshwarrao/casmi26-train-fpnet2`, 30 epochs, 409 min) with
  `train_exclude_rows.npy` removed, so the holdout score is honest (class-2 / class-3 structures have **all** their
  spectra excluded by ik14, see validation_design.md).
- Availability: copied into the artifacts dataset `homeshwarrao/casmi26-baseline-artifacts` (dataset version =
  pinned; md5 `00f8f1d5f92c63615f7e72aa023206d5`). The prize-rule training code is in the same dataset:
  `code/fp_model2.py` + `training/train-fpnet2.py` (notebook), `training/kernel-metadata.json`,
  `training/train-fpnet2.log`, `training/summary.txt`.
- Code change: `fp_features.py` / `run_pipeline.py` accept a comma-separated `--model` / `--model-type` list plus
  `--model-weights` (ensemble = weighted mean of per-bit probabilities; single model behaves as before). The
  submission and eval notebooks take `MODEL_FILE`, `MODEL_TYPE` (strings), `MODEL_WEIGHTS`; the submission notebook also
  `RANKER_FILE`.
- Runs (Kaggle CPU, internet off, identical pipeline to v5: PubChem full, ±5 ppm, fp prefilter 4000, LightGBM ranker
  CV/OOF + refit, stage 2 frag/frag_analog/analog on top-300 CV + refit, official `score.py`):
  - `homeshwarrao/casmi26-holdout-eval` **v3**: `fpnet2.pt` (type 2) → `kaggle_pkg/out_holdout_eval_pf/`
  - `homeshwarrao/casmi26-holdout-eval-ens` **v1**: `fpnet2.pt,fpnet.pt` (types 2,1, equal weights) →
    `kaggle_pkg/out_holdout_eval_ens/`
  - reference (v5): `kaggle_pkg/out_holdout_eval_v2/`
- Paired comparisons: score.py's `--baseline` logic (per-structure official rr, class-stratified bootstrap of the
  0.28/0.20/0.52-weighted delta, 2000 draws) on the per-molecule files from the runs.

## Results (holdout, 1750 structures, weighted MRR)

| pipeline | weighted | class 1 | class 2 | class 3 |
|---|---|---|---|---|
| v5 first stage (fpnet) | 0.2823 | 0.8473 | 0.1466 | 0.0303 |
| v5 + stage 2 frag_analog (submitted) | 0.3509 | 0.8496 | 0.4543 | 0.0426 |
| **PeakFormer first stage** | **0.3499** | 0.8349 | 0.4997 | 0.0311 |
| PeakFormer + stage 2 frag | 0.3672 | 0.8313 | 0.5892 | 0.0318 |
| **PeakFormer + stage 2 frag_analog (v6)** | **0.3902** | 0.8465 | 0.6654 | 0.0387 |
| PeakFormer + stage 2 analog | 0.3768 | 0.8411 | 0.6107 | 0.0368 |
| ensemble first stage | 0.3412 | 0.8248 | 0.4642 | 0.0335 |
| ensemble + stage 2 frag_analog | 0.3877 | 0.8452 | 0.6516 | 0.0398 |

Per class × source (PeakFormer first stage → + stage 2 frag_analog): 1/np_ex 0.937 → 0.965, 1/public 0.811 → 0.819,
2/e180 0.552 → 0.728, 2/np_ex 0.479 → 0.642, 2/public 0.305 → 0.429, 3/e180 0.003 → 0.003, 3/np_ex 0.047 → 0.054,
3/public 0.041 → 0.052. Recall in pool: class 1 0.978, class 2 0.922 (v5: 0.881 — the better fingerprint also makes
the fp prefilter keep more true answers; 2/e180 0.885 → 0.963), class 3 0 (by construction).

### Paired comparisons (delta weighted, 95 % CI)

| comparison | delta | 95 % CI | per class (c1 / c2 / c3) |
|---|---|---|---|
| (a) PeakFormer first stage vs v5 first stage | **+0.0676** | [+0.0588, +0.0768] | −0.012 / +0.353 / +0.001 |
| (b) PeakFormer + stage 2 vs v5 (+ stage 2) | **+0.0393** | [+0.0308, +0.0479] | −0.003 / +0.211 / −0.004 |
| stage 2 frag_analog vs PeakFormer first stage | +0.0403 | [+0.0332, +0.0476] | +0.012 / +0.166 / +0.008 |
| frag_analog vs frag (on PeakFormer) | +0.0230 | [+0.0167, +0.0295] | |
| (c) ensemble first stage vs PeakFormer first stage | −0.0087 | [−0.0155, −0.0020] | −0.010 / −0.036 / +0.002 |
| (c) ensemble + stage 2 vs PeakFormer + stage 2 | −0.0025 | [−0.0082, +0.0026] | −0.001 / −0.014 / +0.001 |
| ensemble + stage 2 vs v5 | +0.0368 | [+0.0292, +0.0441] | |
| PeakFormer first stage (no stage 2) vs v5 + stage 2 | −0.0010 | [−0.0108, +0.0088] | |

Per-source deltas for (b): 1/np_ex +0.009 (SE 0.017), 1/public −0.006 (0.011), 2/e180 +0.283 (0.019),
2/np_ex +0.019 (0.026), 2/public +0.046 (0.019), 3/e180 −0.003 (0.003), 3/np_ex +0.008 (0.012), 3/public −0.007
(0.005). No class/source drops by more than its own 1 SE (validation_design.md veto rule satisfied).

## Interpretation

- The gain is almost entirely class 2, and mostly the e180 source (same timsTOF instrument as the train spectra,
  structures with no public spectrum): first-stage 2/e180 MRR 0.078 → 0.552. It is not only e180: 2/public +0.069 and
  2/np_ex +0.042 first stage. Class 3 is unchanged (≈0.03–0.04): the better fingerprint cannot help when the answer is
  not in any candidate pool.
- Stage 2 still adds +0.040 on top of the PeakFormer first stage, but less than on v5 (+0.069): part of what the
  fragment/analog features recovered is now already in the fingerprint score.
- (c) Equal-weight probability averaging with the old model is worse at first stage and indistinguishable after
  stage 2 → not used. (Adding both fp_ll columns as separate ranker features was not tried: it needs ranker/stage-2
  feature-list changes and the old model is clearly dominated.)
- Caveat: class 2 is 20 % of the weight and the holdout's class-2 mix (600 of 846 are e180) may not match the test;
  the e180 gain may transfer less to test class-2 structures from other instruments. The LB is the check.

## Runtime (Kaggle CPU, 4 cores; two eval kernels ran concurrently, so every stage was ~1.5× slower than the v5 eval)

- PeakFormer CPU inference is negligible (locally ~10 ms per spectrum, ~70 ms per molecule). `fp_features` took
  1780 s for 1750 molecules (v5 eval: 1083 s with fpnet on a less loaded machine; ensemble 1834 s); the time is
  dominated by PubChem window fingerprinting, not the model. No GPU needed.
- Eval totals: PeakFormer 145 min, ensemble 143 min (v5 eval 95 min).

## v6 submission notebook (prepared, NOT submitted)

- `kaggle_pkg/kernel/casmi26-baseline.py`: `MODEL_FILE='fpnet2.pt'`, `MODEL_TYPE='2'`, `RANKER_FILE='ranker_pf.txt'`,
  `STAGE2_MODEL='stage2_frag_analog_pf.txt'` (K=300). New artifacts (fitted on all holdout molecules in
  holdout-eval v3): `ranker_pf.txt`, `stage2_frag_analog_pf.txt`, `stage2_frag_pf.txt`; the v5 files (`ranker.txt`,
  `stage2_frag_analog.txt`, `fpnet.pt`) are kept unchanged so v5 stays reproducible.
- Pushed as `homeshwarrao/casmi26-baseline-v1` **version 6** — see the status line below.
- **Status: v6 ran COMPLETE on the visible test** (19.3 min total; log: `fingerprint model(s): [('fpnet2.pt', 2, 1.0)]`,
  `stage 2 (stage2_frag_analog_pf.txt, 45 features): 120000 top-300 candidates, 400 molecules`, `stage 2 done in
  312s`, no "WARNING: stage 2 failed", `submission ok: 400 molecules`). `submission.csv`: 400 unique molecules, 25
  guesses each, no placeholders; top-1 identical to v5 for 44.8 % of test molecules. Local copy:
  `kaggle_pkg/out_v6/`. **Not submitted** — submit version 6 of `homeshwarrao/casmi26-baseline-v1` when ready.
