# Class 3: next lever after the v12 SAFE gate

Date 2026-11-14. Local CPU only, no Kaggle pushes, no edits to existing scripts or `kaggle_pkg/`.
Code (new): `scripts/class3/next_explore.py`, `next_policy.py`, `next_genrank.py`. Caches / logs: `data/holdout_lenient/gate2/` (`next_policy_ext.log`, `next_genrank.csv`, `next_mol_p_ext.parquet`).
Method, matching, weights (0.28/0.20/0.52), folds and the paired class-stratified bootstrap are those of `research/class3_gate.md` (same `gate_sim2.py` units: exact merged top-25 lists, official-match answers).

## 1. Where the headroom is

Generated list (gen_score order, `gen_agg.parquet`, ~200 candidates per molecule), class 3, 533 molecules:

| variant | answer generated | gen-rank <=1 / 3 / 10 / 25 | standalone MRR@25 | answer is 1-step / 2-step edit |
|---|---|---|---|---|
| strict | 19.9% | 6.0 / 8.8 / 13.0 / 15.2 % | 0.0804 | 81 / 25 |
| medium | 34.1% | 11.3 / 16.7 / 22.0 / 24.4 % | 0.1469 | 154 / 28 |
| lenient | 45.2% | 18.8 / 26.6 / 32.7 / 36.0 % | 0.2353 | 218 / 23 |

If every class-3 molecule showed its generated list from rank 1, class 3 would gain 0.080 / 0.147 / 0.235 (x0.52 weight = +0.042 / +0.076 / +0.122 weighted). v12 SAFE realises only +0.012 / +0.022 / +0.039 of class 3 (about 15%) because the gate must never hurt class 1/2 and inserts at most 3 rows after the DB top 2-3. The loss is a detection problem (which molecules are class 3), not a generator-quality problem.

## 2. Result A (recommended): class-3 detector + position-adaptive insertion

For each molecule, an out-of-fold LightGBM P(class 3) (metric-weighted: sample weights SH[c]/n_c so it estimates the weighted class-3 probability). Molecules with p >= t get the top-g generated rows inserted after DB rank K (K = 2, g = 5 selected); all other molecules keep the SAFE rule unchanged.

Detector features (all available at test time after stage 2): first-stage top-5 model scores and gaps, leader lib_max / fp_ll / fp_cos / pubchem-train-coconut-lotus flags, analog-hit stats, generated-list stats (best lib_s, number of lib_s >= 0.8, 1-step candidates, best fp_ll gap to the DB leader, top gen z-score), query mass and number of spectra, and the stage-2 era evidence for DB ranks 1 and 2: fragment explanation (frag_ei, frag_score, frag_top10), analog Tanimoto (an_tc_w, an_tc_max), ICEBERG and GLACIER cosine, popularity, plus the best fwd cosine over the top 60.

| detector | OOF AUC class 3 vs rest | vs class 2 |
|---|---|---|
| first-stage + generated-list features only | 0.779 | 0.739 |
| + stage-2 / forward-model / popularity evidence on DB leaders | **0.829** | **0.797** |

Median p by class (ext): class 1 0.13, class 2 0.32, class 3 0.75. At t = 0.51 the rule fires for 10% of class 1, 31% of class 2 and 76% of class 3 molecules.

5-fold CV (thresholds chosen on training folds under a class-1/2 delta tolerance, then applied to the held-out fold), deltas vs no generation, W = weighted gain:

| policy | d c1 | d c2 | d c3 str/med/len | W strict | W medium | W lenient |
|---|---|---|---|---|---|---|
| SAFE (v12) | -0.0005 | -0.0011 | +.012/+.022/+.039 | +0.0056 | +0.0109 | +0.0199 |
| **adaptive, tol -0.002** | -0.0014 | -0.0016 | +.021/+.044/+.074 | +0.0102 [.0068,.0137] | +0.0220 [.0173,.0268] | +0.0378 [.0321,.0439] |
| adaptive, tol -0.005 | -0.0024 | -0.0070 | +.023/+.051/+.088 | +0.0097 | +0.0245 | +0.0438 |
| adaptive without stage-2 evidence, tol -0.002 | -0.0023 | -0.0022 | +.017/+.035/+.064 | +0.0077 | +0.0169 | +0.0320 |

Paired gain of adaptive (tol -0.002) over SAFE: **strict +0.0047 [+0.0022, +0.0074], medium +0.0111 [+0.0078, +0.0148], lenient +0.0179 [+0.0138, +0.0225]**. So it roughly doubles the SAFE gain at a class-1/2 cost of about -0.001 more. Selected parameters were K = 2, g = 3-8, t = 0.51-0.65 in all five folds (stable). The in-sample best under the same tolerance is t = 0.5123, K = 2, g = 5 (d1 -0.0017, d2 -0.0019, W medium +0.0228).
Aggressive policies (K = 0, g = 3, t = 0.65) reach W medium +0.033 but cost class 1 -0.019 and class 2 -0.043 in sample: not recommended, and the public LB (~125 molecules) could not tell a +0.02 gain from the class-2 loss.

Compute: no Kaggle GPU. At test time it is a CPU step after stage 2 and gen_tier2 (needs the stage-2 feature table, the forward-model and popularity columns, and the gen_tier2 pool, which the v11/v12 pipeline already produces). The detector (LightGBM, a few hundred trees) is fitted locally in seconds on the holdout tables; the training script must go into the code dataset (prize rule: build code for every weight). It should be refitted on the v13 holdout tables (3 seeds, fwd top 150) before use, since score distributions shift slightly. One holdout re-simulation (CPU, local, ~5 min) gives the final t, K, g.

## 3. Result B (negative): learned ordering of the generated list

LightGBM LambdaRank on the ~200 generated candidates (OOF by fold, trained on medium rows) with lib_s / fp_ll / n_seed / steps / z-scores / rank features, with and without modification type and RDKit descriptors, standalone MRR@25:

| variant | gen_score (current) | LGB base features | LGB + mod type + descriptors |
|---|---|---|---|
| strict | 0.0810 | 0.0695 | 0.0724 |
| medium | 0.1480 | 0.1359 | 0.1431 |
| lenient | 0.2371 | 0.2171 | 0.2150 |

Paired MRR difference (ext - current): strict -0.0086 [-0.018, -0.0003], medium -0.0049 [-0.019, +0.008], lenient -0.0221 [-0.040, -0.004]. The hand-weighted gen_score (CV-fitted before) is already as good as a learned ranker on these features; recall@25 only moves 0.246 -> 0.259 (medium). No gain here, so the existing generated ordering stays.

## 4. Ranked recommendation

1. **Adaptive class-3 detector + insertion (Result A).** Expected +0.005 to +0.011 over v12 on the holdout (strict to medium), 0 GPU. Do it with the v13 artifacts (refit the detector on the 3-seed / fwd150 holdout tables, re-run `next_policy.py --ext`, then ship detector + rule as a gen_tier3 step).
2. **Forward-model cosine for the generated candidates** (not tested here, no data). Forward cosine is the strongest DB-candidate feature (v10). Scoring the top 12 generated rows per molecule with ICEBERG/GLACIER would give the generated list the same evidence, and also the detector. Rough cost from `runtime.json`: 27.7 s per 1k predictions, ~1.8 jobs per row, so the holdout (1,750 x 12 = 21k rows) is about 20 min and the test (400 x 12) about 5 min on a T4, plus a stage-2-style refit. Worth a probe after (1), because standalone generated MRR 0.147 is bounded by recall 34% and rank-1 only 11%.
3. Not worth it: another learned ordering of the generated list (Result B); inserting above DB rank 1 (K = 0) for a broad set of molecules; wider generated pools (recall at gen-rank 100 is 30.4% vs 24.4% at 25 and 34.1% overall, so the pool is not the limit).

## 5. Honest caveats

- All numbers are holdout CV: the CIs cover sampling noise only. Thresholds were chosen on the same holdout folds (nested in the 5-fold choice, but the detector's OOF probabilities for training folds came from models that saw the test fold: a small optimism).
- Class-3 generation features come from the `medium` variant (oracle removal of Tc >= 0.85 neighbours); class 1/2 use unfiltered generation. Real class-3 molecules sit between strict and lenient. The strict row (+0.0047 over SAFE) is the pessimistic estimate.
- The detector's class prior is the metric's class weights, not the test class mix; if the real test class-3 share differs, t shifts. A p-threshold on rank (fraction of molecules) would be safer.
- The public LB (~125 molecules) cannot verify a +0.005-0.01 gain; the 69% private part is where it shows.
