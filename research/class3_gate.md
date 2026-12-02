# Class-3 generated-candidate gate (gen_tier2)

Date 2026-11-12. Offline, light (pandas / small LightGBM). Code: `scripts/class3/gate_sim2.py` (simulation), `gate2_prep.py`, `gate2_match.py` (caches in `data/holdout_lenient/gate2/`), `scripts/baseline/gen_tier2.py` (deliverable), `scripts/class3/smoke_gen2.py` (check). Results: `data/holdout_lenient/gate2/gate_results*.csv`.

## Method (exact)
- Base = v7 stage-2 top-25 (`oof_stage2_frag_analog.csv`). The real merged top-25 is built per molecule: DB[:K] + inserted ik14s + rest of DB, deduplicated by ik14 (a generated structure equal to a DB entry moves it up).
- "Answer" follows the official metric: tautomer-canonical matching (match flags in `gate2_match.py`; DB answers are taken from the official per-molecule rr). 63 class-3 molecules and some class-1/2 molecules score through DB tautomers; the base reproduces 0.8451 / 0.6693 / 0.0408.
- Class 1/2 generated rows are unfiltered and stored once (`all` variant, used once, not three times); class 3 uses its strict / medium / lenient rows.
- Only the 12 best generated candidates by gen_score (plus the 12 best non-DB ones in the sim) are eligible.
- Thresholds are chosen by 5-fold CV on `fold`. Objective: medium weighted gain. Constraint: class-1 and class-2 delta >= tol on the training folds, otherwise insert nothing. Weights 0.28/0.20/0.52. CIs: class-stratified paired bootstrap over molecules (2000).

## Results (all out-of-fold, delta vs no generation)
| policy | d c1 | d c2 | d c3 str/med/len | W strict | W medium | W lenient | molecules with insertion | precision of inserted |
|---|---|---|---|---|---|---|---|---|
| always-insert (current: K=3 if confident else 2, g=3) | -0.0037 | -0.0050 | +.021/+.040/+.067 | +0.0087 [.0055,.0119] | +0.0189 [.0147,.0234] | +0.0329 [.0278,.0383] | 98% | 2.4% |
| rule gate, tol -0.002 (CV) | -0.0019 | -0.0014 | +.017/+.031/+.050 | +0.0078 [.0052,.0105] | +0.0151 [.0116,.0189] | +0.0249 [.0207,.0293] | 85% | 2.8% |
| **rule gate SAFE, tol -0.0005 (CV)** | -0.0005 | -0.0011 | +.012/+.022/+.039 | +0.0056 [.0033,.0081] | +0.0108 [.0076,.0142] | +0.0196 [.0157,.0239] | 32% | 5.4% |
| LightGBM verifier, tol -0.002 (nested CV) | -0.0010 | -0.0007 | +.014/+.030/+.059 | +0.0071 [.0043,.0101] | +0.0152 [.0110,.0195] | +0.0304 [.0249,.0359] | 52% | 6.6% |
| LightGBM verifier, tol -0.0005 | -0.0006 | -0.0003 | +.008/+.018/+.040 | +0.0037 [.0016,.0059] | +0.0090 [.0059,.0124] | +0.0204 [.0160,.0252] | 29% | 9.5% |

Always-insert reproduces the earlier upper bound (+0.0087 strict, +0.0189 medium) only after exact dedup and official matching; its class-1/2 cost is -0.0037 / -0.0050.

## Chosen policy: rule gate SAFE
- Insert only generated structures with best library-seed modified cosine `lib_s >= 0.8` and reachable by one modification step (`steps <= 1`). Take at most 3, ordered by gen_score, after DB top K (K = 3 if the DB leader is confident, else 2). If none qualifies, the list is untouched.
- Number of insertions per molecule: 0 to 3 (mean 0.7). Never rank 1.
- Other candidate evidence did not help in CV: fp_ll z-score, n_seeds, DB-seed score and relative fp_ll were not picked, and the DB-leader confidence only sets K. Rule thresholds had mostly the same CV choice in 4 of 5 folds (`lib_s` 0.7-0.8).
- The verifier uses molecule features too (leader lib_max, margin, analog hit mcos, number of explained hits, number of candidates). It gains at tol -0.002 but not at -0.0005, so the simple rule is shipped. `PROFILE='BALANCED'` in gen_tier2 is the tol -0.002 rule (K=3, g=3, steps <= 1, 85% of molecules inserted).

## Honest statement
- SAFE keeps about 58% of the always-insert medium gain, 64% of strict and 60% of lenient (+0.0056 / +0.0108 / +0.0196), with class 1 -0.0005 and class 2 -0.0011. Class 2 misses the -0.0005 target and class 3 loses about half of its gain.
- All CIs exclude zero, but they only cover the sampling noise of the holdout. They exclude generator drift between holdout and test.
- Risks on the real test:
  - Class 1/2 loss is estimated from ~370 and ~850 holdout molecules, so a loss of about -0.002 is within the noise on a public LB of ~125 molecules. The LB cannot confirm a gain of 0.005-0.01.
  - Real class-3 molecules may have fewer or more library analogs than the holdout variants. Strict is pessimistic for the lib_s gate. Lenient is optimistic, since oracle-filtered library seeds are the main source of gain.
  - Gate thresholds were tuned on the holdout folds with the v7 ranking. A different base ranker (fwd) changes class-1/2 losses slightly. The fwd ranking was not simulated, because the official-match DB answer for class 3 needs smiles that `oof_stage2_fwd.parquet` lacks.
- Checks: `gen_tier2.insert` run on the cached holdout lists gives class 1 delta 0.0000 and class 2 -0.0006 (simulation -0.0005 / -0.0011), DB top-2 is preserved, no duplicates. `generate()` ran on 5 molecules (60 s) and returns the gate columns lib_s, steps, gz, etc.
