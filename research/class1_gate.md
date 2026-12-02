# Class-1 gate: library order vs ranker (v2)

Date 2026-11-09. CPU only, no Kaggle pushes.

- Code: `scripts/baseline/gate.py` holds the rules, the molecule features and a submission CLI.
- Analysis scripts are in the session scratchpad: `gate_analysis.py` and `safe.py`.
- Inputs:
  - `data/work/holdout/feats_holdout_pc_fp_e3_oof.parquet` (`model_score` is the OOF v2 score);
  - `data/holdout/solution_meta.csv`.

## Bottom line

**No gate improves class 1 without paying for it on class 2.** The library-vs-ranker gap on class 1 comes from molecules whose library evidence looks exactly like the analog hits found on class 2.

- In the holdout, 47% of class-2 molecules have a lib_max ≥ 0.7 hit to a *different* structure. Their lib_max reaches above 1.0.
- On the test instrument (timsTOF, the np_ex source), lib beats v2 on only 6 of 71 class-1 molecules.
  - Those 6 have L1 between 0.42 and 0.92 and no top-1/top-2 gap.
  - The 289 timsTOF class-2 molecules that lib-first would hurt cover the same feature range.
- Chosen rule: the **class-2-safe hinge** `score = model_score + 1.0·max(lib_max − 0.8, 0)`. This is `gate.DEFAULT`.
  - Its effect is real but tiny: class 1 +0.007, class 2 −0.002.
  - Expected LB change is about +0.0003, far below LB noise (SD about 0.037).
  - **It is not worth a submission on its own.** It can ride along with the next real change.

## Setup

- **Ranks.** Each candidate list is sorted by score with ik14 deduplicated. The reciprocal rank (RR) is set to 0 beyond rank 25.
- **Baselines.** v2 class 1 = 0.7595 and lib class 1 = 0.8115. These match `headroom_and_probes.md` §1.
- **Selection.** Parameters were chosen on `split=='dev'` (1,223 molecules) with 5-fold CV over the holdout `fold` column:
  - for each fold, the parameter was picked on the other 4 dev folds and applied to that fold;
  - the lockbox (527 molecules) was scored once, with the parameter chosen on all of dev.
- **Objective.** Class-weighted MRR with weights 0.28/0.20/0.52 (scenario C), unless stated otherwise.
- **CIs.** Paired bootstrap over molecules, 2,000 resamples, 95%.

Families tried (all score-level, so they plug into the usual sort → dedup → top 25):

| family | definition | grid |
|---|---|---|
| promote(k, τ) | Library top-k (`rank.score_rule 'lib'`) with lib_max ≥ τ go first, in lib order. The rest follow in v2 order. | k ∈ {1,2,3}, τ 0.50–1.20 |
| lib1first | promote(1, τ=0+) is always on: the lib top-1 goes to rank 1 whenever it has any library hit | – |
| blendz(w) | z(model_score) + w·z(lib_max), z-scored within the molecule | w 0.1–3 |
| hinge(w, τ) | model_score + w·max(lib_max − τ, 0) | w 0.25–64, τ 0.6–1.0 |
| hand rules | lib1first only if L1 ≥ τ AND (gap12 ≥ g, or lib top-1 is in v2 top 5/25, or lib top-1 = v2 top-1) | τ 0.6–1.2, g ∈ {.02,.05,.1} |
| learned gate | Logistic regression (C = 0.3) or LightGBM (4 leaves, 150 trees) on 14 molecule features, deciding lib1first vs v2. Label = sign(ΔRR), weight = \|ΔRR\|. Out-of-fold. | – |

The learned-gate features are:
- library scores: L1, L2, gap12, the number of hits ≥ 0.7 and ≥ 0.9;
- agreement between the lib top-1 and v2: agreement flag, log v2 rank of the lib top-1, v2 score margin, v2 deficit of the lib top-1;
- query and candidate counts: n_spec, has_pos, has_neg, log n_cands, log lib_n of the lib top-1.

CV picks:
- promote → k1 τ = 0.90 in every fold, and k3 τ = 0.90 when k is free;
- blendz → w = 0.1 in every fold, which is the lower edge of the grid;
- hinge → w = 64, τ = 0.9;
- hand rule → L1 ≥ 0.90 & gap ≥ 0.02.

In the logistic gate, the largest coefficients are the v2 deficit of the lib top-1 (−0.59), gap12 (+0.33), n_hits07 (+0.30) and has_neg (−0.30).

## Results: paired Δ vs v2 (95% CI)

Dev means out-of-fold. Lock means the lockbox, scored once.

| rule | c1 dev | c1 lock | c1 timsTOF dev / lock | c2 dev | c2 lock | weighted dev | weighted lock |
|---|---|---|---|---|---|---|---|
| lib (reference) | +.047 [.007,.089] | +.063 [.012,.113] | +.066 / +.038 | −.252 | −.271 | −.037 | −.037 |
| lib1first (always) | +.066 [.034,.098] | +.074 [.030,.123] | +.055 / +.024 | **−.096** [−.111,−.082] | **−.095** | −.001 | +.003 |
| promote k1 τ.90 (CV) | +.039 [.015,.064] | +.005 [−.015,.026] | +.010 / .000 | **−.018** [−.026,−.011] | **−.015** [−.024,−.006] | +.007 [.000,.013] | −.002 [−.008,.006] |
| promote k≤3 τ.90 (CV) | +.042 | +.007 | +.010 / +.006 | −.022 | −.017 | +.007 | −.001 |
| blendz w=0.1 (CV) | +.074 [.048,.102] | +.078 [.036,.123] | +.059 / +.014 | **−.073** [−.087,−.059] | **−.073** | +.005 | +.009 [−.004,.024] |
| hinge w64 τ.9 (CV) | +.037 | +.011 | .000 / +.006 | −.015 | −.014 | +.007 | +.001 |
| hand rule (CV) | +.028 | +.005 | .000 / .000 | −.013 | −.014 | +.005 | −.001 |
| LR gate (OOF) | +.042 | +.072 [.033,.117] | +.040 / .000 | −.023 | **−.030** [−.045,−.017] | +.007 | +.016 [.003,.031] |
| LGBM gate (OOF) | +.043 | +.060 | +.030 / .000 | −.018 | −.022 | +.008 [.001,.016] | +.014 [.003,.028] |
| **hinge w1 τ.8 (class-2-safe, chosen)** | +.008 [.002,.016] | +.005 [−.002,.015] | .000 / +.006 | **−.002** [−.005,−.000] | **−.001** [−.003,.000] | ≈ +.002 | ≈ +.001 |

The chosen rule was selected by CV as the largest class-1 gain subject to a class-2 Δ ≥ −0.002 on the training folds. It picked hinge w1 τ.8 in 3 of 5 folds and w2 τ.85 in the other 2. Relaxing the class-2 floor to −0.005 picks hinge w2 τ.8: class 1 +0.013 and class 2 −0.0045 [−0.008, −0.002] over the whole holdout.

Notes on the table:
- Every gated rule except the chosen one is still 0.04–0.06 *below* lib on class 1 for timsTOF (np_ex).
- lib1first and blendz close the gap to lib. They do it only by giving up 0.07–0.10 on class 2.

### By source (whole holdout, Δ vs v2)

| rule | c1 public (n=300) | c1 np_ex (71) | c2 public (150) | c2 np_ex (96) | c2 e180 (600) |
|---|---|---|---|---|---|
| lib1first | +.074 | +.045 | −.105 | −.225 | −.073 |
| promote k1 τ.90 (CV) | +.032 | +.007 | −.004 | −.043 | −.016 |
| blendz w=0.1 | +.082 | +.046 | −.080 | −.183 | −.054 |
| LR gate | +.057 | +.028 | −.037 | −.079 | −.014 |
| LGBM gate | +.055 | +.021 | −.036 | −.065 | −.008 |

Almost all of the class-1 gain is on the **public QTOF** source. The test is timsTOF, where the gain shrinks to 0–0.01 for any rule that keeps class 2 near zero.

### Trade-off and break-even

The full trade-off is computed in `safe.py`. For each fixed configuration on the timsTOF subset, the break-even class-share ratio is s1/s2 ≥ −Δc2/Δc1.

| configuration (timsTOF subset) | Δc1 | Δc2 |
|---|---|---|
| promote k1 τ.90 | +.007 | −.020 |
| lib1first | +.045 | −.094 |
| blendz 0.1 | +.046 | −.072 |
| hinge w1 τ.8 | +.002 | −.0004 |

LB-calibrated expectation (s1 ≈ 0.19 from the lib/v2 LB inversion, `BEFORE_MODELLING.md`):
- **If class-2 MRR on the test is as low as the LB suggests** (s2·m2 ≈ 0.01), class-2 losses scale with what v2 earns there. The best aggressive rule (promote k2 τ.55 or blendz 0.1) then gives **+0.006 LB**.
- **If test class 2 behaves like the holdout** (s2 = 0.20, m2 = 0.25), the same rules give **−0.006 to −0.007**.
- The safe hinge gives +0.0003 in both cases.

Either way, the expected change is below one LB SD.

## Why the gate cannot work with these features

- **Class 2 has strong analog library hits.** Median best lib_max is 0.65 on class 2 and 0.97 on class 1. The upper quartiles overlap: the 75th percentile is 0.89 for class 2 versus 1.00 for class 1.
- **v2 already uses these features.** The ranker sees lib_max, lib_gap, lib_max_rank and mol_lib_best. What remains is mostly noise in the overlap region.
- **The timsTOF class-1 headroom is 6 molecules out of 71** (np_ex). Their lib top-1 is v2 rank 2–4 in four cases, and they all have L1 < 0.92. That region contains about 30 timsTOF class-2 molecules where v2 is already right at rank 1 and the lib top-1 sits at v2 rank 2–3.
- **The oracle max(v2, lib) of about 0.837 is not reachable** without a feature that tells "same compound" from "close analog". Candidates for that feature:
  - spectral entropy / matched-peak count;
  - precursor-aware cosine;
  - a lib-vs-analog structural check, such as the Tanimoto between the lib top-1 and the fingerprint-model prediction.

  This belongs in the ranker features, not in a post-hoc gate.

## Usage

```
python -I scripts/baseline/gate.py --feats <feats_with_model_score.parquet> --out sub.csv --queries <test.parquet>
    [--rule hinge --w 1 --tau 0.8]        # default (class-2-safe)
    [--rule promote --k 1 --tau 0.9]      # CV choice under 0.28/0.20 weights; hurts class 2 by about 0.02
    [--rule blendz --w 0.1]               # biggest class-1 gain; class 2 −0.07
    [--rule model]                        # plain v2
```

In Python: `gate.gate_score(F)` returns the per-row final score, using `DEFAULT` unless overridden. `gate.write_submission(F, score, path, molecule_ids)` writes the submission.

The CLI was checked on the holdout. It reproduces class 1 = 0.766 / class 2 = 0.281, against 0.766 / 0.282 from the analysis. The 0.001 difference comes from tie handling.

`run_pipeline.py` was not edited. To plug the gate in, set `score = gate.gate_score(F)` where it now sets `score = F.model_score` (line 44).
