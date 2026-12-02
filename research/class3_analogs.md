# Class 3 via analogs: modified-cosine analog search, analog features and candidate generation

Date 2026-11-09. CPU only, run locally on samples. The full-holdout run is on Kaggle (§6).

- Code is in `scripts/class3/`. Data and outputs are in `data/holdout_lenient/`. Holdout variants are defined in `research/class3_holdout.md`.
- The FP model is `data/work/holdout/fpnet_e3.pt`, which has the same md5 as `holdout2/fpnet.pt` and as `kaggle_pkg/artifacts/fpnet.pt`.

## Bottom line

1. **Analog generation recovers a large share of class-3 answers when analogs exist.**
   - Sample: 300 class-3 molecules.
   - The exact answer (InChIKey14) is generated for **46% (lenient), 36% (medium) and 20% (strict)** of molecules.
   - About 240 candidates are generated per molecule (median).
   - Ranked among the generated candidates (score = fp log-likelihood + analog-seed evidence, weights chosen by 5-fold CV), MRR@25 is **0.228 / 0.150 / 0.079**. Top-1 is 17.7% / 11.3% / 5.7%.
   - On np_ex, the timsTOF NP source and the most test-like: recall is **67% / 67% / 44%** and MRR **0.37 / 0.32 / 0.18**.
   - On e180 (drug-like Enveda library compounds): recall is about 5% and MRR about 0.02.
   - These fall within the 0.2–0.4 class-3 MRR range that top LB teams must be reaching.
2. **The generated block must be inserted, not merged on fp log-likelihood alone.** Ranked on plain fp_ll against the DB pool, generated answers drown: merged MRR is 0.05 / 0.04 / 0.03. The analog evidence (seed modified cosine) is what puts them on top.
   - The best simple policy is to insert the top-g generated candidates after a gated DB top-k (§5).
   - It gives **+0.03 weighted on medium** and +0.06 on lenient, after paying −0.02 on class 1 and −0.04 to −0.05 on class 2.
   - A learned ranker over DB and generated rows together should do better (recommended next step, §7).
3. **Analog features are a big lever for class 2. This is the largest single finding.**
   - Feature: `an_tc_w = max over the top-10 modified-cosine library hits of mcos·Tanimoto(candidate, hit)`.
   - Within-molecule **AUC on class 2 is 0.956**, against 0.906 for the v2 ranker score, 0.81 for fp_ll and 0.49 for lib_max.
   - Adding it to the ranker score, `z(model_score) + w·an_tc_w` with w = 16 picked by 5-fold CV, lifts **class-2 MRR from 0.133 to 0.413** on 300 class-2 molecules. By source: e180 0.073 → 0.420, public 0.218 → 0.334, np_ex 0.397 → 0.470.
   - Class 1 drops by 0.016, which a learned ranker should avoid (lib_max separates class 1).
   - Weighted (0.28/0.20/0.52) the change is **about +0.05 even without class 3**.

## 1. Analog library search (`scripts/class3/analog.py`)

**Library.** The lenient holdout library (`data/work/holdout_lenient`) is used, capped at 6 spectra per (structure, polarity) with timsTOF spectra preferred. That gives 1.52M spectra and 271k structures.

**Per query spectrum:**
1. Prefilter: fragment + neutral-loss binned cosine (0.01 Da bins, query smeared ±1 bin) by sparse matmul against all library spectra of the same polarity. **Precursor mass is not used.**
2. Rescore the top 300 with an exact greedy **modified cosine**: a peak pair matches directly or shifted by the precursor difference, with a tolerance of 0.011 Da. Also record the matched-peak count and the plain cosine.
3. Aggregate per library structure (max over query × library spectra) and keep the top 150 per molecule.

**Annotations.**
- `dM = M_query − M_struct`.
- `mod` lists every modification whose mass matches dM within max(3 mDa, 10 ppm). The table holds about 400 rows:
  - single steps ±O, ±CH2, ±H2O, ±H2, ±CH2O, ±C2H2O, ±hexose, ±deoxyhexose, ±pentose, ±glucuronide, ±C5H8, ±SO3, ±CO2, ±CO, ±C2H4, ±malonyl, ±coumaroyl, ±caffeoyl, ±feruloyl, ±galloyl, ±O2;
  - all two-step combinations of the small ones, including dM = 0 isomerisations such as −O+O;
  - glycoside ± small.

**Speed:** 0.26 s per molecule on one local core, so 462 s for all 1,750 holdout molecules. The output is `analog_hits_all.parquet`.

**Hit quality.** Median Tc(top-1 hit, answer) and the share of molecules with any top-10 hit at Tc ≥ 0.5:

| class / variant | Tc of top-1 hit to answer (median) | any top-10 hit with Tc ≥ 0.5 | top-1 dM explained by a mod |
|---|---|---|---|
| 1 | 0.81 | 79% | 69% |
| 2 | 0.45 | 68% | 38% |
| 3 lenient | 0.51 | 68% | 50% |
| 3 medium | 0.47 | 65% | 43% |
| 3 strict | 0.40 | 54% | 38% |

## 2. Analog features for existing candidates (`scripts/class3/analog_auc.py`)

Per candidate, using the top-10 hits:
- `an_tc_max = max Tc(cand, hit)`;
- `an_tc_w = max mcos·Tc`;
- `an_tc_mod`: the same, restricted to hits whose dM is explained by a mod;
- `an_tc_avg`: the mcos-weighted mean Tc.

Sample: 150 class-1 and 300 class-2 molecules, candidates from `feats_holdout_pc_fp_oof.parquet`.

**Within-molecule AUC (true answer vs decoys):**

| feature | class 1 | class 2 |
|---|---|---|
| model_score (v2 OOF) | 0.997 | 0.906 |
| fp_ll | 0.832 | 0.809 |
| lib_max | 0.952 | 0.494 |
| an_tc_max | 0.938 | **0.956** |
| an_tc_w | 0.938 | **0.956** |
| an_tc_avg | 0.925 | 0.953 |
| an_tc_mod | 0.928 | 0.828 |

**MRR with z(model_score) + w·an_tc_w.** w is chosen by 5-fold CV on the holdout `fold` column, with objective 0.28·c1 + 0.20·c2. It picked w = 16 in every fold.

| | base | CV |
|---|---|---|
| class 1 | 0.871 | 0.855 (np_ex 0.967 → 0.933, public 0.847 → 0.835) |
| class 2 | 0.133 | **0.413** (np_ex 0.397 → 0.470, public 0.218 → 0.334, e180 0.073 → 0.420) |

How to read this:
- **It is not a leak through the answer.** Class-2 answers have zero spectra in the library, and the share of class-2 answers with a Tc = 1 hit is 0% for e180 and np_ex (12% on public: same-skeleton, different-ik14 entries, which are also available at test time).
- **The signal is structural-family consistency.** The modified-cosine neighbours of an unpopular Enveda compound are its library siblings from the same chemical series. The v2 ranker only sees same-mass library cosine (lib_max), which is uninformative on class 2 (AUC 0.49).
- **Caveat:** the e180 gain depends on the test's class-2 molecules having library siblings, like the e180 holdout does. Confirm with one LB probe.

## 3. Candidate generation (`scripts/class3/reactions.py`, `generate.py`)

**Seeds, per molecule.**
- **Library seeds:** up to 10 top modified-cosine hits per variant, after the variant's oracle filter. Each hit is paired with every modification that explains its dM (≤ 2 steps, ≤ 6 per hit). dM ≈ 0 hits get the isomerisations −O+O, −CH2+CH2 and −H2+H2.
- **Database seeds:**
  - for each of the 42 signed single-step modifications X, the top 3 structures of the seed pool at mass M − Δ(X) ± 5 ppm, ranked by fp log-likelihood under the query's predicted fingerprint;
  - plus the top 5 at the query mass M, which get the isomerisations.
  - The seed pool is holdout2 `cands` (train + COCONUT + LOTUS, 713k, precomputed Morgan FPs) plus the lenient-library structures (+6.7k).

**Reactions.** There are 40 RDKit reaction-SMARTS families, applied at every matching site (removals before additions):
- aromatic/aliphatic hydroxylation, deoxygenation and epoxidation;
- O-, N- and C-methylation and demethylation, and methyl → ethyl;
- hydration and dehydration;
- C=C and C=O reduction, and dehydrogenation (C–C → C=C, CH–OH → C=O);
- methoxylation and hydroxymethylation;
- O- and N-acetylation and deacetylation;
- O-glycosylation and deglycosylation with hexose, deoxyhexose, pentose (pyranose and furanose) and glucuronide;
- prenylation (C- and O-), sulfation, carboxylation and decarboxylation, formylation;
- malonyl, coumaroyl, caffeoyl, feruloyl and galloyl esters, and their removal.

Products are sanitised, kept if the neutral mass is within 10 ppm of M, and deduplicated by InChIKey14. Generation is capped at 400 products per (seed, modification).

**Scoring.** score = fp_ll + w1·log(1 + n_distinct_seeds) + w2·(best library-seed mcos) + w3·(best DB-seed fp z-score) − w4·(steps − 1).
- The CV pick is (20, 120, 0, 10), so library-seed evidence dominates. The grid edge for w2 was reached; larger values are untested.
- The variant oracle filter drops seeds with Tc ≥ 0.85 (medium) or ≥ 0.70 (strict) to the answer, and any seed equal to the answer.

**Speed:** 4.3 s per molecule on one core (median 3.5 s; glycosides up to about 12 s).

### Results (300 class-3 molecules, `gen_c3_eval.csv`)

| | lenient | medium | strict |
|---|---|---|---|
| recall: answer generated | **0.460** | **0.360** | **0.203** |
| … from library seeds / from DB seeds | 0.333 / 0.343 | 0.223 / 0.267 | 0.123 / 0.147 |
| generated per molecule (median / mean) | 239 / 425 | 211 / 383 | 208 / 359 |
| MRR within generated, fp_ll only | 0.077 | 0.067 | 0.048 |
| **MRR within generated, CV weights** | **0.228** | **0.150** | **0.079** |
| top-1 / top-25 (CV) | 0.177 / 0.370 | 0.113 / 0.253 | 0.057 / 0.160 |
| merged with the DB pool on plain fp_ll (with the extra lenient/medium analog competitors) | 0.051 | 0.041 | 0.032 |
| np_ex (n = 48): recall / MRR | 0.67 / 0.37 | 0.67 / 0.32 | 0.44 / 0.18 |
| public (n = 169): recall / MRR | 0.60 / 0.29 | 0.43 / 0.16 | 0.22 / 0.08 |
| e180 (n = 83): recall / MRR | 0.05 / 0.02 | 0.05 / 0.02 | 0.04 / 0.02 |

**Which edits recover the answer.** Single ±O and ±CH2 dominate, then ±H2, then the isomerisations −O+O and −H2+H2, then glycosides. Under strict, the isomerisations of same-mass DB structures matter most.

## 4. Runtime for the hidden test (400 molecules, 9 h limit)

| stage | time |
|---|---|
| library matrices: fragment + neutral-loss CSR, capped | about 15 s load, about 2–3 GB RAM |
| analog search | about 0.3 s/molecule → about 2 min |
| generation | 4.3 s/molecule/core locally; 0.9 s/molecule on Kaggle (4 shards, measured on 1,750 molecules) → about 2–8 min for 400 molecules |
| scoring generated candidates with the existing FP model | negligible |
| analog features for DB candidates (Tanimoto against 10 hits) | negligible; candidate FPs are already computed in fp_features |

The total is under 15 minutes of extra wall time on a 4-core Kaggle CPU. The full 1,750-molecule holdout ran end to end in 14.7 min, library build included.

## 5. Integration (simulated with `policy_sim.py` / `gate_sim.py`)

**Simulation setup.**
- The final list is DB[:k] + GEN[:g] + DB[k:], truncated to 25.
- Class-1/2 ranks come from the v2 OOF ranking on the whole holdout. An answer below position k is pushed down by g.
- Class-3 RR is 1/(k + r_gen) when r_gen ≤ g.
- Shares are 0.28/0.20/0.52.

| policy | Δc1 | Δc2 | c3 lenient / medium / strict | Δweighted lenient / medium / strict |
|---|---|---|---|---|
| fixed k = 1, g = 3 | −0.023 | −0.028 | 0.112 / 0.074 / 0.038 | +0.046 / +0.027 / +0.008 |
| fixed k = 1, g = 5 | −0.028 | −0.035 | 0.121 / 0.081 / 0.039 | +0.048 / +0.027 / +0.006 |
| gated: k = 2 if the DB leader is confident (lib_max ≥ 0.6 or v2 margin ≥ 0.5), else k = 0; g = 5 | −0.023 | −0.053 | 0.148 / 0.095 / 0.048 | **+0.060 / +0.033 / +0.008** |
| fixed k = 3, g = 3 | −0.003 | −0.006 | 0.059 / 0.039 / 0.020 | +0.028 / +0.018 / +0.008 |
| near-free: k = 25 if confident, else k = 1, g = 1 | −0.002 | −0.005 | 0.033 / 0.020 / 0.008 | +0.016 / +0.009 / +0.003 |

**Recommended integration.**

**(a) Ranker features (do first).**
- Add `an_tc_w`, `an_tc_max`, `an_tc_avg`, the top-hit mcos and the number of explained-dM hits as candidate and molecule features in LambdaRank.
- This alone is about +0.05 weighted through class 2.
- It costs nothing at test time: the analog search runs once per molecule.

**(b) Generated tier.**
- Add generated candidates as rows with `is_generated = 1`. Their features: fp_ll, fp_cos, seed mcos, n_seeds, steps, mod type, and the analog features. Their `lib_*` features are 0.
- Retrain LambdaRank on the holdout, including class-3 molecules under the **medium** variant, so the model learns when generated rows outrank the DB.
- Hard guard: **never place a generated candidate at rank 1 when the DB top-1 has lib_max ≥ 0.8 or a v2 margin ≥ 1** (the class-1 confident leaders). Below such leaders, generated rows compete freely.
- Until that ranker exists, use the gated insertion (k = 2 when confident, k = 0 otherwise, g = 3–5). The near-free k = 3 / g = 3 policy is a conservative fallback.

**(c) Probes.** Spend one LB probe on (a) alone and one on (a) + (b). The class-share inversion (`BEFORE_MODELLING.md`) can then attribute the gain to class 2 vs class 3.

## 6. Kaggle full-holdout run

- Package: `kaggle_pkg_analog/`.
- Private dataset `homeshwarrao/casmi26-analog-code`: the class3 code, the lenient exclusion rows, and the holdout2 cands + cand_fp seed pool.
- Private CPU notebook `homeshwarrao/casmi26-analog-holdout`, internet off. Steps: build the lenient library from the competition train set, run the analog search on all 1,750 molecules, then generate for all molecules (4 shards).
  - The oracle seed filter is applied only to class-3 molecules. Class-1/2 generation is unfiltered, to measure displacement and for ranker training rows.
- Outputs: `analog_hits_all.parquet`, `gen_all.parquet`, `gen_all_stats.csv` and `analog_summary.json`.
- Evaluate locally with `eval_gen.py --gen gen_all.parquet`, after filtering to class 3.
- Status: see §8.

## 7. Next steps

1. Retrain LambdaRank with the analog features (a) on all holdout molecules. Check class 1 on timsTOF stays flat (lib_max interacts).
2. Train the ranker with generated rows (b) from `gen_all.parquet`.
3. Improve generation recall on strict and e180:
   - more DB seeds per Δ (k_db = 3 → 10, about 2× time);
   - two-step DB seeds;
   - ring-level edits (lactone opening, ether ring closure);
   - N-oxides, halogenation and amino-acid conjugates for e180-like chemistry.
4. Extend the score-weight grid (w2 hit the grid edge). Add mod-type priors learned from recovered answers.

## 8. Kaggle run status

**Version 2 completed** in 14.7 min on Kaggle CPU:
- library build: 74 s;
- analog search: 319 s for all 1,750 molecules;
- generation: 480 s across 4 shards, 0.87 s per molecule on average (median 0.5 s), which is faster than the local CPU.

Outputs are in `kaggle_pkg_analog/out_v2/`. The class-3 subset is in `data/holdout_lenient/gen_full_c3*`.

**Full holdout, all 533 class-3 molecules** (`eval_full_c3.log`). The sample numbers are confirmed:

| | lenient | medium | strict |
|---|---|---|---|
| recall: answer generated | **0.452** | **0.341** | **0.199** |
| generated per molecule (median) | 228 | 209 | 196 |
| MRR within generated (CV weights) | **0.235** | **0.147** | **0.077** |
| top-1 / top-25 | 0.188 / 0.360 | 0.113 / 0.244 | 0.056 / 0.152 |
| np_ex (n = 83): recall / MRR | 0.64 / 0.35 | 0.64 / 0.32 | 0.45 / 0.18 |
| public (n = 300): recall / MRR | 0.61 / 0.31 | 0.41 / 0.16 | 0.22 / 0.08 |
| e180 (n = 150): recall / MRR | 0.04 / 0.02 | 0.04 / 0.02 | 0.03 / 0.01 |
| best gated insertion (k = 2 if the DB leader is confident, else 0; g = 3): c3 / Δweighted | 0.130 / +0.058 | 0.078 / +0.031 | 0.039 / +0.010 |

For that gated policy, Δc1 = −0.012 and Δc2 = −0.032.

**Generation also reproduces DB answers for other classes**, with no oracle filter:
- 55.8% of class-1 molecules and 26.0% of class-2 molecules get their own answer among the generated candidates (median 289 and 151 generated);
- after ik14 deduplication those rows coincide with the DB answer rather than displacing it;
- the displacement costs in §5 are therefore upper bounds.

The full table, with generated rows for every molecule, is the training input for the generated-tier ranker (§7.2).

## Files

| path | content |
|---|---|
| `scripts/class3/build_lenient_holdout.py` | holdout variants |
| `scripts/class3/analog.py` | modified-cosine search and mod table |
| `scripts/class3/reactions.py` | reaction SMARTS |
| `scripts/class3/generate.py` | seeds → products, variant filter |
| `scripts/class3/eval_gen.py` | recall and MRR per variant (CV weights) |
| `scripts/class3/competitors.py` | extra lenient/medium DB competitors |
| `scripts/class3/analog_auc.py` | analog features and class-1/2 AUC |
| `scripts/class3/policy_sim.py`, `gate_sim.py` | integration simulation |
| `data/holdout_lenient/gen_c3*.{parquet,csv}`, `analog_feats_c12.parquet`, `comp_c3.parquet`, `*.log` | outputs |
