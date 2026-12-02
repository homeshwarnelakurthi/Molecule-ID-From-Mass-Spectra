# Headroom, leaderboard back-out and LB probe design (pre-modelling)

Date 2026-11-09. No model training. Scripts:
- `scripts/analysis/headroom_rr.py` computes per-molecule reciprocal ranks for v2 and the `lib` probe, plus reweighted per-class MRR with bootstrap CIs. Writes `data/work/holdout/rr_v2_lib.parquet` and `rr_subsets.csv`.
- `scripts/analysis/headroom_lb.py` covers probe 3, the headroom table, the leaderboard back-out, LB noise, pre-registered LB predictions and the share-inversion error analysis.

Notation: s1/s2/s3 are the class shares in the test; m_c is the MRR on class c.
Assumptions are marked **[A#]**.

---

## 1. Per-molecule reciprocal ranks and reweighted holdout subsets

Ranks are computed from ik14 matches, as in `rank.diagnostics`.
- v2 is the OOF LambdaRank `model_score`.
- `lib` is `rank.score_rule(F,'lib')`.

All CIs are 95% bootstraps over molecules (2,000 resamples).

| subset | model | class 1 | class 2 | class 3 |
|---|---|---|---|---|
| all holdout | v2 | 0.759 [0.720, 0.796] n=371 | 0.282 [0.257, 0.308] n=846 | 0 (n=533) |
| | lib | 0.811 [0.775, 0.845] | 0.022 [0.016, 0.029] | 0 |
| (a) timsTOF-only | v2 | 0.895 [0.835, 0.950] n=71 | 0.253 [0.225, 0.281] n=696 | 0 (n=233) |
| | lib | 0.953 [0.913, 0.986] | 0.011 [0.007, 0.016] | 0 |
| (b) mass ≥ 157 | v2 | 0.760 [0.725, 0.796] n=369 | 0.281 [0.254, 0.308] n=844 | 0 |
| | lib | 0.812 [0.776, 0.846] | 0.022 [0.016, 0.029] | 0 |
| (c) adduct-reweighted to np-examples | v2 | 0.770 [0.734, 0.807] | 0.290 [0.263, 0.318] | 0 |
| | lib | 0.829 [0.797, 0.862] | 0.026 [0.019, 0.035] | 0 |
| (d) timsTOF & mass ≥ 157 & adduct-rw | v2 | 0.897 [0.830, 0.959] n=69 | 0.261 [0.230, 0.293] n=694 | 0 |
| | lib | 0.959 [0.918, 0.993] | 0.015 [0.009, 0.022] | 0 |

How the adduct reweighting works:
- The target mix is enveda-np-examples: 1,184 spectra, all timsTOF. [M+H]+ is 48.1%, [M-H]- 23.3%, [M+CH2O2-H]- 8.9%, [M+NH4]+ 8.3% and [M+Na]+ 6.8%.
- The holdout has 61.5% [M+H]+.
- Each spectrum gets the weight p_target/p_holdout, capped at 5. A molecule's weight is the mean over its spectra.

### By source (the decisive split)

| class / source | n | v2 | lib | max(v2, lib) per molecule | in pool | v2 rank ≤ 25 |
|---|---|---|---|---|---|---|
| 1 / np_ex (timsTOF, cross-instrument) | 71 | 0.895 | **0.953** | 0.955 | 1.00 | 0.986 |
| 1 / public (QTOF) | 300 | 0.727 | **0.778** | 0.837 | 0.97 | 0.910 |
| 2 / e180 (Enveda, unpopular) | 600 | 0.190 | 0.002 | 0.191 | 0.935 | 0.475 |
| 2 / np_ex (popular) | 96 | 0.648 | 0.068 | 0.649 | 1.00 | 0.896 |
| 2 / public | 150 | 0.413 | 0.070 | 0.419 | 0.953 | 0.720 |
| 3 / all | 533 | 0 | 0 | 0 | 0 | 0 |

Findings:
- **Mass ≥ 157 changes nothing.** Only 2 molecules are removed.
- **The adduct reweighting barely matters:** +0.01 on class 1 and class 2.
- **Instrument and source matter most.**
  - On timsTOF, class 1 is easy: lib 0.95, v2 0.90.
  - The realistic class 2 (e180) gives v2 only 0.19. Popular class 2 (np_ex) gives 0.65.
- **v2 is worse than the lib probe on class 1 by 0.05–0.06 in every subset.** Taking the per-molecule max of v2 and lib gives +0.06 on public class 1. A lib-gate blend is a cheap fix.
- Class 3 is exactly 0. The answer is never in the pool (strict Tc 0.7 holdout; and on the real test, class-3 answers are not in PubChem or COCONUT by definition). This holds for every probe without structure generation.
- Class-2 recall (answer in pool) is 0.935 on e180. 47% of e180 answers that are in the pool rank below 25 (median in-pool rank 12). **Ranking, not recall, is the class-2 bottleneck.**

---

## 2. Headroom table (weight × room left)

### Share scenarios (s1/s2/s3)

| scenario | s1 | s2 | s3 | source |
|---|---|---|---|---|
| A | 0.16 | 0.45 | 0.39 | class-2-heavy forum estimate |
| B | 0.22 | 0.33 | 0.45 | midpoint |
| C | 0.28 | 0.20 | 0.52 | Bull, fitted to the LB |
| D | 0.20 | 0.20 | 0.60 | class-3-heavy stress case from `validation_design.md` |

### Current test-like MRR for v2 **[A1]**

The holdout is mapped to the test with two mixing weights:
- **Class 1:** a1 is the weight on np_ex-like (timsTOF) molecules versus public QTOF molecules. a1 ∈ [0.5, 1], central 0.75. This gives v2 m1 = 0.81 / **0.85** / 0.90 and lib m1 = 0.87 / **0.91** / 0.95.
- **Class 2:** b is the share of "popular" (np_ex/public-like) molecules versus e180-like ones. b ∈ [0, 0.6], central 0.25. This gives v2 m2 = 0.19 / **0.27** / 0.38.
- The e180 definition is "enveda-180 structure with no public spectra". That is literally the test's class-2 definition, so b is probably small.

### Ceilings (realistic, not oracle) **[A2]**

**Class 1: 0.95** (range 0.92–0.97).
- The timsTOF lib probe already reaches top-1 0.845 and MRR 0.953 with 100% recall.
- The cross-instrument QTOF case is 0.84 by the per-molecule max.
- The rest is lost to isomers and stereo-collapsed duplicates, so do not plan on more than about 0.97.

**Class 2: 0.50** (range 0.40–0.60).
- Recall is 0.94. The ceiling is recall × an in-pool MRR of about 0.45–0.6.
- In-pool MRR at that level is what strong fingerprint or CSI:FingerID-style retrieval reaches in formula/mass-filtered PubChem pools of a few hundred to a few thousand candidates.
- Our in-pool MRR is 0.30 overall and about 0.20 on e180.

**Class 3: 0.15** (range 0.05–0.30).
- Pure de novo generation in the literature gives a few percent top-1:
  - MassSpecGym de novo baselines and DiffMS: about 1–3%.
  - MSNovelist: under about 10% on independent sets.
  - So de novo alone gives about 0.02–0.05 MRR.
- Analog generation is the route to more:
  - Many novel NPs are one edit away from a known structure: ±CH2, ±O, ±hexose/deoxyhexose, ±acetyl, ±H2O, ring closure.
  - **[A3]** If 30–50% of class 3 is a single-edit analog of a findable neighbour, and the ranking among the enumerated edits has MRR 0.3–0.5, class-3 MRR is about 0.10–0.25.
  - The leader back-out in section 3 points to the upper half of that range.

Points available = share × (ceiling − current). The table uses the central current values; the three columns use the low, central and high ceilings.

| scenario | class | share | current | ceiling | points (low / **mid** / high ceiling) | rank (mid) |
|---|---|---|---|---|---|---|
| A 16/45/39 | 1 | 0.16 | 0.86 | 0.95 | 0.010 / **0.014** / 0.018 | 3 |
| | 2 | 0.45 | 0.25 | 0.50 | 0.068 / **0.112** / 0.158 | **1** |
| | 3 | 0.39 | 0 | 0.15 | 0.020 / **0.058** / 0.117 | 2 |
| B 22/33/45 | 1 | 0.22 | 0.86 | 0.95 | 0.013 / **0.020** / 0.024 | 3 |
| | 2 | 0.33 | 0.25 | 0.50 | 0.050 / **0.082** / 0.115 | **1** |
| | 3 | 0.45 | 0 | 0.15 | 0.023 / **0.068** / 0.135 | 2 |
| C 28/20/52 | 1 | 0.28 | 0.86 | 0.95 | 0.017 / **0.025** / 0.031 | 3 |
| | 2 | 0.20 | 0.25 | 0.50 | 0.030 / **0.050** / 0.070 | 2 |
| | 3 | 0.52 | 0 | 0.15 | 0.026 / **0.078** / 0.156 | **1** |
| D 20/20/60 | 1 | 0.20 | 0.86 | 0.95 | 0.012 / **0.018** / 0.022 | 3 |
| | 2 | 0.20 | 0.25 | 0.50 | 0.030 / **0.050** / 0.070 | 2 |
| | 3 | 0.60 | 0 | 0.15 | 0.030 / **0.090** / 0.180 | **1** |

How to read the table:
- Class 1 is last in every scenario, at about 0.015–0.025. About half of that (s1 × 0.05) can be had almost for free by fixing the v2-versus-lib regression.
- The order of class 2 and class 3 flips with the shares.
- The **sum** of class 2 and class 3 is 0.13–0.17 in every scenario. That is the gap to the top.
- Class 3 has the widest uncertainty band (0.02–0.18), because its ceiling is the most uncertain.

---

## 3. What 0.537 (leader) and 0.482 (public notebook) imply

m3 = (LB − s1·m1 − s2·m2)/s3. Four (m1, m2) pairs are shown for each scenario:
- (0.90, 0.40) and (0.90, 0.55) are plausible strong pipelines.
- (0.95, 0.70) needs a popularity prior that works on test class 2.
- (0.95, 0.85) is a near-perfect class 2.

| LB | scenario | m3 at (0.90, 0.40) | (0.90, 0.55) | (0.95, 0.70) | (0.95, 0.85) |
|---|---|---|---|---|---|
| leader 0.537 | A 16/45/39 | 0.55 | 0.37 | 0.18 | 0.01 |
| | B 22/33/45 | 0.46 | 0.35 | 0.22 | 0.11 |
| | C 28/20/52 | 0.39 | 0.34 | 0.25 | 0.19 |
| | D 20/20/60 | 0.46 | 0.41 | 0.35 | 0.30 |
| leader −0.04 (winner's-curse adjusted) | A | 0.44 | 0.27 | 0.08 | <0 |
| | B | 0.37 | 0.26 | 0.13 | 0.02 |
| | C | 0.32 | 0.26 | 0.17 | 0.12 |
| | D | 0.39 | 0.34 | 0.28 | 0.23 |
| public notebook 0.482 | A | 0.41 | 0.23 | 0.04 | <0 |
| | B | 0.34 | 0.23 | 0.09 | <0 |
| | C | 0.29 | 0.23 | 0.15 | 0.09 |
| | D | 0.37 | 0.32 | 0.25 | 0.20 |

Class-2 MRR needed if m3 = 0 (with m1 = 0.90 / 0.95):

| LB | A | B | C | D |
|---|---|---|---|---|
| 0.537 | 0.87 / 0.86 | 1.03 / 0.99 | **1.42** | **1.78** |
| 0.497 | 0.78 / 0.77 | 0.91 / 0.87 | 1.22 | 1.58 |
| 0.482 | 0.75 / 0.73 | 0.86 / 0.83 | 1.15 | 1.51 |

Conclusions:
1. **Under Bull (C) or a class-3-heavy split (D), class 3 cannot be near 0 for anyone at ≥ 0.48.** Even a perfect class 2 falls short; the required m2 is above 1. At plausible m2 = 0.4–0.55, the top teams' m3 ≈ 0.25–0.4 and the public notebook's m3 ≈ 0.23–0.29. That is consistent with "candidates from modifying related reference structures" being the engine. Bull's own fit (0.87/0.53/0.37) sits in this region.
2. **The only way to reconcile 0.48–0.54 with "nobody shows robust class-3 gains" is scenario A** (s2 ≈ 0.45), with m2 ≈ 0.75–0.85.
   - That needs test class 2 to behave like *popular* np_ex class 2 (our v2 gets 0.65 there), not like e180 (0.19).
   - In other words, the PubChem popularity prior would have to work on the test.
   - This is testable with the probes in section 5: LB_v2 well above 0.35 would point this way.
3. Either way, the top-of-LB residual over a strong class-1 pipeline is 0.30–0.40 LB points. That residual is in classes 2+3, and analog generation is the one mechanism that serves both. Analog edits of library or PubChem hits also create the unpopular class-2 structures that the PubChem retrieval misses.
4. The 0.055 between the leader and the public notebook is about 1.3 single-score SEs (section 4). It is barely significant. Most top-20 teams (0.488) are statistically the same as the public notebook.

---

## 4. LB noise

The public set has 125 molecules. Per-molecule RR is close to Bernoulli.

| quantity | value |
|---|---|
| per-molecule RR SD at MRR ≈ 0.25 | 0.41 |
| per-molecule RR SD at MRR ≈ 0.48–0.54 | 0.46 |
| **SE of one public score** (as an estimate of the true score) | **0.037** (MRR 0.25), **0.041** (MRR 0.48–0.54) |
| SE of one private score (n = 275) | 0.025–0.028 |
| simulated SD of public LB_lib / LB_v2, Bull shares, class counts random | 0.037 / 0.038 |
| same, class counts fixed (the real situation: the public set is fixed) | 0.012 / 0.021 |
| **paired SD of LB_v2 − LB_lib** on the same 125 molecules (q ≈ 0.33 changed) | **0.018–0.021** |
| paired SD for a typical tweak (q = 0.1–0.2 changed; validation_design §7) | 0.014–0.020 |
| SD of the difference between two unrelated teams | √2 × 0.04 ≈ 0.057 (≈ 0.04–0.05 if positively correlated) |
| SD of the public − private gap | 0.050 |

**Smallest LB difference worth trusting (2 SE):**
- Our own two submissions: about **0.03–0.04** for big pipeline changes and about **0.03** for small tweaks. Anything under 0.02 is noise. The holdout (paired SD about 0.004–0.005) is the right instrument for those.
- Comparing to other teams: about **0.08–0.10**. The 0.537 versus 0.482 gap is not robust.

---

## 5. Pre-registered public-LB predictions and share inversion

### Model

- Class 3 contributes exactly 0 to every probe below. **[A4]** The pool is PubChem + COCONUT/LOTUS + train, and class-3 answers are in none of them.
- Each simulation run draws:
  - a1 ~ U(0.5, 1) and b ~ U(0, 0.6) (the difficulty uncertainty);
  - multinomial class counts for 125 molecules;
  - paired (lib, v2, p3) RR triples resampled from the matching holdout source pools.
- 4,000 runs per scenario. Reported as median [10%, 90%].

| scenario | **lib probe** | **v2** | p3 (class-2-only, below) | lib-strict |
|---|---|---|---|---|
| A 16/45/39 | 0.155 [0.115, 0.199] | 0.263 [0.208, 0.323] | 0.140 [0.089, 0.196] | 0.145 [0.108, 0.189] |
| B 22/33/45 | 0.207 [0.162, 0.254] | 0.281 [0.229, 0.337] | 0.103 [0.065, 0.148] | 0.201 [0.156, 0.248] |
| C 28/20/52 | 0.259 [0.210, 0.309] | 0.295 [0.245, 0.349] | 0.062 [0.035, 0.096] | 0.256 [0.207, 0.307] |
| D 20/20/60 | 0.185 [0.142, 0.231] | 0.226 [0.179, 0.276] | 0.062 [0.035, 0.095] | 0.183 [0.139, 0.228] |

**Pooled pre-registration** (across scenarios):
- lib: central 0.20, 80% interval 0.12–0.30.
- v2: central 0.27, 80% interval 0.20–0.34.
- LB_v2 − LB_lib: 0.03 under C up to 0.11 under A.

Warning flags:
- **LB_v2 > 0.36** would mean test class 2 is popular-like (b > 0.6) and/or class-2-heavy shares (section 3, case 2).
- **LB_lib > 0.32** would mean s1 > 0.33 or an easier class 1 than assumed.
- **LB_v2 < LB_lib** would mean class 2 is almost entirely e180-like and s2 is small. That is the class-3-heavy world.

### Algebra (two probes)

The two probes give two equations. Class 3 drops out because it is 0 for both:

```
LB_lib = s1·m1L + s2·m2L
LB_v2  = s1·m1V + s2·m2V
s3 = 1 − s1 − s2
```

Solving them:

```
Δ  = m1L·m2V − m2L·m1V
s1 = (m2V·LB_lib − m2L·LB_v2) / Δ
s2 = (m1L·LB_v2 − m1V·LB_lib) / Δ
```

Central values: m1L = 0.909, m2L = 0.019, m1V = 0.853, m2V = 0.269, so Δ = 0.228. That gives:

```
s1 =  1.178·LB_lib − 0.084·LB_v2
s2 = −3.739·LB_lib + 3.984·LB_v2
```

Worked example: LB_lib = 0.26 and LB_v2 = 0.30 give s = (0.281, 0.223, 0.496).

### Error analysis

| error source | SD(s1) | SD(s2) | SD(s3) |
|---|---|---|---|
| ±0.04 LB noise, independent (worst case) | 0.047 | 0.22 | 0.19 |
| realistic paired sampling noise (corr(LB_lib, LB_v2) = 0.72–0.85) | 0.034–0.043 | 0.076–0.101 | 0.080–0.101 |
| + difficulty uncertainty (a1, b), total RMSE | 0.036–0.043 | **0.088–0.135** | 0.091–0.136 |
| bias | ≈ 0 | +0.01 to +0.02 | −0.01 to −0.02 |

- **s1 is well identified** (±0.04). Its only systematic term is ∂s1/∂m1L = −s1/m1L: a 5% error in class-1 difficulty is a 5% error in s1.
- **s2 vs s3 is poorly identified** (±0.09–0.14). The class-2 coefficient m2V is small (0.27) and uncertain by a factor of 2 (0.19–0.38), and s2 ∝ 1/m2V.
- What two probes measure robustly is the **product s2·m2V** (±0.02–0.03). That is the actionable quantity for "how much is our class-2 ranker earning".

### Do we need a third probe?

Two probes give s1. They distinguish A from C only if the difference LB_v2 − LB_lib is large: 0.11 versus 0.04. Two paired SDs is about 0.04, so A versus C is resolvable, but B versus C or D is not.

**Probe 3 (computed on the holdout): "class-2-only".**
- Design: the v2 ranking, with every candidate that has train-library spectra (`in_train == 1`) removed.
- Holdout per-class MRR: class 1 = 0.006 (answers have spectra, so they are removed); class 2 = 0.295 central (e180 0.204, np_ex 0.712, public 0.476; slightly *better* than v2 because the library competitors are gone); class 3 = 0.
- So LB_p3 ≈ s2·m2P **directly**.
- Use it together with **lib-strict** (the lib probe restricted to `in_train == 1` candidates, which makes class 2 exactly 0, so LB_libs = s1·m1L):
  - s1 = LB_libs/0.915
  - s2 = LB_p3/0.295
- The identity LB_v2 ≈ LB_libs·(m1V/m1L) + LB_p3·(m2V/m2P) is a free **affine/difficulty check**. A residual above about 0.04 means the holdout-to-test difficulty mapping is off.
- Gain: s2 RMSE 0.066–0.09 versus 0.08–0.10 at fixed difficulty, and 0.08–0.14 overall. It is a modest improvement. **The m2 scale ambiguity remains.**

**Probe 4 (design only, not computed): "popularity-only".**
- Design: class-2 tier only (`in_train == 0`); rank by PubChem popularity (or the in_coconut/in_lotus counts), with no spectrum model.
- On popular class 2 it should give about 0.6–0.7 (the np_ex answer is the most popular PubChem entry 67% of the time). On e180 it gives about 0.
- So LB_pop ≈ s2·b·0.65. Combined with p3 this gives:

  ```
  s2 = [LB_p3 − (LB_pop/0.65)·(m_pop − m_e180)] / m_e180
  ```

  with m_pop ≈ 0.6 and m_e180 ≈ 0.2. That separates b from s2, but it divides by the small m_e180, so it is noisy (±0.1).
- Its main value is to **test the "popularity prior works on test" hypothesis** behind section 3, case 2. That determines whether class-2 effort should go into popularity/priors or into spectrum-based ranking.

Recommended order:
1. Submit lib-strict and v2. 2 submissions: they give s1 and s2·m2.
2. Then p3 if LB_v2 − LB_libs is ambiguous (0.04–0.08). It gives the affine check.
3. Then the popularity probe only if LB_p3 > 0.12 (class 2 looks big or popular).

Note: the local estimation of shares from the test queries themselves does not work. The molecule-level lib max and the fingerprint/model confidence separate class 2 from class 3 with AUC only 0.47–0.67 on the holdout. Classes 2 and 3 also have high analog library matches: 47–48% of timsTOF class-2 and class-3 molecules have lib_max ≥ 0.7, versus 96% for class 1.

---

## 6. Where effort should go (ranked by points available, central)

1. **Class 2/3 candidate expansion by analog generation.**
   - Expected value: 0.06–0.09 LB at central ceilings, up to 0.18.
   - It is #1 under Bull and the class-3-heavy split, and it is the only mechanism consistent with ≥ 0.48 under those shares.
   - Generate edits of top library hits and PubChem hits:
     - ±CH2, ±O/OH, ±hexose/pentose/deoxyhexose, ±acetyl/malonyl, ±H2O, methyl/methoxy swaps;
     - keep only edits that are formula-consistent with the precursor.
   - Score the edits with the existing fingerprint model and ranker.
   - Evaluate on a **lenient class-3 holdout** (neighbours kept as generation seeds). The strict holdout makes this unmeasurable by construction (class 3 ≡ 0).
2. **Class-2 ranking on unpopular (e180-like) structures.**
   - Expected value: 0.05–0.11 LB (#1 under class-2-heavy shares).
   - Recall is already 0.94; in-pool MRR is 0.20 on e180. Work on fingerprint and forward-model quality, not on PubChem popularity.
   - It shares machinery with item 1: a better spectrum→structure scorer ranks the generated analogs too.
3. **Class-1 fix: gate or blend lib into v2.**
   - +0.05 on class 1 (oracle +0.06) is worth +0.01–0.015 LB.
   - It costs hours, so do it first despite the smallest headroom.
4. **LB probes.**
   - lib-strict + v2 (+ p3) cost 2–3 submissions. They pin s1 to ±0.04 and s2·m2 to ±0.03, which decides between items 1 and 2.
   - Pre-registered predictions are above. The decision rule:
     - LB_v2 − LB_lib ≥ 0.08 → class-2-heavy world: prioritise item 2 plus popularity.
     - ≤ 0.04 → Bull world: prioritise item 1.
5. **Do not chase** adduct or mass reweighting of the holdout (|Δ| ≤ 0.01), or LB differences below 0.03.

Expected LB for v2 is 0.23–0.30, versus about 0.48 for the public notebook. The 0.2 gap sits almost entirely in classes 2 and 3. Rebasing on the public notebook's analog-generation pipeline may be faster than rebuilding it.
