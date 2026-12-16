# M3: shift-free class-3 detector (v2)

Date 2026-12-05. Local CPU only (holdout tables). No kernel pushed, nothing submitted.
Code: `scripts/class3/detector_v2.py` (`audit`, `cv`, `fit`, `apply`). Model: `data/holdout_lenient/gate2/class3_detector_v2.txt`
+ `.json` sidecar (17 features, fire_frac 0.30). Audit table: `data/holdout_lenient/gate2/detector_v2_audit.csv`.
Method, folds, weights (0.28/0.20/0.52), policy grid, CV threshold choice and the paired class-stratified bootstrap are the
ones in `class3_next.md` (gate_sim2 units). Detector OOF probabilities are averaged over 3 LightGBM seeds.

## 1. Shift audit (holdout vs the v14 visible-test dump)
The visible test is enveda-180 copies (drug-like, exact library duplicates). It is not the hidden test, so the audit is
used to find inputs whose meaning is an artefact (duplicates, score scale, DB membership), not to tune on it.

Adversarial classifier (holdout vs visible test, 5-fold LightGBM AUC):

| feature set | AUC | top importances |
|---|---|---|
| raw 48 (Result A) | **0.997** | L1/L2 analog cosine 0.52, m_hitmax 0.35 |
| v2 first draft | 0.954 | d_gen_libs 0.36, m_libmax 0.12, gen_ngen 0.08, d12_pop 0.07 |
| **v2 final (17 features)** | **0.896** | mass 0.20, gen_top_steps 0.19, m_libmax 0.12, r_margin 0.07 |
| v2 final without m_libmax | 0.870 | gen_top_steps 0.21, mass 0.21 |

What is left in v2 is the visible test's real difference: a narrow 250-400 Da drug-like set (hidden test is 157-1,159 Da,
median 348, like the holdout) and generated lists seeded from duplicates. These are not scale artefacts, so they stay.

Dropped (KS holdout vs test in brackets):
- analog cosine and analog counts: m_hitmax (0.97), L1/L2_an_top_mcos (0.97), an_tc_w/an_tc_max, m_nmod;
- raw ranker scale: s0 (0.49), m_margin, gap13, gap15 (replaced by the scale-free ratios r_margin = margin/gap15 and
  r_gap13 = gap13/gap15, KS 0.16 / 0.14);
- DB membership: lead_co (0.44), lead_lo (0.29), lead_pc, lead_tr, ntr5;
- popularity level L1/L2_pop and the leader-runner-up popularity difference (KS 0.24, drug-like vs NP);
- generated-seed library similarity: gen_best_libs (0.75), gen_top_libs (0.65), gen_n_hi, gen_n_s1, and their difference
  to the leader (draft feature d_gen_libs, top adversarial importance 0.36);
- gen_ngen (list size follows the number of analog seeds) and the raw fp log-likelihood gaps (KS 0.35; replaced by the
  ratio to the leader's log-likelihood).

Kept / derived (17): m_libmax, mass, n_spectra, lead_fpcos, gen_top_gz, gen_top_steps, r_margin, r_gap13,
r_gen_top_fp, r_gen_best_fp, leader-vs-runner-up differences of frag_ei / frag_score / frag_top10 / ICEBERG cos /
GLACIER cos (KS 0.05-0.10), leader-vs-best ICEBERG and GLACIER cos (KS 0.13-0.14).

## 2. Detector and policy CV (5-fold, thresholds chosen on training folds)

| detector | OOF AUC c3 vs rest | c3 vs c2 | median p c1 / c2 / c3 |
|---|---|---|---|
| Result A (raw 48) | 0.829 | 0.797 | 0.14 / 0.33 / 0.75 |
| **v2 shift-free** | **0.770** | **0.734** | 0.20 / 0.38 / 0.72 |

Weighted gain over SAFE (v12), paired bootstrap 95% CI:

| detector | threshold | tol | d c1 | d c2 | strict | medium | lenient |
|---|---|---|---|---|---|---|---|
| Result A | prob | -0.002 | -0.0017 | -0.0015 | +0.0042 [+0.0019,+0.0068] | +0.0107 [+0.0075,+0.0143] | +0.0172 [+0.0132,+0.0215] |
| Result A | rank | -0.002 | -0.0017 | -0.0019 | +0.0047 [+0.0022,+0.0073] | +0.0106 [+0.0073,+0.0144] | +0.0168 [+0.0128,+0.0211] |
| v2 | prob | -0.002 | -0.0026 | -0.0010 | +0.0018 [+0.0002,+0.0036] | +0.0051 [+0.0026,+0.0077] | +0.0097 [+0.0064,+0.0132] |
| **v2** | **rank** | **-0.002** | -0.0029 | -0.0006 | **+0.0023 [+0.0005,+0.0042]** | **+0.0058 [+0.0032,+0.0086]** | **+0.0097 [+0.0065,+0.0131]** |
| v2 | rank | -0.005 | -0.0029 | -0.0049 | +0.0029 [+0.0002,+0.0056] | +0.0090 [+0.0055,+0.0130] | +0.0164 [+0.0120,+0.0210] |

(SAFE itself vs no generation: strict +0.0056, medium +0.0109, lenient +0.0199.)

- v2 keeps about 50-55% of Result A's gain on holdout, with all CIs above 0 at tol -0.002. The lost half is what the
  analog / DB-membership inputs gave on holdout. Those are exactly the inputs that broke on test (v13a −0.010).
- The rank threshold is as good as the probability threshold and does not depend on the test's p scale. Folds chose
  firing the top 20-50% of molecules, K = 2-3, g = 3-5. Shipped default: fire the top 30% by p, K = 3, g = 3, which
  is the conservative end of the folds' choices.
- On the visible test the v2 model's p is spread (median 0.25, 90th percentile 0.65), not collapsed to one value as
  v13a's was. That is a sanity check only; the visible test is not the hidden test.

## 3. Go / no-go
- **No standalone LB probe now.** The expected weighted gain is +0.002 to +0.010. The public part (~125 molecules) cannot
  resolve that from noise, so a probe could only catch a large failure. The rank threshold and the dropped inputs
  already remove v13a's failure mode.
- **Go as a component of the next own-pipeline candidate**, after the M1 / M2 / M4 agreement features are appended to
  `EXTRA`. These are physics agreement scores whose meaning does not shift, so they are the way to win back the AUC
  lost with the analog inputs. Refit: `detector_v2.py cv`, then `fit --fire-frac <chosen>`.
- If a spare LB slot exists before then, one safety probe on v12 (fire top 30%, K = 3, g = 3) is acceptable.
  Pre-register "0.36-0.37; below 0.360 means a test-time shift remains".

## 4. Shipping into a kernel
1. `gen_tier3.build_features` already produces the 48 raw columns on test. Add `detector_v2.py` to the code dataset,
   then replace gen_tier3's detector load + threshold with `detector_v2.apply(table, model)` plus the rank rule:
   fire for the top `fire_frac` of molecules by p, insert g = 3 generated rows after DB rank K = 3; everything else
   keeps the SAFE rule.
2. Upload `class3_detector_v2.txt` / `.json` with the code dataset (the build script is `detector_v2.py fit`, so the
   prize rule "build code for every weight" holds).
3. This targets our own pipeline (v12 / gen_tier). The exp356 stack has no generated-candidate tier, so using it there
   needs gen_tier2 + this rule ported into a cell after the stack's list is final. That is a separate integration step.
