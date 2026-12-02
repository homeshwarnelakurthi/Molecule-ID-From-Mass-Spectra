# "Before modelling" checklist — Enveda CASMI 2026 (team homi)

Playbook: `H:\IEEEcomp\KAGGLE_PLAYBOOK.md`. Status as of 2026-11-09. ✅ done · 🟡 partial · ⏳ needs a user action · ❌ open.

| # | Checklist item | Status | Evidence / result |
|---|---|---|---|
| 1 | Read rules, evaluation, data and **every** discussion thread | ✅ | All 149 threads with comments: [discussion_synthesis.md](discussion_synthesis.md); tabs: [00_competition_overview.md](00_competition_overview.md) |
| 2 | Final-selection rules, limits, deadlines | ✅ | 5 subs/day, 2 final picks, team ≤ 5. Entry + **team merge 2026-12-07**, final **2026-12-14 23:59 UTC**. ⏳ Set team name **"homi"** on Kaggle → competition → Team tab |
| 3 | Reproducibility rules | ✅ | Notebook-only, ≤ 9 h, internet off; public data incl. CC-BY-NC OK; **NIST, METLIN, SIRIUS/CSI:FingerID banned**; winners deliver training + inference code (MIT); every weight/intermediate needs its generation code. Audit: [compliance_audit.md](compliance_audit.md) |
| 4 | Leakage / time rules | ✅ | Hidden test swapped in at rerun; visible `test.parquet` = enveda-180 copies (useless for validation, hard-coding its IDs gains nothing). Electron-mass m/z offset fixed only in hidden test → we correct train enveda rows |
| 5 | Explore the data (how made, noise, rare events, balance) | ✅ | [eda_report.md](eda_report.md): 11 libraries, domain shift (drug-like enveda-180 vs NP test), formate adduct mislabels, 47k duplicate spectra, 4.4% wrong shipped IK14 |
| 6 | **Compare test inputs with train/validation inputs** | 🟡 | Holdout vs host spec: spectra/molecule median 3 (max 16) ✓, mass median 343 vs 348 ✓. Gaps: holdout 65% timsTOF vs 100%; more [M+H]+ (61% vs 48%); masses down to 133 vs ≥157. Re-weighting moves MRR ≤ 0.01; **timsTOF-only subset changes class 1 a lot (0.76 → 0.90)** → report timsTOF-only as the primary class-1 number |
| 7 | Rebuild the metric locally and match LB on a known file | 🟡 | Official metric code verbatim ([scripts/casmi_metric.py](../scripts/casmi_metric.py)); local RDKit now **pinned to 2026.3.3** (metric version). Hidden labels are unavailable, so the LB match is checked through probes (#9) |
| 8 | Validation that copies the test | ✅ | [validation_design.md](validation_design.md): 1,750 pseudo-molecules, structure-level split across all libraries, class 1/2/3 simulation, timsTOF-preferred, bootstrap CIs, lockbox. Caveat: strict class-3 holdout scores 0 for any retrieval method, so it can't yet measure analog generation |
| 9 | Submit a baseline (+ probe) to check local vs LB agree | ⏳ | Ready to submit (API refuses our submits → you click Submit): **(a)** `casmi26-baseline-v1` **Version 4** (v2 model), **(b)** `casmi26-probe-libonly` Version 1 (library-only probe). Pre-registered predictions below |
| 10 | Public vs private split | ✅ | 31% public (~125 molecules) / 69% private (~275). Private may be more class-3-heavy (speculation) → shake-up risk |
| 11 | LB noise; smallest difference worth trusting | ✅ | Single public score SE ≈ 0.04; difference between two of **our** submissions SD ≈ 0.02 → **trust only ≥ 0.03–0.04**; vs other teams ≥ 0.08 ([headroom_and_probes.md](headroom_and_probes.md) §4) |
| 12 | Diagnostic probes per component | 🟡 | Components = novelty classes. Probe pair (lib-only, v2) designed; share inversion: s1 = 1.178·LB_lib − 0.084·LB_v2 (±0.04). Optional 3rd probe (class-2-only) designed |
| 13 | Rank parts by **weight × room left** | ✅ | See table below |
| 14 | Plan compute | ✅ | Local: 15.7 GB RAM, no GPU, 237 GB free on D:. Kaggle ≈ 30 GPU-h/week (T4), Colab as backup. Submission notebook (CPU) runs in ~10 min. GPU training job: ~55 min without finishing epoch 1 → **must dry-run and add resume before the next GPU run** |
| 15 | Pipeline skeleton: one entry script, fixed seeds, pinned versions | 🟡 | `scripts/baseline/run_pipeline.py` + [scripts/reproduce_all.md](../scripts/reproduce_all.md); seeds pinned (LightGBM, torch, holdout); `requirements.txt` pinned; Kaggle notebooks now log runtime versions |

## Headroom: weight × room left (points available, central estimate)
| class | what it is | our v2 now (test-like) | realistic ceiling | points if shares = class-2-heavy (16/45/39) | if Bull's LB fit (28/20/52) |
|---|---|---|---|---|---|
| 1 | has public library spectra | ~0.86–0.90 | 0.95 | +0.014 | +0.025 |
| 2 | in PubChem/COCONUT, never measured | ~0.25 (0.19 on unpopular e180) | 0.50 | **+0.112** | +0.050 |
| 3 | novel, not in PubChem | 0.00 | 0.15 (analogs) | +0.058 | **+0.078** |

What the top scores imply: under any share split except the most class-2-heavy, **0.48–0.54 needs real class-3 points (MRR ~0.2–0.4)**, most plausibly from analog generation (editing known structures). The two probes will tell which scenario is real.

## Pre-registered public-LB predictions (written before submitting)
| submission | central | 80% range |
|---|---|---|
| lib-only probe | 0.20 | 0.12–0.30 |
| v2 (notebook Version 4) | 0.27 | 0.20–0.34 |
| v2 − lib | +0.03 (Bull shares) … +0.11 (class-2-heavy) | |

## Known risks to fix before final selection
1. **Candidate tables lack generation code** (rishavae COCONUT/PubChem, LOTUS copies) → rebuild with `scripts/data/build_candidate_dbs.py`, refit ranker (PubChem rebuild only approximate). [compliance_audit.md](compliance_audit.md) §1a.
2. Add an MIT `LICENSE` to the repo (winner licence).
3. GPU training needs a dry run, timing and resume support.

## Order of work once modelling starts (by points available)
1. Class 2 ranking on unpopular structures (stronger spectrum→structure model) **and** class-3 analog generation — decide which first from the probe results.
2. Cheap class-1 fix: gate between library match and v2 ranker (+0.01–0.015).
3. Lenient class-3 holdout so analog generation can be measured.

## Probe results (2026-11-09) — the checklist's key finding
| submission | pre-registered | public LB |
|---|---|---|
| lib-only probe | 0.20 [0.12–0.30] | **0.176** (in range) |
| v2 baseline (notebook Version 4) | 0.27 [0.20–0.34] | **0.181** (below range) |
| v2 − lib | +0.03 … +0.11 | **+0.005** (paired SD ≈ 0.02 → indistinguishable from 0) |

**Local and LB disagree on class 2.** Holdout says the PubChem tier + fingerprint model + ranker adds +0.26 on class 2; the LB says it adds ≈ 0. Share inversion: s1 ≈ 1.178·0.176 − 0.084·0.181 ≈ **0.19** (±0.04) — class 1 is ~19% of the public test. s2 is not identifiable (≈ 0.06 ± 0.12).

Most likely cause — a **validation flaw**: `build_pubchem_ext.py` adds *all train structures* to the PubChem tier, so every holdout class-2 answer is guaranteed to be in the candidate pool (recall 94–100%). Real test class-2 molecules are only in our pool if they are in the 17.6M "pure" PubChem subset or COCONUT/LOTUS — public notebooks search a ~106M PubChem tier. So candidate **coverage**, not ranking, is the likely bottleneck on the real test.

Per the playbook ("if local and leaderboard disagree, stop modelling and fix the validation first"):
1. Fix the holdout's class-2 simulation: a candidate tier that contains the answer only if it is in an *independently* built PubChem/COCONUT set (no train-structure injection); measure true recall.
2. Expand candidate coverage (full PubChem by formula/mass, rebuilt with our own code — also fixes the eligibility gap).
3. Only then retrain the spectrum→structure model; a better ranker cannot rank an answer that is not in the pool.

## Honest re-score (2026-11-09, full PubChem 104M + rebuilt COCONUT/LOTUS, no train injection)
| holdout | class 1 | class 2 | class 3 | weighted |
|---|---|---|---|---|
| v3 ranker (honest pool) | 0.820 | **0.131** | 0 | 0.256 |
| lib-only (honest pool) | 0.826 | 0.029 | 0 | 0.237 |
| old v2 (rigged pool) | 0.760 | 0.282 | 0 | 0.269 |

Holdout v3 − lib = +0.019 (LB v2 − lib = +0.005): local and LB now roughly agree. Class 2 halves once the pool is honest: the answer competes with ~4,000 PubChem candidates. In-pool for e180 class 2 is 72% (cap of 4,000 closest-by-mass drops answers in dense mass regions). Levers: (1) better class-2 ranking (GPU PeakFormer), (2) smarter pre-filter than "closest 4,000 by mass" (formula/fingerprint prefilter), (3) class 3 untouched.

### Bug found in the candidate cap (2026-11-09)
Isomers share the exact monoisotopic mass; the answer's formula has a median of **2,294** PubChem isomers (p90 11,867). Capping the window at the "4,000 closest in mass" therefore cut through isomer groups arbitrarily: tie-aware recall for e180 class 2 was only **0.50** at cap 4,000 (0.94 needs 20,000). Fix: `fp_features.py --ppm 5 --prefilter fp` fingerprints every window candidate and keeps the top 4,000 by fingerprint-model log-likelihood. 3-molecule check: answer kept 2/3 vs 0/3 — but the kept answers rank 1,209 and 3,200 of ~4,000 by the current FP model, so isomer discrimination (the GPU PeakFormer) is the next bottleneck.

## LB result 2026-11-10: v5 = 0.305 (pre-registered 0.25 [0.20–0.30])
v5 = full-PubChem fingerprint prefilter + stage-2 LightGBM with fragment-explanation + analog features (holdout 0.351). +0.124 over v2 (0.181) — far beyond LB noise (paired SD ≈ 0.02). Local and LB now agree in direction and roughly in size.

## LB result 2026-11-10 03:34: v6 = 0.342 (pre-registered 0.33 [0.29–0.37])
v6 = v5 + PeakFormer (GPU transformer, val Tanimoto 0.409) as the fingerprint model, rankers refit (holdout 0.390). +0.037 over v5. Rank ≈ 3141 / 5056 (#1 0.540, #20 0.492, #100 0.487). Two-model average (old FP + PeakFormer) did not help on holdout.
