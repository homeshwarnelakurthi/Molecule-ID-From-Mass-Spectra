# TTT (think → test → train): new models designed from what our tests showed

Date 2026-12-05. Deadline 2026-12-14 (9 days). Budget: ~30 Kaggle GPU h this week + Kaggle CPU (separate) + Colab.

## 1. What our tests already proved (the facts every design must respect)

| # | Fact | Source | Design consequence |
|---|---|---|---|
| F1 | fpnet2 is saturated: val BCE best at epoch 15, Tanimoto flat 0.413 from epoch 21 | out_fpnet2_s0..s2 logs | More epochs / same model = no gain. A new model needs **new information**, not more training. |
| F2 | Swapping in models trained on different data under stages fit on the old models' outputs loses (-0.031) | BASELINE-FULL 0.335 vs v12 0.366 | Every new model is trained **holdout-excluded** (same split as fpnet2 and the ranker rows), so its holdout outputs are honest and its consumers can be fit on them. |
| F3 | Class 2 is a **ranking** problem, not recall: 93.5% of e180 answers are in the pool, median in-pool rank 12, 47% below 25 | headroom_and_probes.md | The money is in telling the answer from **same-formula isomers**. |
| F4 | Hand-made fragment explanation separates same-formula isomers better than our whole ranker on class 2 (frag_score AUC 0.876 vs 0.790); neutral-loss flags alone are useless (AUC ~0.5) | frag_features.md | Physics of bond cleavage carries the isomer signal; a **learned** fragmentation scorer should beat the hand-set bond costs. |
| F5 | Forward models (ICEBERG/GLACIER) are the strongest DB-candidate evidence; disabling their re-order costs 0.018 | forward_models.md, GL0 = 0.400 | Spectrum-vs-structure physics evidence works on the real test. |
| F6 | Class 3 (52% weight) is a **detection** problem: generated lists hold the answer for 20-45% of molecules, but only ~15% of that is realised; the first detector broke on test because its features shifted (analog cosine ~1.0, score scales) | class3_next.md, test_duplicates.md | A class-3 detector must use **shift-free** features (within-molecule ranks, physics agreement), never raw scores or analog cosine. |
| F7 | Test = timsTOF, dense (~140-230 peaks), NP-like chemistry; train is mostly sparse public spectra; enveda-180 (1.15M spectra) is timsTOF but drug-like; positive mode has an electron-mass offset | eda_report.md | Train with **timsTOF-like noise** and weight timsTOF rows; NP chemistry comes from COCONUT/LOTUS negatives. |
| F8 | Hidden test molecules have 1-16 spectra (median 3), often both polarities and several adducts | eda_report.md | Pos and neg modes break **different bonds**; a model that reads all spectra of a molecule together sees evidence that per-spectrum averaging loses. |
| F9 | Public asset tiers together are worth only +0.014 on the exp356 stack; Engine 2 + frozen code hold ~0.08 | ASR 0.432, fork 0.514 | Our models must plug into **eligible slots** of the stack, and the Engine 2 ranker is the largest slot. |
| F10 | The exp356 stack has a free, eligible-shaped slot: **FR 3-25** (learned fragment re-ranker on ranks 3-25, ranks 1-2 locked, key = -rank + W·z). The public weights are not eligible, so the slot is off in clean | exp356 outer cell 21 | Our M1 drops into this slot with no change to the stack's code, and respects the rank-1 rule. |

## 2. Models

### M1. FragFormer: a learned fragmentation scorer for same-formula isomers (priority 1)
*Chemistry:* a CID spectrum is the set of bonds that broke plus the hydrogen shifts that went with them. Glycosidic and
ester bonds break first, aromatic rings almost never, retro-Diels-Alder splits flavonoid C rings, and positive vs negative
mode favour different cleavages. MetFrag-style costs are fixed guesses of these preferences; FragFormer learns them from
1.7M real spectra.

- **Input per (spectrum, candidate):** top-40 peaks (≥1% base, sqrt intensity, electron fix on enveda positive rows). Each
  peak is annotated against the candidate's fragments (our `scripts/features/frag.py`, depth ≤ 2, H-shift −2..+2):
  m/z/1000, intensity, mass defect, matched flag, min cost, bonds cut, H-shift k, fragment C/H/N/O/S/P counts, ring and
  aromatic fraction of the fragment, cut bond type (single C-C / C-hetero / double / aromatic / ring pair), neutral-loss
  formula counts. Plus one candidate token (rings, aromatic atoms, sugar units, heteroatom ratios) and one spectrum token
  (adduct one-hot ×10, polarity, CE, timsTOF flag).
- **Network:** transformer, 4 layers, d 128, 4 heads (~0.8M params) → scalar score.
- **Objective:** listwise softmax over a same-formula group: 1 true + up to 31 decoys. Decoys are same-formula PubChem /
  COCONUT / LOTUS structures plus 1-step generated edits of the true structure (hard negatives that teach it class-3 cases).
- **Data:** train-library spectra with holdout structures excluded (F2); 50% of samples from timsTOF rows (F7). Fragment
  annotation is CPU-heavy (5.5 ms per candidate): 100k groups × 32 candidates ≈ 5 CPU-h, so it is precomputed in 3
  parallel Kaggle **CPU** kernels (shards), then trained on GPU (~1-2 h).
- **Tests (gates):** G1 same-formula AUC on holdout class 2 > 0.876 (hand frag_score) with paired CI > 0; G2 as the FR 3-25
  model in a holdout replay of the exp356 slot, and as a stage-2 feature in our own pipeline; G3 one LB probe
  (exp356-asr-like base with our FR weights).
- **Plug points:** FR 3-25 slot (F10), Engine 2 ranker feature, class-3 generated-list ordering.
- **Expected:** the public FR slot is part of ASR's +0.014; ours should be at least as good there and adds class-3 value.

### M2. MolSet-FP: one fingerprint from all spectra of a molecule (priority 2)
*Chemistry:* [M+H]+ shows amines and protonated ethers; [M−H]− shows acids, phenols and sugars; Na adducts fragment less.
The same molecule seen in both modes constrains its structure far more than either spectrum alone (F8).

- **Network:** fpnet2 PeakFormer encoder (dim 384, 6 layers) **initialised from fpnet2.pt**, plus a spectrum token
  (adduct, polarity, CE, instrument) and 2 cross-spectrum attention layers over up to 8 spectra → Morgan-2048 head (BCE,
  same as fpnet2 so the downstream scoring code is unchanged) + element-count head + NP-pathway head (M4).
- **Data:** train spectra grouped by IK14 within and across libraries; each step samples a random subset of 1-8 spectra of
  a molecule (mixing polarities where available). timsTOF augmentation: 50-200 random noise peaks at 0.1-2% intensity,
  electron offset jitter ±0.55 mDa (F7). Holdout excluded (F2).
- **Training:** 12 epochs from fpnet2 init, LR 1e-4 cosine, bs 128 molecules, ~5 h T4.
- **Tests:** G1 holdout molecule-level retrieval MRR (ret_eval.py) > 3-seed ensemble 0.430, paired CI > 0, timsTOF subset
  reported separately; G2 swap into Engine 2 **with its ranker rows rebuilt** on M2 outputs (F2), holdout wMRR; G3 LB.
- **Expected:** single-spectrum Tanimoto is the ceiling of fpnet2 (F1); joint spectra are new information.

### M3. Shift-free class-3 detector + insertion (priority 3, CPU only)
- Refit the Result-A detector (class3_next.md) using only features that keep their meaning on test (F6): within-molecule
  percentile ranks and gaps, M1 agreement of rank 1 vs generated top-1, M2 fingerprint agreement, forward-model cosine
  ranks, NP-pathway agreement (M4). Drop analog cosine and raw scores.
- **Test:** holdout CV weighted gain over SAFE with class-1/2 tolerance −0.002 (as before), then one LB probe.
- **Expected:** class3_next measured +0.005 to +0.011 over v12 on holdout before the shift; the fix is what lets it work on test.

### M4. NP-pathway head (rides on M2, no extra run)
- Labels from SMARTS rules on training structures (flavonoid, terpenoid, alkaloid, phenylpropanoid, polyketide, glycoside
  count, fatty acid, peptide), multi-label. Candidate score = agreement between the predicted pathway and the candidate's
  rule label. Feeds M3 and the rankers; cheap evidence that does not shift between holdout and test.

### M5. Class-3 promotion scorer (score-driven insertion of generated candidates; CPU)
*Why:* public evidence says fixed slots lose (analog at rank 2 without promotion −0.006; NP fill of weak ranks 2-9
−0.003..−0.004), and our own fixed-slot rules (SAFE, v2 top-30 % K3 g3) put generated rows at a set rank whatever their
evidence. M5 decides per candidate whether it enters the list and where.

- **Units / labels:** gate2 holdout units (gate_sim2: base = v7 stage-2 DB top-25, generated pool = top-12 by gen_score +
  top-12 non-DB, official matching). Class 3 under strict / medium / lenient (training rows: medium only), class 1/2 with
  unfiltered generation. The answer is never in the library or the seed pool under any variant (class3_holdout.md).
- **Two calibrated LightGBM models, 5-fold OOF (folds = solution_meta.fold), 3 seeds:**
  P-gen = P(generated candidate is the answer); P-db = P(DB row at rank j is the answer). Sample weights = metric class
  weight / molecules of that class.
- **Promotion rule:** candidate c goes in front of the first DB row j with λ·P-gen(c) > P-db(j) (expected-RR order),
  only if P-gen(c) ≥ τ, at most g per molecule, never above rank k_min. (λ, τ, g, k_min) by 5-fold CV under a class-1/2
  tolerance of −0.001 (stricter than the −0.002 of class3_next / detector v2).
- **Features (primary arm, shift-safe):** generator rank/z (gz, fz, gr, gap, steps, n_seed, n_db, in_db, fp_ll ratio to
  the DB leader); **FragFormer** (M1) score of c and its difference to the DB leader / DB best / DB rank 2, z and rank in
  the union list; **MetFrag-lite** frag_ei / frag_score / frag_top10 and differences to the leader; Tanimoto of c to the
  DB leader, rank 2 and best of top 5, same formula as the leader; molecule: detector-v2 OOF p, m_libmax, r_margin,
  n_spectra, mass. No raw analog-cosine level, no DB-membership flag, no popularity (the v13a failure inputs).
  Secondary arms (reported, not gating): + generator analog-cosine levels (lib_s, lib1, n_lib, db_s); − FragFormer.
- **Evidence compute:** FragFormer + frag.py for DB top-25 and generated pool, 68,244 (molecule, candidate) rows —
  Kaggle CPU kernel `homeshwarrao/casmi26-c3s-ff` (input dataset `homeshwarrao/casmi26-c3s-cands`, built by
  `c3_scorer.py prep`); local parity on 5 molecules vs the M1 holdout scores: r ≥ 0.99999.
- **Code:** `scripts/class3/c3_scorer.py` (prep / cv / fit), `scripts/class3/c3_ffscore.py`, `kaggle_pkg/c3s_ff/`.

**Pre-registration (written 2026-12-06 ~03:45 UTC, before the evidence kernel finished and before any M5 evaluation):**

| quantity (CV, delta vs no generation) | predicted | range |
|---|---|---|
| class 3 medium | **+0.035** | +0.025 .. +0.050 |
| class 3 strict / lenient | +0.015 / +0.060 | |
| class 1, class 2 | ≈ 0 | −0.001 .. +0.001 |
| weighted (0.28/0.20/0.52), medium | +0.018 | +0.012 .. +0.026 |
| M5 minus v2 fixed-slot (top 30 %, K 3, g 3), weighted medium | +0.004 | 0 .. +0.010 |
| false-promotion rate (class 1/2 molecules where an inserted non-answer lands above the DB answer) | ≤ 2 % | |

References on the same units: SAFE c3 medium +0.022 (c1 −0.0005, c2 −0.0011); Result-A adaptive +0.044 (tol −0.002).

**Amendment (2026-12-06 ~03:50 UTC, before the real evidence arrived; made after a code test with a RANDOM FragFormer /
frag table, whose numbers are not results):** (1) the Tanimoto-to-DB features (tc_lead, tc_r2, tc_top5) move from the
primary arm to a secondary arm "+similarity": in the random-FF test they were the top P-gen inputs, and on this holdout
class-3 DB lists exclude every Tc ≥ 0.7 neighbour of the answer (strict pools), so "far from every DB row" partly encodes
the holdout construction, not chemistry; same-formula-as-leader stays. (2) The CV selection constraint on the training
folds is tightened from −0.001 to −0.0005 (the random-FF test showed selection optimism: training-fold −0.001 became
−0.003 out of fold on class 1). (3) A secondary arm "portable" (no detector-v2 p, r_margin, m_libmax: inputs a cell after the E2A list cannot compute) is added for the integration question. Predictions and the gate itself are unchanged.

**Gate (all must hold, primary arm):** (a) class-3 medium gain vs no generation, paired-bootstrap 95 % CI lower bound
> 0; (b) class 1 and class 2 point deltas ≥ −0.001 each; (c) false-promotion rate ≤ 3 % in each of class 1 and 2.
Reported but not gating: M5 vs v2 fixed-slot and vs SAFE (paired CI), strict/lenient, the secondary arms.
Caveats fixed in advance: the DB list is our v7 list, not E2A's (E2A is stronger on class 1, so the class-1 cost of a
promotion may be larger there); thresholds are CV-chosen on the same holdout (nested only at the fold level).

### Not doing (and why)
- Longer / bigger fpnet2 (F1). Full-data retrains without refitting consumers (F2). FP-bank model (V4G +0.004).
- Pure retrieval-loss fpnet (ablation B: −0.137). De novo generator (too little time; class 3 is detection-limited, F6).
- Test-set molecular networking (public offline −0.003).

## 3. TTT protocol (every model, no exceptions)
1. **Think:** write the hypothesis and the expected G1 number here before any run.
2. **Test small:** DRY_RUN (speed, memory, projected steps) + a 1% data run that must overfit.
3. **Train:** full run, holdout-excluded, checkpoints every 20 min, resume-safe.
4. **Gate G1** (component metric on holdout, paired bootstrap CI > 0). Fail → record, stop.
5. **Gate G2** (whole-pipeline holdout replay, wMRR paired CI). Fail → record, stop.
6. **Gate G3** (one LB probe, prediction pre-registered in the submission message). Rank 1 changes only through the main model.
7. Record every result in this file, pass or fail.

## 4. Schedule
| Day | GPU | CPU | Gate |
|---|---|---|---|
| Dec 5 | M2 DRY_RUN → full run | M1 fragment-annotation shards ×3 | — |
| Dec 6 | M1 train | M3 feature table | M2 G1 |
| Dec 7 | M2 seed 2 (if G1 passes) | M1 holdout scoring | M1 G1 |
| Dec 8-9 | Engine 2 rows on M2, FR-slot build | M3 refit | G2 for M1/M2/M3 |
| Dec 10-11 | — | — | G3 LB probes (≤5/day) |
| Dec 12-13 | final combos | name-cleaning pass, NOTICE | user confirms 2 finals |
| Dec 14 | — | — | deadline |

## 5. Log
- 2026-12-05 M3 core done: shift-free detector, +0.0023 / +0.0058 / +0.0097 over SAFE (strict/medium/lenient), CIs > 0;
  no LB probe until M1/M2/M4 inputs are added (research/class3_detector_v2.md).
- 2026-12-05 M2 MolSet-FP: kernel homeshwarrao/casmi26-train-molset v2 running (30 epochs). At step 0 (no training) the
  multi-spectrum set already beats fpnet2's averaged probabilities on fpnet2's val structures: Tanimoto 0.463 vs 0.449,
  retrieval top-1/2000 0.579 vs 0.536.
- 2026-12-05 M1 data: kernels casmi26-fragformer-data-s0/s1/s2/ho running (CPU). Trainer
  kaggle_pkg/train_fragformer/train-fragformer.py written and smoke-tested on the tiny outputs (G1 report written).
  Watch-out: training decoys are random same-formula structures (tiny-run proxy AUC 0.94) while the holdout's
  same-formula decoys are the ranker's top-100 (much harder: proxy AUC 0.57-0.80 on the tiny set). If G1 fails on that
  gap, the fix is hard-negative training groups built from a ranker's top candidates.
- 2026-12-05 **M1 FragFormer G1 PASSED** (kernel casmi26-train-fragformer v1, 59.4k steps / 92k groups, 2.7 h T4).
  Holdout same-formula AUC, molecule level: class 2 ff 0.933 vs proxy 0.819 vs ranker 0.790 (d ff-ranker +0.143
  [+0.114, +0.174]); same-formula MRR 0.599 vs ranker 0.308. Class 1 ff 0.831 < ranker 0.972 (expected: library match
  wins there). Val AUC 0.95 flat from step 7k; shortcut check: AUC by decoy source 0.93-0.96 (LOTUS 0.875, small n).
  G2-lite on the v12 holdout top-100 pools (score = z(ranker) + w*z(ff)): class 2 MRR 0.129 -> 0.255 (w 1), class 1
  flat; weighted gain +0.022 [+0.017, +0.028] (w 1, no lock), +0.015 [+0.012, +0.017] with rank 1 locked (w 1).
  The FR 3-25 slot form gains only +0.003 (answers sit beyond 25), so the plug point is a top-100 re-rank / ranker feature.
- 2026-12-05 **FFX** (kaggle_pkg/exp356_ffx, kernel casmi26-exp356-ffx v1): exp356-asr + one last cell that re-orders
  ranks 2-25 with key -log(rank) + 1.0 * z25(FragFormer, mean over the molecule's spectra), rank 1 locked. Holdout
  calibration of exactly this form (z over the top 25): +0.0073 [+0.0052, +0.0095] weighted (class 2 0.129 -> 0.165).
  Local parity check against the training-time holdout scores: corr 0.99999. Pre-registered LB: 0.437 (0.428-0.445).
  Unmeasured risk: class-3 generated candidates on ranks 3-25 (holdout class 3 has no answers in its pools).
- 2026-12-05 M2 MolSet-FP trained (30 epochs, 4.5 h T4): val molecule Tanimoto (all spectra) 0.511 vs 0.463 at step 0
  and fpnet2 averaged 0.449; retrieval top-1/2000 0.701 vs 0.536; single-spectrum Tanimoto 0.420 (fpnet2 0.413).
  Holdout G1 (kernel casmi26-eval-molset, CPU) running.
- 2026-12-05 E2 v2 (our Engine 2, full rows, on clean) scored 0.449: now the best eligible base. Next: E2 v2 + ASR
  asset switches + FFX last cell.
- 2026-12-05 **M2 MolSet-FP G1 PASSED** (kernel casmi26-eval-molset; PubChem +-10 ppm pools, median 7,110 candidates,
  1,738 holdout molecules): MRR@25 0.4799 vs 3-seed fpnet2 ensemble 0.4302: **+0.0496 [+0.0388, +0.0606]**; top-1
  0.371 vs 0.319. Every subset improves: e180/timsTOF 0.575 vs 0.500, np_ex 0.391 vs 0.351, public 0.414 vs 0.386;
  class 1 0.479 vs 0.461, class 2 0.536 vs 0.470, class 3 (nearest-structure retrieval) 0.391 vs 0.347.
  Next: G2 = Engine 2 with ranker rows rebuilt on M2 outputs (F2), then LB.
- 2026-12-05 M2 -> Engine 2 (G2 in progress): scripts/engine2/e2_engine.py FPModels takes a single `molset*.pt` (one
  fingerprint per molecule from its first 8 spectra, log-odds in the PeakFormer space; instrument family per spectrum
  from the library / test rows); build_rank_rows.py passes the families. Local check: finite 2048-d log-odds, corr
  0.93-0.96 with fpnet2. Rows kernels casmi26-engine2-rows-e2m-s0..s2 (same 9,330 queries / seeds as e2v1) running;
  then casmi26-engine2-eval-ours-molset vs casmi26-engine2-eval-ours v2 (fpnet2, all three e2v1 shards) on the holdout.
- 2026-12-05 E2A (E2 v2 + public asset tiers) and E2AX (+ FFX) kernels pushed; E2A auto-submits (pre-registered 0.460,
  0.445-0.470); E2AX submits only if FFX beats ASR (0.432).

- 2026-12-05 11:55 UTC — **FFX v1 (submission 59378530) = 0.430** vs ASR 0.432 (−0.002); pre-registered 0.437 (range 0.428–0.445). Inside the range but no gain: the FragFormer ranks-2–25 re-order does not transfer to LB at w 1.0 (holdout +0.007 did not hold; likely class-3 generated candidates on ranks 3–25, which the holdout could not measure). E2AX auto-submit is therefore skipped (its rule was FFX > 0.432). M1 is parked as an overlay; keep it only as a candidate Engine-2 ranker feature, to be judged on the holdout first.

- 2026-12-05 ~15:00 UTC — **M2 G2 (Engine 2 rebuilt on MolSet) = NULL, not adopted.** Same 1,217 holdout molecules, same 3-shard row set (9,330 queries), only the fp model differs (eval-ours v2 = fpnet2×3 vs eval-ours-molset = molset.pt). Paired bootstrap, blend list: class 1 −0.0063 [−0.019, +0.006] (W/L 26/30), class 2 +0.0041 [−0.000, +0.008] (W/L 28/10), weighted (0.28/0.20) −0.0009 [−0.004, +0.003]. pv list similar (−0.0005). Recall identical (0.978 / 0.205): the candidate pool does not depend on the fp model, so M2's +0.050 retrieval gain (G1, PubChem ±10 ppm pools) is mostly already captured by Engine 2's other features. Class 2 shows a small, nearly significant gain; class 1 a small loss. Decision: keep fpnet2 in the E2 submission line; possible follow-up is adding molset logits as extra features (both models) rather than a swap.

- 2026-12-05 ~16:10 UTC — **M1 → Engine 2 ranker feature (e2f) started.** New block `ffx` in scripts/engine2/e2_engine.py (env E2_FF=<fragformer.pt>): FragFormer listwise score per candidate, mean over the query's first 3 spectra, all candidates up to 800 per list; features = value, rank-norm, minus list max, z within list (4). Added to BOTH rankers: pv (`base`+`ffx`, 35 feats; carries 0.88 of the blend) and ours (51+4). Rows store `pv_blocks`; old rows still load as `base`. Leak check: FragFormer used the same train_exclude_rows.npy + exclude_ik14_full.txt as fpnet2, so the row queries (fully excluded structures) are unseen by it. Local parity vs training-time holdout scores: median r 1.000 (min 0.906, 3 vs all spectra); ~800 pairs/s/core. Rows kernels casmi26-engine2-rows-e2f-s0..s2 (same 9,330 queries, seed 2026, fpnet2) pushed; watcher pushes casmi26-engine2-eval-ours-ff on completion. G2 = paired vs eval-ours v2 (blend weighted 0.28/0.20). Pre-registered: class 2 +0.02 to +0.06 (FF same-formula AUC 0.93 vs 0.79), class 1 within ±0.01.
  - e2f v1 rows were killed (exit -9, out of memory) in the first batch: FragFormer CPU inference peaks at ~2.4 MB per pair in a batch, so the 4,096-pair batch added ~10 GB on top of the Engine-2 library. Fixed: pair_batch 256, FF_MAXC 400 (local peak 1.2 GB, same speed ~420 pairs/s/core). Re-pushed as v2. Note: a killed run still shows KernelWorkerStatus COMPLETE (the driver catches the child's exit), so watchers must check the log for "done ->", not the status.

**2026-12-05 22:30 UTC — M1 e2f G2 result (eval-ours-ff vs eval-ours v2 fpnet2, 1,217 holdout mols, paired bootstrap 4k).**
Pre-registered: class 2 +0.02..+0.06, class 1 within ±0.01.
| list | class 1 Δ [95% CI] | class 2 Δ [95% CI] | weighted 0.28/0.20 |
|---|---|---|---|
| blend | −0.0118 [−0.033, +0.009] | **+0.0128 [+0.005, +0.021]** | −0.0008 [−0.007, +0.005] |
| pv | −0.0136 [−0.033, +0.007] | +0.0119 [+0.004, +0.020] | −0.0014 |
| ours | −0.0012 [−0.023, +0.021] | +0.0159 [+0.008, +0.024] | +0.0028 [−0.004, +0.009] |
Recall unchanged (0.978 / 0.205). Verdict: class-2 gain is real but below prediction; class 1 is slightly worse (noise-level). Weighted ≈ 0 → **G2 not passed; not submitted.** Possible follow-up: use the ffx ranker only when no confident library match exists (class-2-like routing).

**2026-12-05 23:00 UTC — X2 rows (second draw) started.** All 9,330 fpnet2-unseen structures are already used, so more rows = a second
sampling draw (seed 7: different library group / spectra per structure). Kernels casmi26-engine2-rows-e2s7-s0..s2 (fpnet2, no ffx);
eval casmi26-engine2-eval-ours-x2 trains on e2v1 + e2s7 (~1.4M rows). Pre-registered vs eval-ours v2 (blend): weighted
+0.002 to +0.008, class 1 and class 2 both >= 0. Gate: weighted CI lower bound > -0.002 and mean > +0.003 to submit.

**2026-12-05 ~22:55 UTC — E2A v2 (59397789) = 0.472.** Pre-registered 0.460 (0.445-0.470): slightly above range. +0.023 over E2 v2 (0.449);
public asset tiers are worth more on top of our Engine 2 (+0.023) than on clean (+0.014). **E2A is the new eligible base.**
Public-notebook scan (research/public_nb_ideas_2026-12-05.md): 0.517->0.524 public gains are routing tweaks worth ~1 molecule each
(<= +0.004, inside LB noise +-0.016); none adopted. Candidate for a later MoE step: per-query Engine-2 fusion weight ALPHA.

**2026-12-06 02:51 UTC — X2 result (eval-ours-x2: e2v1+e2s7 ~1.4M rows vs eval-ours v2, paired bootstrap).**
blend: class 1 +0.0032 [-0.005, +0.011], class 2 +0.0014 [-0.001, +0.004], weighted **+0.0012 [-0.001, +0.003]**.
pv: weighted +0.0009. ours: class 1 +0.011 [+0.002, +0.021], weighted +0.0029 [+0.000, +0.006].
Both classes >= 0 as predicted, but the weighted gain is below the +0.003 gate (pre-registered +0.002..+0.008). **Not submitted.**
Reading: a second draw of the same structures saturates; more Engine-2 rows need new structures (k-fold fpnet2), not resamples.

**2026-12-06 ~04:00 UTC — E2PW (two-expert router) built.** kaggle_pkg/exp356_e2pw (build_e2pw.py): E2A + per-molecule Engine-2
fusion weight in frozen cell 45: ALPHA 0.3 when the Engine-1 library match lib_max >= 0.825, else 0.6 (unchanged). Cannot be
holdout-tested (holdout covers Engine 2 alone), so LB only. Pre-registered: 0.474 (range 0.465-0.480); LB noise ~+-0.016, so
a result inside the range is "no detectable effect". Running in parallel: M5 class-3 promotion scorer (separate agent).

**2026-12-06 ~04:30 UTC — M5 class-3 promotion scorer: holdout result (gate FAILED, not integrated).**
Evidence kernel homeshwarrao/casmi26-c3s-ff v1 (Kaggle CPU, 8.5 min; FragFormer + frag.py for 68,244 holdout rows,
dataset homeshwarrao/casmi26-c3s-cands). CV log: data/holdout_lenient/gate2/c3s_cv.log, numbers c3s_cv.json.
5-fold CV, delta vs no generation, paired bootstrap 95 % CI (2,000):
| arm | c1 | c2 | c3 strict / medium / lenient | weighted medium | false promo c1 / c2 | vs v2 fixed-slot (W medium) |
|---|---|---|---|---|---|---|
| SAFE (ref) | −0.0003 | −0.0004 | +.011 / +.021 / +.039 | +0.0109 | — | — |
| v2 fixed-slot (ref) | −0.0013 | −0.0003 | +.015 / +.031 / +.053 | +0.0155 | — | 0 |
| **M5 shift-safe (primary)** | **−0.0039 [−0.0078, −0.0007]** | +0.0034 [−0.003, +0.011] | +.022 / **+.056 [+.038, +.074]** / +.096 | +0.0285 [+.019, +.038] | **7.3 % / 8.6 %** | +0.013 [+0.005, +0.021] |
| + similarity | −0.0021 | +0.0004 | +.026 / +.062 / +.101 | +0.0315 | 6.5 / 7.8 % | +0.016 [+0.008, +0.024] |
| + analog levels | −0.0035 | +0.0006 | +.018 / +.041 / +.076 | +0.0203 | 4.6 / 5.8 % | +0.005 [−0.002, +0.012] |
| − FragFormer | −0.0016 | −0.0032 | +.014 / +.043 / +.069 | +0.0213 | 4.0 / 6.7 % | +0.006 [−0.001, +0.013] |
| portable (E2A inputs) | −0.0012 | +0.0011 | +.013 / +.031 / +.043 | +0.0158 | 4.0 / 4.5 % | +0.000 [−0.004, +0.005] |
P-gen OOF AUC 0.935 (no-FF 0.917), P-db 0.963; top P-gen input = FragFormer minus DB leader (gain share 0.23).
Against the pre-registration: class 3 medium +0.056 is above the predicted range (+0.025..+0.050) and gate (a) passes;
but gate (b) fails (class 1 −0.0039, CI entirely below 0, vs ≥ −0.001) and gate (c) fails (false promotion 7-9 % vs ≤ 3 %).
CV picked k_min = 0 (rank-1 promotion allowed) in 4/5 folds; the training-fold class-1 constraint (−0.0005) did not
hold out of fold — selection optimism over 361 policies. **Verdict: FAIL; kaggle_pkg/exp356_c3s not built.**
What it shows: score-driven promotion with FragFormer evidence beats fixed slots on class 3 (+0.013 weighted over v2
fixed-slot, CI > 0) and FragFormer is the strongest promotion signal (−FF arm loses ~0.007 weighted); the cost is
rank-1 promotions over correct class-1 leaders. The portable arm (what an E2A cell could compute) keeps only the
fixed-slot level. A follow-up must be pre-registered anew: k_min ≥ 1 forced (no rank-1 promotion) or a class-1 guard
(no promotion over a leader with library match ≥ 0.8), and policy selection on held-out folds with a margin; it also
needs our generator running inside E2A (library build + seed pool), which the current E2A notebook does not have.

### M5b. Class-1-safe promotion scorer (pre-registration, written 2026-12-06 ~04:45 UTC, before any M5b run)
Same units, evidence (casmi26-c3s-ff v1), P-gen / P-db features and arms as M5; changes only:
- (a) **no promotion to rank 1**: floor rank k_min ∈ {2, 3, 4} (list position ≥ 2);
- (b) **library guard**: no promotion at all when the DB leader's library match m_libmax ≥ 0.8 (our first-stage lib_max of
  rank 1; in E2A the proxy is `frozen_candidate_evidence.library_max` of rank 1, the quantity the public weak-group rule
  thresholds at 0.825);
- (c) **nested CV**: for each outer fold f, P-gen / P-db for f come from models fit on the other 4 folds, and for each
  training fold g from inner models fit on the 3 remaining folds; the policy (λ, τ, g, k_min) is selected on the
  training folds only, with a safety margin: training-fold class-1 and class-2 deltas ≥ 0 (tolerance −0.001 + margin
  0.001); it is then applied to fold f. Reported numbers are outer-fold only.
- (d) primary (shift-safe) and portable (E2A inputs: no detector p, r_margin, m_libmax as model inputs; the guard (b)
  still applies) are reported separately; each has its own gate verdict.

Predictions (outer CV, vs no generation): primary class 3 medium **+0.030** (+0.020..+0.040), class 1 −0.0005..+0.0005,
class 2 ≥ −0.001, false promotion ≤ 3 %, weighted medium +0.015; portable class 3 medium +0.022 (+0.012..+0.030).
Gate per arm (all): class-3 medium CI lower bound > 0; class 1 point delta ≥ −0.001 and its 95 % CI upper bound ≥ 0;
false-promotion rate ≤ 3 % in class 1 and in class 2. If the portable arm fails, there is no E2A integration (the
primary arm needs v12 tables that E2A does not compute).

**2026-12-06 ~05:10 UTC — M5b result (nested outer-fold CV; log data/holdout_lenient/gate2/c3s_cv_m5b.log, json c3s_cv_m5b.json).**
Library guard (leader m_libmax ≥ 0.8) blocks 69.5 % of class 1, 7.0 % of class 2, 12.2 % of class 3 (medium).
| arm | c1 | c2 | c3 strict / medium / lenient | W medium | false promo c1 / c2 | vs SAFE (W medium) | gate |
|---|---|---|---|---|---|---|---|
| primary (shift-safe) | −0.0008 [−0.0021, +0.0000] | +0.0011 | +.005 / **+.016 [+.009, +.023]** / +.026 | +0.0080 | 1.4 % / 2.5 % | −0.0029 [−0.0072, +0.0018] | **PASS** (c1 CI upper bound 0.0000, at the limit) |
| portable (E2A inputs) | −0.0008 [−0.0021, +0.0000] | +0.0009 | +.007 / +.019 [+.012, +.027] / +.032 | +0.0099 | 1.6 % / **3.8 %** | −0.0010 [−0.0053, +0.0034] | **FAIL** (class-2 false promotion) |
Below the predictions (primary class 3 +0.016 vs +0.030 predicted; portable +0.019 vs +0.022). Removing rank-1
promotion and selecting under nested CV removes most of M5's gain: both arms are now at or below the SAFE rule (v12 gate),
which is itself simpler. Per the pre-registration (portable arm failed) there is **no E2A integration; exp356_c3s not built.**

### E2PW result (2026-12-06)
- Submission 59426788, LB **0.469** vs pre-registered 0.474 (range 0.465-0.480); E2A base 0.472.
- Delta -0.003, inside LB noise (about ±0.016) and in range, but not an improvement. Per-molecule Engine-2 weight is **not adopted**; E2A (0.472) stays the eligible base.
- Kaggle queue: needed 4 delete-and-re-push cycles (04:00-06:25 UTC) before it started.

### Engine-2 model ensemble, offline holdout test (2026-12-06 ~14:00 UTC)
scripts/analysis/e2_list_ensemble.py: RRF of the blend lists of our 4 Engine-2 rankers (base fpnet2, ff = FragFormer feature,
molset, x2), 1,217 holdout molecules, paired bootstrap vs base. No new compute (existing eval outputs).
- Singles: ff -0.0008, molset -0.0009, x2 +0.0012 (none passes alone).
- RRF of 2-4 rankers: positive in almost every combination; best base+ff+molset (K 3) **+0.0034 [+0.0012, +0.0058]**
  (class 1 0.799 -> 0.806, class 2 0.147 -> 0.153); all four (K 3) +0.0028 [+0.0005, +0.0052].
- Picked from ~30 configurations, so the true gain is likely ~+0.002-0.003. Passes the Engine-2 gate only narrowly.
- Inside E2A the Engine-2 list is only one input to the fusion (weight 0.6), so the LB effect is expected at ~+0.002,
  well inside LB noise (+-0.016). Building it needs full-data ff and molset rankers plus FragFormer and MolSet inference
  inside the E2A notebook (about a day of build + GPU).

### E2FF100. FragFormer re-rank of the Engine-2 top-100 list (pre-registration, written 2026-12-06 ~14:35 UTC, before any run)
*Idea:* FFX failed because it re-ordered E2A's final ranks 2-25 (answers beyond 25, class-3 risk); e2f failed because a
ranker feature cost class 1. Here FragFormer re-orders **only the Engine-2 list** (top 100 unique keys by the blend score)
before the frozen fuse2 RRF (Engine 1 1/(3+r), Engine 2 0.6/(3+r)), so Engine 1's library match still anchors class 1.

- **Data:** the eval-ours v2 setup exactly (1,217 class-1/2 holdout molecules, e2v1 rows s0-s2, fpnet2 x3; rankers
  identical, FragFormer is NOT a ranker feature). New opt-in dump (`eval_holdout.py --dump-top 100`): per molecule the
  top 100 unique tautomer-canonical keys in blend order with blend / pv / ours scores and the FragFormer score (mean over
  the first 3 spectra, M1 checkpoint, holdout-excluded). Run in 3 molecule shards on Kaggle CPU
  (casmi26-engine2-eval-ours-dump100-s0..s2). Sanity: blend MRR of the dumped lists must equal eval-ours v2
  (c1 0.7989, c2 0.1465).
- **Score:** key = z100(blend) + w * z100(ff) (z over the molecule's top-100 list), w in {0, 0.1, ..., 2.0};
  class-1 guard g in {none; lock rank 1; no change when the pv top-1 minus top-2 probability margin >= t, t in
  {0.05, 0.1, 0.2, 0.3, 0.5}}. Output = re-ordered top 40 (what E2A's fuse2 consumes); metric MRR@25 of that list.
- **Selection:** 5-fold CV over molecules (fixed seed, stratified by class); (w, g) chosen on the 4 training folds by
  the weighted delta 0.28*dc1 + 0.20*dc2, applied to the held-out fold. All reported numbers are out-of-fold. The final
  (w, g) for the build = the choice on all molecules, used only if the OOF gate passes.
- **Baseline:** the Engine-2 blend list itself (same dump).
- **Headroom (known before the run, from eval-ours v2 per-molecule):** class 2 answers are in the top 25 for 20.6 % of
  molecules (recall 20.5 %), 8.7 % at ranks 2-25: the class-2 ceiling is about +0.06 (weighted +0.012); class 1 has
  23.7 % at ranks 2-25 and 4 % beyond 25.

| quantity (OOF, delta vs the Engine-2 blend list) | predicted | range |
|---|---|---|
| class 2 | **+0.012** | +0.004 .. +0.025 |
| class 1 | 0.000 | -0.004 .. +0.003 |
| weighted 0.28*c1 + 0.20*c2 | **+0.003** | 0 .. +0.007 |
| chance the gate passes | ~30 % | |

**Gate (all must hold, OOF):** weighted mean >= +0.005 with paired-bootstrap (4,000, stratified by class) 95 % CI lower
bound > 0, and class-1 delta >= -0.002. Pass -> build kaggle_pkg/exp356_e2ff100 (E2A + this re-rank of the Engine-2
list before fuse2), private kernel homeshwarrao/casmi26-exp356-e2ff100, smoke only, no submission by this agent.
Fail -> record, no build. Caveat fixed in advance: the LB effect is diluted by the 0.6 RRF weight and Engine 1, and the
holdout has no class-3 answers (class-3 effects unmeasured).

### E2ENS pre-registration (written 2026-12-06, before any E2ENS run or LB result)
E2ENS = E2A (LB 0.472) whose Engine-2 list (frozen cell 32 output, consumed by fusion cell 45, the ICE union and the rank-2
insert) is the RRF (score sum 1/(3 + r), equal weights, 40-key lists) of three Engine-2 rankers fitted at run time on our rows:
base (fpnet2, rows e2v1 = E2A), ff (+ FragFormer feature, rows e2f) and molset (MolSet-FP logits, rows e2m). Config fixed in
advance: base+ff+molset, K 3 (offline holdout +0.0034 [+0.0012, +0.0058] weighted, picked from ~30 configurations; same
fusion code re-checked locally on the eval lists: +0.0034; top-25 order differs from base on 1,155/1,217 holdout molecules,
rank 1 on 87). Builder kaggle_pkg/exp356_e2ens/build_e2ens.py, runner scripts/engine2/e2_ens_runner.py.
- **Predicted LB 0.474 (range 0.465-0.482).** Engine 2 is one fusion input (weight 0.6 behind the main list), so the expected
  effect is ~+0.002, well inside LB noise (about +-0.016): a result in range means "no detectable effect", not a gain.
- Fallback rule (pre-set): if the ff or molset branch fails at run time, the runner fuses the rankers that are left (base alone
  = E2A) and logs `E2ENS:`; a run with a dropped member is not E2ENS and is not to be submitted as such.

**2026-12-06 ~16:15 UTC — E2FF100 result: gate FAILED, not built.** Kernels casmi26-engine2-eval-ours-ff-dump100-s0..s2
(Kaggle CPU, ~85 min each, FragFormer on 89k top-100 candidates in 3 min per shard); dumps in
kaggle_pkg/out_e2dump100_s*/eval/dump_top100.json, CV `scripts/analysis/e2ff100_cv.py` -> out_e2dump100_s0/eval/e2ff100_cv.json.
Sanity: dumped blend lists c1 0.8004 / c2 0.1453 vs eval-ours v2 0.7989 / 0.1465 (same answer rank for 95 % of molecules;
run-to-run CPU nondeterminism of the channels / GBM, both directions).
| OOF (5-fold, delta vs blend list) | mean | 95 % CI | W/L |
|---|---|---|---|
| class 1 | +0.0034 | [-0.0087, +0.0165] | 25 / 15 |
| class 2 | +0.0060 | [+0.0028, +0.0096] | 25 / 2 |
| weighted 0.28/0.20 | **+0.0022** | [-0.0014, +0.0058] | |
CV picked w 0.1 with the pv-margin guard t 0.2 in all 5 folds (= the full-data pick). Against the pre-registration:
weighted +0.0022 is inside the predicted range (0..+0.007) but below the +0.005 gate and its CI includes 0; class 2 +0.006
is at the low end of the predicted range. In-sample curves: every w >= 0.3 loses (no guard w 1.0: class 1 -0.135;
lock rank 1, w 1.0: class 1 -0.009, class 2 +0.004). **Why it differs from the v12 G2-lite (+0.022):** among molecules
whose answer is in the Engine-2 top 100, the blend order already has MRR 0.82 (class 1) / 0.68 (class 2) while FragFormer
alone has 0.50 / 0.50. Engine-2 lists span several formulas inside +-10 ppm and the blend already uses library / analog /
fpnet2 evidence; FragFormer was trained on same-formula groups, so on these pools it is the weaker scorer, and the class-2
answers that remain mis-ranked are few (8.7 % at ranks 2-25). Verdict: no build, no LB probe. Code kept for reference:
kaggle_pkg/exp356_e2ff100/{e2ff.py, build_e2ff100.py} (e2ff.py parity vs e2_engine.compute_ff: max |diff| 5e-7).
- Build (2026-12-06, before any LB result): kernel homeshwarrao/casmi26-exp356-e2ens (private, GPU, COMMIT_MODE smoke) COMPLETE in
  ~64 min. Engine 2 on the 12 smoke molecules: all three members live, 1,967 s (setup 162, channels 69, MetFrag + FragFormer 24,
  fit + score per ranker 562 / 599 / 551 s); fused list differs from the base list in top-25 order on 12/12, rank 1 on 0/12.
  submission.csv 400 rows, unique ids, 1-25 candidates. The only Traceback is p5tail's smoke-only check (12-molecule Engine-1
  rerun vs 400-row placeholder; caught, file kept; it does not apply in the scoring rerun). CPU probe on all 400 visible
  molecules (homeshwarrao/casmi26-e2ens-timing, first runner version): Engine 2 ~95 min on CPU only (channels 5.2 s/molecule,
  MetFrag 10 min, FragFormer 6 min, three ranker fits ~42 min); hidden-test estimate on the GPU notebook ~1.5 h for Engine 2,
  about +25 min over E2A, inside the 4 h Engine-2 timeout.

### Engine-2 fusion weight sweep, pre-registration (2026-12-06 ~21:10 UTC, before any run)
E2A with one global Engine-2 weight ALPHA in frozen cell 45 (was 0.6), built by build_e2pw.py <alpha> 0 <slug>:
- E2W085 (ALPHA 0.85, kernel casmi26-exp356-e2w085): predicted LB 0.474 (range 0.462-0.484).
- E2W120 (ALPHA 1.2, kernel casmi26-exp356-e2w120): predicted LB 0.473 (range 0.455-0.486).
Reasoning: 0.6 was tuned for the public Engine 2; ours is weaker on class 1 but stronger on class 2, and E2PW (0.3 on
library matches) lost 0.003, a weak hint that more Engine-2 weight is the better direction. LB-only; noise +-0.016.

### E2ENS result (2026-12-07 02:00 UTC)
Submission 59454959, LB **0.459** vs pre-registered 0.474 (range 0.465-0.482); E2A base 0.472. Delta -0.013, **below the
predicted range**: the holdout gain (+0.0034 on Engine 2 alone) did not transfer. Not adopted. Possible causes: the extra
rankers (FragFormer feature, MolSet) behave differently on timsTOF test spectra than on the holdout, or the hidden-test run
hit a time guard (runtime +25 min). E2A stays the base.
- 2026-12-07 03:51 UTC — **E2W085 (59459070) = 0.460** vs pre-registered 0.474 (0.462-0.484); just below range. More Engine-2
  weight (0.85) is worse than 0.6. Together with E2PW (0.3 on library matches) = 0.469, 0.6 looks close to the best weight.
- 2026-12-07 06:32 UTC — **E2W120 (59462528) = 0.472** vs pre-registered 0.473 (0.455-0.486); equal to E2A. The weight curve
  0.6 -> 0.472, 0.85 -> 0.460, 1.2 -> 0.472 is not monotonic, so the differences are LB noise (one or two public molecules),
  not a real trend. Conclusion: the Engine-2 fusion weight is not a lever on the public LB; stop sweeping it.

### M5c. Forward-model (ICEBERG / GLACIER) evidence for generated class-3 candidates (pre-registration, written 2026-12-07 ~06:45 UTC, before any forward prediction for the generated pool and before any M5c evaluation)
*Why:* class3_next.md section 4 item 2 (never tested in this form). Forward cosine is our strongest DB-candidate evidence
(GL0 −0.018 on LB), but the generated pool has never been scored with it; M5/M5b had FragFormer + MetFrag-lite only.
Prior negative evidence, known before this run: `kaggle_pkg/class3_fwd_verify` (2026-12-01) scored an older top-12
generated roster on native [M+H]+ spectra only and tested a fixed-slot swap rule (challenger beats the inserted leader by
median cosine ≥ 0.03): medium weighted +0.0011 [−0.0002, +0.0025], gate not passed. M5c differs: same spectra / proxies
as the DB cache (fwd_holdout_150), ICEBERG and GLACIER, used as model features with score-driven insertion.

- **Units / labels:** exactly M5b (gate_sim2 units, base = v7 DB top-25, pool = top-12 by gen_score + top-12 non-DB,
  official matching; class 3 strict / medium / lenient, training rows medium; class 1/2 unfiltered generation).
- **Evidence compute:** private Kaggle GPU kernel `homeshwarrao/casmi26-c3-fwd` (kaggle_pkg/c3_fwd), input private dataset
  `homeshwarrao/casmi26-c3-fwd-cands` (all 24,641 generated (molecule, candidate) rows of c3s_cands + the ~3k DB top-25
  rows missing from the fwd_holdout_150 cache + a 500-row parity sample of cached DB rows). Same code path as the DB cache:
  `fwd_features.py` (casmi26-fwd-models runner, msg_all ICEBERG and MSG GLACIER checkpoints, `--holdout`, CE default 35,
  [M+NH4]+ / [M−H2O+H]+ as [M+H]+ proxies, GLACIER [M+H]+ only), per-spectrum pairs saved. Parity gate before use: cached
  vs recomputed DB cosines r ≥ 0.99 (else stop and report).
- **New features (both P-gen and P-db rows), FWD set:** ice_mean, ice_max, gl_mean, gl_max, ice_ncov; margins vs the DB
  leader (ice_d_lead, gl_d_lead, on fwd mean cosine) and vs the best DB top-25 row (ice_d_best, gl_d_best); z and rank of
  the candidate's mean cosine within the union (DB top-25 ∪ generated pool) for ICEBERG and GLACIER; fwd_z = mean of the
  two z's. Missing (no covered spectrum) = NaN.
- **Arms:** (A) *primary* = M5b primary features + FWD; (B) *portable* = M5b portable (no detector p, r_margin, m_libmax
  as inputs) + FWD; (C) reference = M5b primary without FWD, re-run in the same code (isolates the FWD increment);
  (D) report-only *fwd-lean* = GEN_SAFE + FWD + same_f_lead + n_spectra + mass (no FragFormer / MetFrag).
- **Policy family (M5b):** expected-RR insertion: c goes in front of the first DB row j with λ·P-gen(c) > P-db(j), only if
  P-gen(c) ≥ τ, at most g rows; **never rank 1** (kmin ∈ {1, 2, 3}, list position ≥ 2); **library guard**: no insertion
  for molecules whose DB leader library match m_libmax ≥ 0.8; grid λ ∈ {0.5..3}, τ ∈ {0.02..0.3}, g ∈ {1, 2, 3, 5}.
- **Nested CV over molecules** (folds = solution_meta.fold): outer fold f gets P-gen / P-db from models fit on the other 4
  folds; training folds get inner OOF probabilities from 3-fold-inner models; the policy is chosen on the training folds
  only (max medium weighted gain s.t. training-fold class-1 and class-2 deltas ≥ 0), then applied to fold f. All reported
  numbers are outer-fold. 3 LightGBM seeds, M5 hyper-parameters unchanged.
- **Predictions (outer CV):** arm A class 3 medium **+0.020** vs no generation (range +0.012..+0.030), class 1
  −0.0008..0, class 2 −0.001..+0.002; weighted medium gain over SAFE **−0.001** (range −0.005..+0.004); FWD increment
  (A − C) weighted medium +0.002 (0..+0.005). P-gen OOF AUC +0.005..+0.015 over C. Chance the gate passes: ~20 %.
- **Gate (per arm, all must hold; deltas vs no generation unless stated):** (1) weighted medium gain over SAFE ≥ +0.004
  with paired class-stratified bootstrap (2,000) 95 % CI lower bound > 0; (2) class 1 delta ≥ −0.001; (3) class 2 delta
  ≥ −0.002; (4) false-promotion rate ≤ 3 % in class 1 and in class 2, defined over molecules whose DB answer is in the
  base top 25 (an inserted non-answer placed above that DB answer); the M5b definition (denominator = all molecules of
  the class) is also reported; (5) robustness (added because msg_all / GLACIER were trained on all of MassSpecGym and
  ~42 % of holdout class-3 answers are MSG structures, which test answers are not): on molecules whose answer is NOT in
  MSG, the weighted medium gain over SAFE must be ≥ +0.002 (point estimate). Strict and lenient are reported, not gating.
- **Integration rule (fixed now):** an E2A last-cell spec is written only if an arm whose inputs E2A can compute passes
  (B portable or D fwd-lean); if only A passes, the result is recorded as "evidence works, needs v12 detector inputs".
  No push of any E2A variant by this agent; kaggle_pkg/exp356_e2c3 is not touched.
- **Caveats fixed in advance:** DB list is v7, not E2A's; the holdout generator is oracle-filtered (strict / medium /
  lenient); forward models cover only positive [M+H]+ / [M+Na]+ (+ proxies), so negative-mode-only molecules have no FWD
  evidence; thresholds are CV-chosen on the same holdout (nested).

### E2C3. E2A + our class-3 generator with the SAFE insertion rule (pre-registration, written 2026-12-07 ~06:50 UTC, before any E2C3 build, run or LB result)
*What:* E2A (LB 0.472) + one new last cell, run after E2A's final submission.csv is written. Per molecule it runs our v12
generator (gen_tier2.generate: modified-cosine analog search of our train-built library + seed pool train / COCONUT /
LOTUS, reaction-SMARTS edits, products within 10 ppm of the query neutral mass, gen_score ordering) and inserts the
generated rows that pass the SAFE rule (among the top 12 by gen_score: best library-seed modified cosine lib_s ≥ 0.8 and
one modification step; at most 3, gen_score order) after E2A rank 3. Everything else of E2A is unchanged. Note: E2A is not
without generation; it carries the public VT tier (single-step derivatives of pool structures) and the P5 tail (Engine 1
generate step). Neither is our analog-edit generator with the SAFE gate, so the overlap is unknown.
- **Rule: SAFE, K = 3 for every molecule** (v12 used K = 3 if the first-stage leader is confident, else 2; that
  confidence needs our first-stage lib_max / score margin, which E2A does not compute; K = 3 also protects E2A's top 3).
  Detector v2 is **not** used: its 17 inputs are our v12 first-stage score margins / gaps, stage-2 MetFrag-lite and
  ICEBERG / GLACIER cosines of our DB leaders and lib_max, none of which exist for E2A's lists (and M5b's portable arm,
  the E2A-computable variant, failed its gate).
- **Holdout (gate_sim2 units, v7 DB list; delta vs no generation, weighted 0.28/0.20/0.52, bootstrap 95 % CI):**
  SAFE as shipped in v12 (CV): c1 −0.0005, c2 −0.0011, c3 +.012/+.022/+.039, W strict / medium / lenient +0.0056 /
  +0.0109 / +0.0199. SAFE with K = 3 always (fixed policy, re-run today with gate_sim2 functions): c1 −0.0003, c2 +0.0004,
  c3 +.010/+.020/+.035, W +0.0053 [+0.0032, +0.0075] / +0.0103 [+0.0075, +0.0134] / +0.0183 [+0.0148, +0.0222]; fires
  for 38 % / 28 % / 30 % of class-1 / 2 / 3 molecules. Rank 1 never changes by construction.
- **Predicted LB 0.476 (range 0.462-0.490).** The public part has only ~125 molecules, so a +0.005-0.010 class-3 gain is
  mostly invisible there; a result in range means "no detectable effect", not a gain or a loss. Below 0.462 = the inserted
  rows displace E2A answers at ranks 4-25 more often than on the holdout (E2A lists are stronger than v7 below rank 3).
- **Counters the notebook must print (line `E2C3:`):** molecules live / with generated rows / fired (≥ 1 row inserted),
  rows inserted, inserted rows that were already lower in the list (moved up), generated rows rejected by the mass
  re-check (|mass − M| > 10 ppm, must be 0) or by identity duplicates in the top 3, **rank-1 changes (must be 0)**, top-3
  changes (must be 0), list-length violations (must be 0), step timings and free memory. Any exception, failed check or
  time / memory guard keeps E2A's submission.csv byte-identical (atomic replace only after all checks pass).
- Kernel: private `homeshwarrao/casmi26-exp356-e2c3` (GPU like E2A, COMMIT_MODE smoke), builder
  kaggle_pkg/exp356_e2c3/build_e2c3.py; extra input = our kernel output homeshwarrao/casmi26-data-build (COCONUT / LOTUS
  tables for the seed pool); code and fpnet.pt from homeshwarrao/casmi26-baseline-artifacts (already an E2A input).
  No submission by this agent.
- Build (2026-12-07, before any LB result): kernel homeshwarrao/casmi26-exp356-e2c3 v1 (private, GPU, COMMIT_MODE smoke) COMPLETE
  in ~50 min (06:44-07:34 UTC). E2C3 cell 221 s (library 87 s, seed pool 111 s, generation 19 s for 12 molecules; v12 needed
  223 s for 400, so the hidden-test addition is ~7 min CPU), code sha check passed, MemAvailable 29.4 GB at start, children
  peak RSS 8.8 GB. Counters: live 12, with generated rows 12, fired 1, inserted 3, moved up 0, dup in top 3 1, mass rejects 0,
  rank-1 changes 0, top-3 changes 0, length violations 0, check failures 0. submission.csv 400 rows, unique ids, 1-25
  candidates. Not submitted by this agent.

**2026-12-07 ~07:50 UTC — M5c result: gate FAILED (all arms), no E2A cell spec.**
Evidence kernel homeshwarrao/casmi26-c3-fwd v1 (private, T4, 42 min: ICEBERG 49,019 jobs in 22 min, GLACIER 18 min;
input dataset homeshwarrao/casmi26-c3-fwd-cands, 28,101 rows = 24,641 generated + 2,960 missing DB + 500 parity).
Parity cached vs recomputed DB cosines: ICEBERG r 0.9998, GLACIER r 0.99999 (gate r ≥ 0.99 passed). 89.6 % of generated
rows have an ICEBERG cosine. Code scripts/class3/c3_fwd_cv.py; log data/holdout_lenient/gate2/c3_fwd_cv.log, json c3_fwd_cv.json.
Nested outer-fold CV, delta vs no generation [95 % CI]; fp = false promotion (cond = over molecules whose DB answer is in
the base top 25 / M5b definition):
| arm | c1 | c2 | c3 strict / medium / lenient | W medium | vs SAFE W str / med / len | vs SAFE med, MSG-clean | fp c1 / c2 (cond) | P-gen AUC | gate |
|---|---|---|---|---|---|---|---|---|---|
| A primary +FWD | −0.0009 | +0.0010 | +.015 / **+.031 [+.022, +.042]** / +.054 | +0.0162 | +0.0022 / **+0.0053 [+0.0000, +0.0105]** / +0.0080 [+0.0016, +0.0146] | +0.0031 | 2.0 % / **4.4 %** (1.9 / 3.8 %) | 0.960 | FAIL (c2 fp) |
| B portable +FWD | −0.0004 | +0.0001 | +.013 / +.027 / +.043 | +0.0139 | +0.0012 / +0.0030 [−0.0018, +0.0076] / +0.0021 | −0.0010 | 1.7 % / 4.6 % | 0.960 | FAIL |
| C M5b primary (ref) | −0.0008 | +0.0011 | +.005 / +.016 / +.026 | +0.0080 | −0.0030 / −0.0029 / −0.0064 | −0.0015 | 1.4 % / 2.9 % | 0.955 | FAIL |
| D fwd-lean (report) | −0.0004 | −0.0005 | +.013 / +.027 / +.039 | +0.0139 | +0.0010 / +0.0030 [−0.0021, +0.0080] / +0.0003 | +0.0000 | 1.7 % / 4.5 % | 0.948 | FAIL |
FWD increment A − C (paired): strict +0.0052 [+0.0019, +0.0087], **medium +0.0082 [+0.0043, +0.0124]**, lenient +0.0144
[+0.0094, +0.0200]. C reproduces M5b (c3 medium +0.016). Folds picked kmin 1 (list position 2) in 4/5 folds, g 1-3.
Against the pre-registration: forward evidence is a real gain for generated candidates. Class 3 medium +0.031 is above the
predicted range (+0.012..+0.030), the FWD increment +0.008 is above its predicted range (0..+0.005), and arm A beats SAFE by
+0.0053. That point estimate meets the ≥ +0.004 threshold, but the CI lower bound is +0.0000016, so it passes only at the
limit. Gate (4) fails: with more insertions (class 2 fired 20 % vs 14 % for C), class-2 false promotion is 4.4 % (3.8 % on
the M5b definition), above the 3 % cap. In arm A, gate (5) passes (MSG-clean +0.0031); in B and D it fails (portable
MSG-clean −0.0010, fwd-lean +0.0000). So the portable gain on the holdout comes partly from MSG memorisation, and test
answers are not MSG structures. Verdict per pre-registration: FAIL. No E2A cell spec, no build. Follow-up (needs a new
pre-registration): A plus a class-2-side guard, e.g. a cap on the inserted P-gen relative to the DB answer's P-db or
kmin ≥ 2, with fp ≤ 3 % as a CV constraint on the training folds rather than only an out-of-fold check.

### E2C3 result (2026-12-07)
Submission 59481758, LB **0.464** vs pre-registered 0.476 (range 0.462-0.490); E2A 0.472. Inside the range (no detectable
effect on ~125 public molecules), -0.008 vs E2A. The holdout class-3 gain (+0.010 weighted, medium) mostly sits in the
private part if anywhere; on the public part the inserted rows did not help. Kept as a candidate for the private-LB-oriented
final pick only if nothing better appears; E2A stays the base. (The score watcher exited with a CLI error, code 4; the score
was read directly.)

### FF1. Formula-first ranking for class 2 (pre-registration, written 2026-12-07 ~17:56 UTC, before any FF1 diagnostic or CV number)
*Why:* E2FF100 showed FragFormer separates same-formula isomers (class-2 AUC 0.933) but is weak across formulas, and the
Engine-2 top-100 lists mix several molecular formulas inside +-10 ppm. Idea: decide the formula first (soft posterior),
use FragFormer only **within** a formula group.

- **Data:** the E2FF100 dumps exactly (kaggle_pkg/out_e2dump100_s{0,1,2}/eval/dump_top100.json, 1,217 class-1/2 holdout
  molecules, top-100 unique keys in blend order with blend / pv / ours / ff). Candidate SMILES from the Engine-2 pool
  (kernel output homeshwarrao/casmi26-engine2-pool, pool.parquet; pool index rebuilt as in e2_engine.load_pool with the
  holdout library exclusion; check: canon_key(pool SMILES of `cand`) must equal the dumped keys). Formula = RDKit
  CalcMolFormula of the pool SMILES. Query spectra = the eval dirs' test_fixed.parquet (electron-corrected).
- **Diagnostic (report, not gating):** share of molecules whose answer formula = formula of blend top-1; = the formula
  with the highest summed pv (and summed blend) in the top-k (k 10 / 25 / 100); answer formula present in the list;
  number of formulas per list; within the answer's formula group, MRR of blend vs FragFormer vs z(blend) + z(ff) (oracle
  formula = ceiling).
- **Formula evidence per group g (all from the query spectra and the candidates):** log sum pv, log sum ours, log sum of
  softmax(blend) mass, best member rank (log), group size (log); precursor error |ppm| and signed ppm of the formula's
  neutral mass vs the molecule target (median neutral mass over spectra); E_g = intensity fraction of the query peaks
  (>= 1 % of base, top 50, mean over spectra) explained by a sub-formula of g as a protonated / deprotonated fragment ion
  (tol max(10 ppm, 3 mDa)); max and mean FragFormer score of the group.
- **Formula model:** conditional logit (softmax over the molecule's formula groups, L2, standardised features), trained
  on training-fold molecules whose answer formula is in the list. Training-fold policy evaluation uses inner 4-fold OOF
  posteriors; held-out fold posteriors come from a model fit on all 4 training folds.
- **Candidate key:** s_c = z100(blend)_c + lambda * log p(g_c) + w * z_g(ff)_c, z_g = FragFormer z-scored within c's
  formula group (0 for singletons); lambda in {0, .1, .2, .3, .5, .75, 1, 1.5, 2, 3, inf (= hard formula order, groups by
  p(g), within group z100(blend) + w z_g(ff))}, w in {0, .1, .2, .3, .5, .75, 1, 1.5}; class-1 guard in {none; lock rank 1;
  no change when pv top-1 minus top-2 >= t, t in {.05, .1, .2, .3, .5}}. lambda = w = 0 = the blend list. Output = top 40,
  metric MRR@25 on the dumped keys.
- **Selection / reporting:** 5-fold CV over molecules (stratified by class, seed 2026, the e2ff100_cv.py folds), policy
  chosen on the 4 training folds by 0.28*dc1 + 0.20*dc2, applied to the held-out fold; all reported numbers out-of-fold;
  paired stratified bootstrap 4,000. Primary arm = full grid; secondary (report only): lambda = 0 (FF within formula only),
  w = 0 (formula prior only), formula model without FragFormer features.
- **Predictions (OOF, delta vs the Engine-2 blend list):** class 2 **+0.010** (+0.003 .. +0.025); class 1 0.000
  (-0.003 .. +0.003); weighted **+0.002** (0 .. +0.006). Chance the gate passes ~20 %.
- **Gate (all, OOF, primary arm):** weighted 0.28*dc1 + 0.20*dc2 >= +0.005 with 95 % CI lower bound > 0, and class-1 delta
  >= -0.002. Pass -> describe the E2A Engine-2 cell (no build, no submission by this agent). Fail -> record, stop.
- **Caveats fixed in advance:** holdout has no class-3 answers; the Engine-2 list is one input of E2A's fusion (0.6 RRF
  weight); ~560 policies x 5 folds -> selection optimism, the OOF numbers are the only ones that count.

### C2P. Natural-product / chemistry prior on the Engine-2 list for class 2 (pre-registration, written 2026-12-07 ~18:00 UTC, before any C2P feature or CV number)
*Why:* the hidden test is natural products from biological extracts (eda_report.md); Engine 2 (E2A's second engine) ranks
pool candidates by spectrum evidence only. A structure prior could push NP candidates above synthetic / drug-like
isobars. **Shift risk:** the holdout's class-2 answers come from the public/enveda-180 libraries and may be drug-like, so
every result is also reported on the NP subset (answer in COCONUT or LOTUS).

- **Already in E2A (not new):** pool_popularity (pop, COCONUT/LOTUS/NP-source flag; POP_W = NP_W = 0.12) inside the public
  stack's pxm_merge; NPX (learned NP-likeness), NPF (NP family prior), E180X (demote train-only non-NP structures) on the
  fused list. None of them acts on the Engine-2 list before fusion. C2P tests only priors applied to the Engine-2 list.
- **Data:** E2FF100 dumps (kaggle_pkg/out_e2dump100_s{0,1,2}/eval/dump_top100.json, 1,217 class-1/2 holdout molecules).
  Candidate structure = Engine-2 pool row `cand` (pool.parquet from kernel homeshwarrao/casmi26-engine2-pool, index rebuilt
  as e2_engine.load_pool with the holdout library exclusion; check canon_key(pool SMILES) = dumped key on >= 99 %).
- **Features per candidate (structure only, no spectrum):** np = COCONUT or LOTUS member (srcmask bits 1-2; the train bit 0
  is never used, it leaks holdout membership); npl = RDKit Contrib NP-likeness score (Ertl model shipped with RDKit, BSD);
  hal = contains F/Cl/Br/I; sp = contains S or P; cx = log BertzCT; pcl = PubChemLite member (bit 5); chl = ChEBI or
  LMSD member (bits 3-4). Continuous features z-scored within the molecule's top-100.
- **Policies:** key = z100(blend) + sum_k w_k f_k (sign of w free). Arms: A1 np, A2 npl, A3 hal+sp (one shared w, penalty),
  A4 cx, A5 pcl, A6 chl, A7 np + npl + hal (3-D grid). w grid for single arms {-1, -.75, -.5, -.3, -.2, -.1, -.05, 0, .05, .1,
  .2, .3, .5, .75, 1}; A7 grid {0, .1, .2, .3, .5} per weight (hal weight negative). Guards {none, lock rank 1,
  no change when pv top-1 minus top-2 >= t, t in {.1, .3}}. w = 0 = the blend list. Output top 40, MRR@25 on dumped keys.
- **Selection:** primary = union of all arms; 5-fold CV over molecules (stratified by class, seed 2026, e2ff100_cv.py
  folds), policy picked on the 4 training folds by 0.28*dc1 + 0.20*dc2, applied to the held-out fold; all reported numbers
  out-of-fold, paired stratified bootstrap 4,000. Per-arm OOF numbers are reported as diagnostics only.
- **Predictions (OOF, vs blend):** class 2 +0.004 (-0.002 .. +0.012), class 1 -0.001, weighted +0.001; NP-subset class 2
  larger than all-class-2 if the prior is real. Chance the gate passes ~15 %.
- **Gate (all, OOF, primary):** weighted >= +0.005 with 95 % CI lower bound > 0; class-1 delta >= -0.002; class-2 delta on
  the NP subset >= 0. Pass -> describe the E2A cell and its assets (no build, no submission by this agent). Fail -> record, stop.
- **Caveats fixed in advance:** the NP share of the holdout class 2 vs the test is unknown (test answers hidden; the visible
  test.parquet answers are placeholders and are not used); no class-3 answers in the holdout; E2A's downstream NP priors
  may already capture part of any gain.

**2026-12-07 ~18:40 UTC — C2P result: holdout gate PASSES (arm A6, ChEBI/LMSD membership), but the signal is a
known-standard bias, not an NP prior. Not recommended for E2A without an LB probe.**
Code scripts/analysis/c2_prior_feats.py (pool mapping check: canon_key = dumped key 3000/3000), c2_prior_cv.py (gate),
c2_prior_diag.py (per source, report only); logs data/work/c2p_cv.log, c2p_diag.log, json c2p_cv.json.
- Holdout class 2 (846): 80 % of answers are library-only structures (e180 source; not in any external DB, so not in the
  Engine-2 pool); 182 (21.5 %) have the answer in the top 100. NP share (COCONUT or LOTUS) = 16.9 % of all class 2,
  ~79 % of the reachable class 2 (143 molecules); by source np_ex 94-99 %, public 35 %, e180 0 %. Class 1: 80 % NP.
- OOF deltas vs the blend list [95 % CI]:
| arm | c1 | c2 | weighted | c2 NP subset | c2 non-NP |
|---|---|---|---|---|---|
| **primary (CV over all arms; every fold picks A6 chl 0.1-0.2, margin guard 0.3)** | **+0.0159 [+0.0039, +0.0284]** | **+0.0072 [+0.0035, +0.0113]** | **+0.0059 [+0.0024, +0.0094]** | **+0.0425 [+0.0209, +0.0666]** | -0.0000 |
| A1 np (COCONUT/LOTUS) | +0.0071 | +0.0007 | +0.0021 [+0.0002, +0.0043] | +0.0109 | -0.0014 |
| A2 NP-likeness (RDKit) | -0.0048 | +0.0014 | -0.0011 | +0.0047 | +0.0007 |
| A3 halogen/S/P penalty | +0.0000 | -0.0010 | -0.0002 | 0.0000 | -0.0012 |
| A4 complexity | -0.0012 | +0.0004 | -0.0003 | +0.0017 | +0.0001 |
| A5 PubChemLite | +0.0018 | +0.0021 | +0.0009 | +0.0117 | +0.0001 |
| A7 np + npl + hal | +0.0059 | +0.0014 | +0.0019 | +0.0119 | -0.0007 |
| A8 any-external (diag, not pre-registered) | | | -0.0006 | | |
  Per source (primary): c1 np_ex +0.056 [+0.024, +0.093] (10 up / 0 down), c2 np_ex +0.052 [+0.025, +0.084] (17/1),
  c1 public +0.006 [-0.007, +0.019], c2 public +0.007 [-0.002, +0.018]. Gate (weighted >= +0.005, CI low > 0, c1 >= -0.002,
  c2-NP >= 0): **PASS**.
- **Why it is not trusted.** The gain is ChEBI/LMSD membership, not natural-product chemistry: the NP-specific priors
  (A1, A2, A4, A7) all miss the gate. Holdout answers are reference standards: np_ex answers are 96-97 % in ChEBI and in
  PubChemLite vs 19-21 % of their decoys (all 250 np-examples also sit in public libraries, eda_report.md); public answers
  52-64 % vs 20-24 %. The test's class-2 answers by definition have no library spectrum, so they are less likely to be
  curated standards. The public discussion reports exactly this failure: curated-DB membership flags "looked great on
  holdouts but hurt on the LB" (discussion_synthesis.md §3.3, #743254). The NP-subset check does not guard against it
  (the NP subset is the np_ex standards). E2A also already applies a PubChem popularity prior + NP flag (POP_W, NP_W) and
  NPX / E180X downstream, which overlap with a known-compound prior.
- Verdict: formal PASS, practical HOLD. Only worth one LB probe if the user wants one (cell spec in the agent report);
  expected LB effect small and possibly negative.

**2026-12-07 ~19:00 UTC — FF1 result: gate FAILED, no E2A cell.** Code scripts/analysis/ff1_prep.py (formulas, ppm,
sub-formula explained intensity; pool.parquet downloaded to kaggle_pkg/out_e2pool, index check 0 / 3,631 mismatches vs
dumped keys) and scripts/analysis/ff1_cv.py; outputs kaggle_pkg/out_e2dump100_s0/eval/ff1_prep.json, ff1_cv.json, ff1_cv.log.
Diagnostic (1,217 molecules; class 1 n 371 / class 2 n 846):
| quantity | class 1 | class 2 |
|---|---|---|
| answer key in the Engine-2 top 100 | 97.8 % | **21.5 %** |
| answer formula in the top 100 | 97.8 % | 96.3 % |
| formulas per list (median) / single-formula lists | 5 / 14.6 % | 5.5 / 9.2 % |
| answer formula = formula of blend top 1 | 94.9 % | 86.5 % |
| = formula with max summed pv (top 10 / 25 / 100) | 96.5 % | 88.4 / 88.5 / 88.5 % |
| = formula with max summed softmax(z blend) (top 10 / 100) | 89.2 / 88.7 % | 84.3 / 78.6 % |
| = argmax of the OOF formula posterior (clogit) | 96.8 % | **90.7 %** |
| within answer's formula group (answer in list; median group 37): MRR blend / pv / FF / blend + 0.5 z_g FF / + 1 z_g FF | .831 / .832 / .526 / .724 / .680 | .696 / .695 / .544 / .706 / .686 |
| MRR@25 blend list vs oracle formula (w 0 / 0.5 / 1) | .800 vs .812 / .708 / .665 | .145 vs .150 / **.152** / .148 |
Clogit coefficients (standardised): log sum pv +2.43, |ppm| −1.25, explained intensity +1.11, log-sum-softmax blend +1.14,
FF max +0.49 (precursor ppm and sub-formula explanation both carry formula evidence).
CV (OOF, delta vs blend list, 95 % CI, 4k stratified bootstrap):
| arm | c1 | c2 | weighted | folds picked | gate |
|---|---|---|---|---|---|
| **primary** | +0.0044 [−0.0083, +0.0170] | +0.0069 [+0.0035, +0.0111] | **+0.0026 [−0.0010, +0.0063]** | lambda inf/3, w 0.1, margin 0.2 (5/5) | **FAIL** |
| lambda 0 (FF within formula only) | −0.0009 | +0.0065 [+0.0032, +0.0105] | +0.0010 [−0.0026, +0.0047] | w 0.1, margin 0.2 | fail |
| w 0 (formula prior only) | +0.0067 [+0.0021, +0.0127] | +0.0020 [+0.0003, +0.0041] | +0.0023 [+0.0009, +0.0040] | lambda inf/3, mostly no guard | fail (< +0.005) |
| clogit without FF features | −0.0044 | +0.0067 | +0.0001 [−0.0038, +0.0039] | mixed | fail |
Against the pre-registration: class 2 +0.0069 inside the predicted range (+0.003..+0.025, below the +0.010 point), weighted
+0.0026 inside 0..+0.006, below the +0.005 gate, CI includes 0. **Why the idea has no room here:** the premise "93 % of
class-2 answers are in the pool" is for the PubChem / e180 pools; in the Engine-2 lists the class-2 answer is in the top 100
for only 21.5 % of molecules (candidate recall 20.5 %, as in the e2f / molset notes), while its formula is there 96 % of the
time. Even an oracle formula raises class-2 MRR only 0.145 -> 0.152, and inside the answer's formula group the blend is
already better than FragFormer (0.70 vs 0.54) on these hard, ranker-selected isomers. The class-2 bottleneck in Engine 2 is
**pool coverage** (the answer structure is missing), not formula choice or isomer order. Side finding (report only, not
gated): the formula posterior alone (w 0) is a small, consistent gain, +0.0023 weighted with CI > 0, mostly on class 1.
Next for class 2: widen Engine 2's candidate source (formula-matched PubChem / NP structures for the posterior's top
formula), then re-test FragFormer within formula on that larger pool, where its same-formula AUC was measured.
- 2026-12-07 — C2P (ChEBI/LMSD prior) **not probed** on the LB, by decision: the holdout gain is a reference-standard
  effect unlikely to transfer to test class 2 (no-library-spectrum compounds), and curated-DB flags have hurt the LB before.

### PC. Full-PubChem pool extension for Engine 2 (pre-registration, written 2026-12-07, before any PC number)
*Why:* in the Engine-2 lists the class-2 answer is in the top 100 for only 21.5 % of holdout molecules: 80 % of holdout
class-2 answers are enveda-180 (Enamine) structures that are in none of the Engine-2 pool sources, but they are in PubChem,
which is where the test's class-2 answers are by definition. E2A's Engine 1 already has a PubChem channel (105.9M), so
the LB value of this is Engine 2's ranker (library, analog, MetFrag-lite, fpnet2 features) applied to PubChem candidates.
- **Method (scripts/engine2/e2_engine.py `pc_extend`, opt-in E2_PC / E2_PC_K):** per query, every clean PubChem structure
  (our build_candidate_dbs pubchem_full, 104M; not multi-component / charged / isotopic) in the +-10 ppm window and not
  already in the pool is scored by Morgan-2048 bits . fpnet2 logits (= Bernoulli log-likelihood up to a constant); the
  top K enter the pool (stereo removed, both fingerprint spaces) before ranking. Rankers unchanged (rows e2v1 s0-s2).
- **Run:** casmi26-engine2-eval-ours-pc100-s0..s2 (K 100, 3 shards = all 1,217 class-1/2 holdout molecules), dump of
  the top 2,000 fp-ranked PubChem keys per molecule (recall vs K offline).
- **Predictions (Engine-2 blend list vs eval-ours v2, paired):** class-2 recall in top 100: 0.205 -> 0.45 (0.35..0.60);
  class-2 MRR@25 +0.06 (+0.02..+0.12); class 1 -0.005 (-0.02..0); weighted (0.28/0.20) +0.010 (+0.002..+0.025).
- **Gate to build a submission:** class 2 delta CI lower bound > 0, class 1 delta >= -0.01, weighted mean > +0.005.

### PC result, shard 0 of 3 (406 holdout molecules, 2026-12-07 22:50 UTC)
- Engine-2 blend: class 2 MRR 0.1415 -> 0.5418 (delta +0.400 [+0.348, +0.453], 195 up / 24 down); class 1 0.7933 -> 0.7666
  (delta -0.027 [-0.064, +0.012], 10 up / 21 down); weighted +0.073 [+0.058, +0.088]. Predicted +0.06 class 2 / +0.010 weighted:
  the gain is about 7x the prediction.
- fp-prefilter recall among PubChem window structures (class 2, median window 8.5k): @10 0.572, @25 0.624, @50 0.641, @100 0.659,
  @500 0.703, @2000 0.724. K 100 keeps most of what the prefilter can find; K beyond 200 adds little.
- Gate: class-2 and weighted clauses pass by a wide margin; the class-1 clause (>= -0.01) FAILS on the mean (-0.027, CI spans 0).
  Decision deferred to all three shards.
- E2PC smoke (12 molecules): +1,200 PubChem structures in 284 s, no errors, 400-row submission.

### PC result, all 3 shards (1,217 holdout molecules, 2026-12-07)
- Engine-2 blend: class 2 MRR 0.1465 -> 0.5619 (delta +0.415 [+0.385, +0.446], 549 up / 69 down); class 1 0.7989 -> 0.7771
  (delta -0.022 [-0.043, -0.002], 33 up / 58 down); weighted +0.077 [+0.069, +0.085].
- fp-prefilter recall (class 2, median window 8.8k): @10 0.553, @50 0.625, @100 0.646, @200 0.669, @2000 0.714.
- Gate: class-2 and weighted clauses pass; the class-1 clause (>= -0.01) FAILS (-0.022, CI excludes 0). Deliberate, recorded
  deviation: submitted anyway because the weighted gain is ~15x the +0.005 threshold; the LB decides.
- LB prediction for E2PC (E2A 0.472 + PC, K 100): 0.495 (range 0.475-0.515). Engine 1 already has a PubChem channel and Engine 2
  enters by fusion, so assume 25-50% of the class-2 gain transfers; class-1 cost -0.003..-0.008.

### PC class-1 protection: offline simulation (2026-12-07, scripts/analysis/pc_protect_sim.py; no Kaggle run)
List-merge rules on the Engine-2 blend lists (1,217 holdout molecules; sanity: base/PC MRR reproduce the eval exactly).
| rule | class 1 | class 2 | weighted vs E2A |
|---|---|---|---|
| PC (submitted) | -0.022 | +0.415 | **+0.077** |
| keep E2A top 1 / 2 / 3, then PC | -0.011 / -0.005 / -0.004 | +0.252 / +0.178 / +0.137 | +0.048 / +0.034 / +0.026 |
| PubChem additions barred from rank 1 / <=2 / <=3 | +0.026 / +0.032 / +0.035 | +0.263 / +0.201 / +0.173 | +0.060 / +0.049 / +0.044 |
| keep E2A top 1 if it is in PC top 3 | -0.010 | +0.362 | +0.070 |
- Every rule loses more class 2 than it saves class 1. Oracle bound (class 1 back to E2A, class 2 kept): 0.20 x 0.415 = +0.083,
  i.e. at most +0.006 over plain PC at the Engine-2 level, a fraction of that on the LB (noise +-0.016). **Not built.**
- Side finding: the PC run reorders non-PubChem candidates too (77 class-1 molecules change with no PubChem key in the top 3;
  41 up / 36 down), so about half of the -0.022 class-1 delta is run-to-run ranking variance, not PubChem displacement.

### E2PC1 = E2PC + no PubChem addition at rank 1 of any Engine-2 list (pre-registration, 2026-12-07, before any run)
Submitted on the user's request as a direct LB test of class-1 protection, although the offline simulation ranks it below E2PC
(holdout Engine-2 weighted +0.060 vs +0.077; class 1 +0.026, class 2 +0.263 vs E2A). Kernel homeshwarrao/casmi26-exp356-e2pc1
(build_e2pc.py with PC_FLOOR=1; the 4-line floor in top_lists is the only change vs E2PC).
Prediction: 0.490 (range 0.470-0.510), i.e. E2PC minus ~0.005; read only together with the E2PC score.

### C3PC. PubChem-extended Engine 2 as a class-2-vs-3 detector signal (pre-registration, 2026-12-08 ~05:00 UTC, before any result)
*Why:* every class-3 insertion policy so far failed on the same point: the detector separates class 3 from class 2 with AUC
only ~0.80 (class3_next.md; c3_fwd_cv arm A failed on class-2 false promotion 4.4 % > 3 %). With the PubChem extension (PC),
class-2 molecules usually have a strong PubChem candidate in the Engine-2 list (answer in list 65 %), while class-3 answers
are by definition not in PubChem. So "how good is the best PubChem candidate" should separate class 2 from class 3.
- **Data:** eval kernels casmi26-engine2-eval-ours-pc3-s{0..3} (all 1,750 holdout molecules, classes 1-3, PC K 100, top-25
  dump with blend / pv / ours scores and a PubChem flag per candidate). Class-3 answers are excluded from the PubChem
  extension (pc_exclude.txt; host: class 3 is not in PubChem). Only the exact answer is excluded, so PubChem near-analogs of
  class-3 answers stay reachable, as on the real test.
- **New per-molecule features:** top-1 blend / pv / ours; top-1 minus top-2 blend; top-1 is PubChem; best PubChem rank and
  its blend / pv; number of PubChem candidates in the top 25; best non-PubChem blend.
- **Test:** 5-fold OOF LightGBM detector (folds = solution_meta.fold) on the existing detector features (next_mol_p_ext,
  medium) with vs without the new features; AUC class 3 vs class 2 and class 3 vs rest.
- **Predictions:** class 3 vs class 2 AUC 0.80 -> **0.86** (range 0.82-0.90); class 3 vs rest 0.83 -> 0.87.
- **Gate to continue:** class-3-vs-class-2 AUC gain >= +0.03 (paired bootstrap CI > 0). Pass -> re-run the c3_fwd_cv arm-A
  insertion policy with the new features (class-2 false promotion must fall to <= 3 %). Fail -> record and stop this line.

### C3PC result (2026-12-08 ~06:10 UTC): FAIL
All 1,750 holdout molecules (eval kernels casmi26-engine2-eval-ours-pc3-s0..s3; class-3 answers excluded from PubChem).
OOF LightGBM detector, AUC class 3 vs class 2: base 0.8012 -> base+PC 0.8071 (gain +0.0059 [-0.0030, +0.0151]); 3 vs rest
0.826 -> 0.831; PC features alone 0.672. Predicted 0.86; gate (+0.03, CI > 0) fails. Single features: the PubChem
candidate scores are *higher-is-class-2* only weakly (best pv of a PubChem candidate AUC 0.29 = 0.71 inverted). Reading:
class-3 queries also receive strong PubChem candidates (near-analogs of the novel answer), so "a good PubChem match exists"
does not separate novel from known. Stop this line (per pre-registration). Next: Engine-2 rows rebuilt with the PubChem
extension (fail branch agreed with the user).

### E2PR. Engine-2 rankers retrained on PubChem-inclusive rows (pre-registration, 2026-12-08 ~06:30 UTC, before any result)
*Why:* E2PC puts the top-100 fpnet2-prefiltered PubChem structures into every Engine-2 list, but the rankers were trained on
rows whose candidates come from the old pool only, so they never saw these hard negatives. Class 1 fell -0.022 under PC and
class 2 rank-1 rate is 0.40 with the answer in the list for 65 %. No ranker feature encodes the candidate source (checked:
blocks base/mass/libx/anapol/fragx are spectrum/fingerprint/library evidence only), so training cannot learn "PubChem = wrong".
- **Rows:** build_rank_rows.py with E2_PC (K 100): before the simulations, the shard's query structures get the same
  PubChem extension as at test time (pool re-sorted, library index rebuilt). Same query draw (seed 2026, 9,330 queries),
  5 shards (kernels casmi26-engine2-rows-e2p-s0..s4), cap 500 rows per list (was 400), 8.5 h budget per shard.
  Known label noise: a PubChem tautomer of the query with a different InChIKey14 counts as a negative.
- **Eval:** eval-ours with PC K 100 on the 1,217 class-1/2 holdout molecules, rankers fitted on the e2p rows, vs the PC
  baseline (pc100 runs, e2v1 rows). Paired per molecule; same seeds; Engine-2 blend list.
- **Predictions (vs PC baseline):** class 1 **+0.010** (0..+0.025); class 2 **+0.020** (0..+0.05); weighted **+0.007**
  (+0.001..+0.016).
- **Gate (user-agreed):** weighted >= +0.005 with 95 % CI lower bound > 0, class 1 >= -0.005. Pass -> build E2PR (E2PC + new
  rows) and submit without asking. CatBoost on the e2p rows only as a side comparison (same gate vs LightGBM).

### E2PC leaderboard result (2026-12-08 ~07:20 UTC)
- **Public LB 0.430** vs pre-registered 0.495 (range 0.475-0.515) and E2A 0.472: **-0.042, outside the range. Prediction failed.**
- The holdout gate measured Engine 2's own list on classes 1+2 only. The submission fuses that list into the main
  pipeline (RRF, ALPHA 0.6), and class 3 (weight 0.52) was not in the gate. Most likely cause: 100 PubChem additions
  per molecule enter the fused top-25 and push down the main pipeline's correct or class-3 candidates. The
  Engine-2-alone holdout is therefore not a valid gate for pool changes.
- Consequence for E2PR: it builds on the PC extension, so its Engine-2-alone gate against the PC baseline cannot
  justify a submission. E2PR is **not** submitted on that gate; it needs an end-to-end check (or E2PC1 showing the
  loss is class-1 only). The rows kernels keep running (CPU, no cost to the submission budget).

### E2PC1 leaderboard result and E2PR holdout result (2026-12-08 ~10:25 UTC)
- **E2PC1 public LB 0.437** (pre-registered 0.490, range 0.470-0.510): outside the range, below E2A 0.472.
  Rank-1 protection recovered only +0.007 of E2PC's -0.042, so the LB loss is not mainly class-1 rank-1 swaps;
  most likely class 3 (and/or class 2) candidates displaced deeper in the fused top-25.
- **E2PR holdout (Engine-2 alone, paired vs PC K100, 1,217 mols):** class 1 +0.0425 [+0.024, +0.062],
  class 2 -0.020 [-0.031, -0.010], weighted **+0.0079 [+0.0024, +0.0136]** (pre-registered +0.007: on target).
  Passes the original gate, but the gate is not trusted after E2PC/E2PC1 (holdout +0.077 vs LB -0.042/-0.035).
  Not submitted automatically. Expected LB if submitted: ~0.44-0.45 (still below E2A).
- **Conclusion:** the PubChem pool extension as built loses on the leaderboard; E2A (0.472) stays the best eligible.
- **E2PR submission (user asked, 2026-12-08 ~10:40 UTC):** kernel homeshwarrao/casmi26-exp356-e2pr = E2PC (PC K100)
  with Engine-2 rows from casmi26-engine2-rows-e2p-s0..s4 instead of e2v1. Pre-registered LB **0.445 (range 0.430-0.460)**.

### End-to-end holdout replay of the exp356 stack: feasibility (2026-12-09)
- **Hook exists:** frozen cell 30 decides IS_RERUN from the test signature, so a replaced test.parquet makes the whole
  stack run in full mode. Frozen cell 28 asserts COMP is the competition path (needs a patch + re-pin). The outer
  notebook re-finds train.parquet by `INPUT.rglob` in ~10 stages, so a filtered train has to replace the competition
  mount (a kernel-output "comp" folder: holdout test, train minus train_exclude_rows, holdout sample_submission).
- **Blocking leak:** the main stack's assets were built on all of train and on public libraries: v4b/v3 models, scorers,
  candidate pools (casmi26-v2-pool holds the train structures), ext libraries (GNPS/MassBank spectra of public-source
  holdout structures). Class-3 answers would sit in the main pools, so class 3 (weight 0.52, the class E2PC most likely
  damaged) cannot be measured honestly without filtering every pool and tier; classes 1-2 are inflated by models
  that saw the holdout structures.
- **Cost:** 2-3 days of patching plus 3 GPU replays (E2A, E2PC, E2PC1) for calibration, with 5 days left.
- **Alternative:** paired LB probes on the Engine-2 slot only (E2A vs E2PC = -0.042, well above the 0.010-0.020 paired SD).

### E2PR leaderboard result and Engine-2-slot LB probes (2026-12-10)
- **E2PR public LB 0.450** (pre-registered 0.445, range 0.430-0.460: inside). +0.020 over E2PC: rankers retrained on
  PubChem-inclusive rows help, but the PC extension still costs vs E2A 0.472.
- Probes (user chose LB probes over the leaky end-to-end replay). Pre-registered public LB:
  - **A090** = E2A with fusion ALPHA 0.9 (was 0.6): 0.470 (0.455-0.485).
  - **A035** = E2A with ALPHA 0.35: 0.468 (0.453-0.483).
  - **PC10R** = E2A + PC K10 + e2p rows: 0.462 (0.445-0.480).
  - **PCF10R** = E2A + PC K100 + no PubChem addition in the first 10 positions of the Engine-2 lists + e2p rows: 0.458 (0.440-0.475).
  Reading: an ALPHA probe above 0.472 by > 0.010 suggests the direction; PC10R/PCF10R near 0.472 means the PC loss is flooding.
- **E2R** = E2A with Engine-2 rankers fitted on the e2p rows (PubChem hard negatives), pool unchanged (no PC).
  Rationale: on the holdout the e2p rows lifted class 1 +0.043 (0.777 -> 0.820, near the original assets' 0.839;
  class 1 was our rebuild's main loss vs the original Engine 2). Pre-registered: 0.478 (0.462-0.494).

## Engine-2-slot LB probe results (2026-12-11)

| Probe | Pre-registered (range) | LB | In range? |
|---|---|---|---|
| A035 (ALPHA 0.35) | 0.468 (0.453-0.483) | 0.465 | yes |
| A090 (ALPHA 0.9) | 0.470 (0.455-0.485) | 0.457 | no (low) |
| E2R (e2p rows, no PC) | 0.478 (0.462-0.494) | 0.447 | no (low) |
| PCF10R (PC K100, floor 10, e2p rows) | 0.458 (0.440-0.475) | 0.460 | yes |
| PC10R (PC K10, e2p rows) | 0.462 (0.445-0.480) | 0.437 | no (low) |

- ALPHA sweep on the LB: 0.35 -> 0.465, 0.6 -> 0.472, 0.9 -> 0.457, 1.2 -> 0.472. Not monotone: the ~0.015 swings are at the noise level of a ~125-molecule public LB (SE of MRR about 0.03-0.04). ALPHA 0.6 stays.
- E2R failed: the e2p rows that lifted holdout class 1 (0.777 -> 0.820) cost 0.025 on the LB without the PubChem pool. The holdout gate is now wrong for rows changes too, not only pool changes.
- No Engine-2-slot variant beats E2A 0.472. Parameter tuning of this slot is exhausted within LB noise.

## E2A is not fully eligible: E2V rebuild (2026-12-11)

E2A (0.472) was built by build_e2a.py from exp356-e2 by restoring three public tiers that the clean notebook switched off
for having no build code: `CLEAN_EXTLIB='public'` (ext-lib Source A gnps-full + B), `CLEAN_FR325=True` (taeyangg4 fr3to25:
training shards / negative DB builder not public) and `CLEAN_VT=True` (ishankarnick vt0 + vtlp). Under the host rule
(generation code for every intermediate) E2A is therefore at risk as a prize final.

E2V (kaggle_pkg/exp356_e2v, build_e2v.py) = exp356-e2 v2 (our Engine 2, our ext-lib, FR 3-25 off; LB 0.449) + our own
VT tier (cells 3 and 28 of exp356_vt: casmi26-vt-own + casmi26-vt-prior, re-scorers v1 0.15 + v80 0.5). E2VL = E2V with
the VT rank-1 insert locked (`VT_RULE c1 = 99`). Both commit in 'smoke' mode.

| Probe | Pre-registered | Range |
|---|---|---|
| E2V | 0.452 | 0.435-0.470 |
| E2VL | 0.450 | 0.433-0.468 |

Basis: E2 v2 0.449 + our VT (public VT was worth +0.004 to +0.005; ours is untuned). The gap to E2A (~0.02) is the price
of eligibility (public ext-lib + FR 3-25 + vt0). Whichever of E2V/E2VL scores higher is the eligible base going forward.
