# Ablation C: does the spectrum–structure scorer kit (sanpier v1 / popwenman v80 recipe) add to our ranking? (leak-free, our holdout)

Question (SYNTHESIS item 1, gap G2): the 0.48–0.51 public notebooks fuse two neural scorers built with Saner Turhaner's
Apache-2.0 kit (`sanpier/casmi-spectrum-model-v1`, 16 epochs, and popwenman's 80-epoch retrain) into their order. Does
that scorer add anything to our ranking on our 1,750-molecule validation holdout?

**Answer: no.** Retrained leak-free, the kit ranks the answer far worse than our first stage within our top-300 lists:
wMRR 0.082 (16 ep) and 0.129 (80 ep), against 0.333 for `model_score` and 0.380 for stage 2.
No fusion beats stage 2. The public recipe (leader-safe RRF, 0.25 at rank 1 and 0.75 on ranks 2–25) gives
**−0.003 [−0.005, −0.001]** against `final_score`. Every leader-safe z-fusion is −0.004 to −0.014, all with CIs below 0.
The best fusion with the first-stage score, z(ms)+0.5 z(kit), gives +0.001 [−0.002, +0.005], i.e. nothing.
Within the scope this test can measure (classes 1 and 2, the truth inside our top-300), the kit does not explain the
0.366 vs ~0.50 LB gap.

## Protocol

* **Kit**: pulled to `kaggle_pkg/ablation_c/kit_src/`. All `.py` files and `config.json` were read before running. Their
  sha256 matches the kit's own `sha256.json`, and the kernel re-checks it. `external_paths: []`, so the kit trains on
  train.parquet only. The v80 wrapper (`kaggle_pkg/ablation_c/v80_src/`) changes only two things: the prepare.py alias
  `normalized_smiles` (applied here too) and epochs 80 instead of 16.
* **Training** (Kaggle T4, private kernels; `casmi26-ablation-c-kit16` v2 and `casmi26-ablation-c-kit80` v1, run in parallel):
  * The kit's own code runs unchanged with its config verbatim, except epochs and time budgets. The budgets never bound.
  * Selection run on the kit's own split (10% of identities for validation), early stopping with patience 4, then a full
    refit for the best number of epochs.
  * kit16: best epoch 16. Diagnostic MRR@25 (the kit's own validation, 256 candidates) 0.505; the public v1 scored 0.484.
  * kit80: best epoch 72, stopped at 76. Diagnostic 0.702; bgunshui's v2 scored 0.660.
  * The retrains are therefore at least as good as the public models on the kit's own metric.
  * Scored checkpoints: `final_model.pt` (the full refit, primary) and `best_validation_model.pt`.
* **Scoring**: our top-300 first-stage lists (`out_holdout_eval_pf2/feats_holdout_pc_fp_oof.parquet`, deduplicated on
  ik14), 487,595 rows. This is the same SMILES-resolved table as ablation A, whose in-kernel SMILES↔ik14 check passed.
  * Spectra: all spectra of a molecule, as `inference.Scorer` does (mean of the spectrum embedding and the FP-head
    logits). Raw m/z values, the same convention the kit was trained on.
  * Score: `cos/0.1 + 2·(fp·p̂)/2048`. The vectorised scorer matches the kit's own `Scorer.score_candidates` to a max
    |diff| of 2e-6 (checked per model).
  * 0 failed candidate fingerprints, 0 skipped spectra.
* **Evaluation** (CPU kernel `casmi26-ablation-c-eval` v1): metric, ties and bootstrap identical to ablation A.
  * Metric: MRR@25 within the list, class weights 0.28/0.20/0.52. Class 3 has no answer in the list by construction;
    1105/1750 molecules have their truth in the list.
  * Bootstrap: paired, class-stratified, 2000 resamples.
  * Stage-2 scores: `data/holdout_lenient/gate2/s2_oof_scores.parquet` (`final_score`, 5-fold OOF). Coverage 100%, and
    its `model_score` equals the list's exactly.

## Leak controls (all checked inside the training kernels; numbers from `checks_kit*.json`)

Our holdout identities were removed from the kit's training **and** from its early-stopping validation in three ways:

1. **By train row index.** `train_exclude_rows.npy` (153,495 rows) is dropped. Every holdout query row is in it (asserted).
2. **By the stored `inchikey14`.** Every holdout ik14 is dropped, plus the 10,709 identities of `exclude_ik14_full.txt`
   (holdout structures and class-3 Tanimoto ≥ 0.7 neighbours). Together with step 1: 178,911 rows dropped.
3. **By the kit's own identity key** (stereo-stripped, tautomer-canonical InChIKey14, computed by the kit's `structure()`).
   * A wrapper rejects any structure whose kit key is a holdout key.
   * This matters: the kit key equals our metric ik14 for only **95.8%** of holdout SMILES (and 95.9% of candidates)
     because of tautomer canonicalisation.
   * 46 SMILES were blocked by this rule alone.

Overlap after preparation (strict variant = primary), counted separately for the kit's train split and its validation
split:

| check | kit train | kit validation |
|---|---|---|
| holdout ik14 (all 1,750) | **0** | **0** |
| holdout kit-key, class 1 / class 2+3 | **0 / 0** | **0 / 0** |
| `exclude_ik14_full` | **0** | **0** |

The refit uses train ∪ kit-validation identities, so it is also 0. The kernels assert this and would have stopped
otherwise.

**Secondary "real" variant.** It removes only `train_exclude_rows` plus the class-2/3 identities.
* Class-1 structures keep their non-query spectra (301 class-1 ik14s in the kit's train split), as in the real test,
  where class-1 structures are in train. Our own PeakFormer was trained the same way.
* Class-2/3 overlap 0.
* The one `exclude_ik14_full` key present is a class-1 kit key.
* It changes nothing: the kit stays weak even when it has seen the class-1 structures.

## Results (wMRR within the top-300 lists; subsets renormalised over the classes present)

| ranking | wMRR all | np_ex | e180 | public | MRR c1 | MRR c2 | Δ vs model_score [95% CI] | Δ vs final_score [95% CI] |
|---|---|---|---|---|---|---|---|---|
| ours model_score (first stage) | 0.3332 | 0.3520 | 0.1649 | 0.2733 | 0.819 | 0.519 | – | −0.047 [−0.054, −0.039] |
| ours final_score (stage-2 OOF) | **0.3797** | 0.4442 | 0.2118 | 0.3117 | 0.848 | 0.711 | +0.047 [+0.039, +0.054] | – |
| kit16 (strict, refit) | 0.0816 | 0.0316 | 0.0803 | 0.0640 | 0.123 | 0.235 | −0.252 [−0.264, −0.239] | −0.298 |
| kit80 (strict, refit) | 0.1292 | 0.0396 | 0.1224 | 0.1063 | 0.206 | 0.358 | −0.204 [−0.217, −0.191] | −0.251 |
| kit z-mean 16+80 (strict, refit) = "kit" | 0.1208 | 0.0382 | 0.1159 | 0.0970 | 0.190 | 0.338 | −0.212 | −0.259 |
| kit80 real (class-1 seen) | 0.1315 | 0.0484 | 0.1177 | 0.1047 | 0.227 | 0.340 | −0.202 | −0.248 |
| z(ms) + 0.25 z(kit) | 0.3334 | 0.3567 | 0.1643 | 0.2729 | 0.820 | 0.519 | +0.000 [−0.002, +0.003] | −0.046 |
| z(ms) + 0.5 z(kit) | 0.3346 | 0.3582 | 0.1667 | 0.2733 | 0.819 | 0.527 | +0.001 [−0.002, +0.005] | −0.045 |
| z(ms) + 1.0 z(kit) | 0.3331 | 0.3504 | 0.1706 | 0.2731 | 0.804 | 0.540 | −0.000 [−0.005, +0.005] | −0.047 |
| z(fs) + 0.25 z(kit) | 0.2678 | 0.2309 | 0.1785 | 0.2320 | 0.539 | 0.585 | −0.065 | −0.112 [−0.124, −0.100] |
| z(fs) + 0.5 z(kit) | 0.2290 | | | | | | | −0.151 |
| z(fs) + 1.0 z(kit) | 0.1946 | | | | | | | −0.185 |
| leader-safe: rank 1 = fs, ranks 2–25 by z(fs) + 0.25 z(kit) | 0.3753 | 0.4400 | 0.2104 | 0.3079 | 0.836 | 0.706 | +0.042 | −0.0044 [−0.0069, −0.0020] |
| leader-safe, w 0.5 | 0.3724 | | | | | | | −0.0074 [−0.0103, −0.0046] |
| leader-safe, w 1.0 | 0.3697 | | | | | | | −0.0100 [−0.0131, −0.0071] |
| **public recipe**: 1/(3+b) + w/(3+n), w 0.25 at rank 1, 0.75 on 2–25 (b = stage-2 rank, n = kit rank) | 0.3766 | 0.4420 | 0.2120 | 0.3068 | 0.838 | 0.709 | +0.043 | **−0.0032 [−0.0050, −0.0014]** |
| same, kit80 alone | 0.3769 | 0.4392 | 0.2117 | 0.3089 | 0.840 | 0.708 | | −0.0029 [−0.0046, −0.0011] |
| leader-safe w 0.25, kit80 alone | 0.3763 | | | | | | | −0.0035 [−0.0060, −0.0010] |
| RRF ms + 0.75 kit, no leader lock | 0.3207 | | | | | | −0.0125 [−0.018, −0.007] | −0.059 |

Full tables (every variant × kit16/kit80/ensemble/real, best-validation checkpoints, per-source bootstrap, class × source,
recall) are in `kaggle_pkg/ablation_c/results/eval_tables.md`.

By source, against `final_score`, the public-recipe fusion is:
* np_ex −0.002 [−0.004, −0.001]
* e180 +0.000 [−0.002, +0.002]
* public −0.005 [−0.008, −0.002]

No subset is positive.

### Where the kit is (relatively) good and bad

**Strongest on enveda-180 class 2:** MRR 0.44 for kit80, against 0.59 for `model_score` and 0.76 for `final_score`.

**Fails on np_ex (timsTOF natural products):**

| | class 1 | class 2 |
|---|---|---|
| kit | 0.08 | 0.08 |
| `final_score` | 0.98 | 0.85 |

Conditional on the truth being in the list, mean truth rank (classes 1 and 2):

| ranking | mean truth rank |
|---|---|
| kit80 | 24 |
| `model_score` | 11 |
| `final_score` | 2.9 |
| ablation A's FPNet | 15.5 |

Fusing the kit into `model_score` lifts class 2 slightly (0.519 → 0.540 at w = 1) and costs the same on class 1, the same
pattern as ablation A. Stage 2 already captures more than that: class 2 goes from 0.519 to 0.711.

Compared with ablation A's fold-safe FPNet (0.164 on the same lists), the 80-epoch kit is weaker (0.129), and 16 epochs
is much weaker (0.082).

## Verdict

* **Negative. Do not integrate the scorer kit** as a fusion term, at the public weights or at any weight tested.
* Leak-free, it is too weak on our hard candidate lists to add information beyond our first stage. Our lists hold only
  same-mass candidates that our own model already ranked highly.
* Its own diagnostic (0.70) is measured against 256 mass/formula decoys from the training pool. That is a much easier
  setting, which explains why the retrain looks good there and not here.
* Stage 2 already dominates it: the leader-safe and public-RRF fusions with `final_score` are small but significantly
  negative.

What this does **not** rule out:

1. **Class 3 (weight 0.52), not testable here.** The truth is never in the list, so a scorer could matter only through
   generated or out-of-list candidates. Ablation A's caveat 1 applies the same way: the kit never sees the candidates our
   model cut.
2. **Kit z as a stage-2 feature.** Not run, as instructed. With univariate wMRR 0.13 and no fusion gain, the expected
   value is small. If it is ever tried, use OOF-only folds and the strict checkpoint.
3. **How much of the public notebooks' gain comes from the scorer.** By their own LB deltas, the scorer fusion is worth
   only about 0.001 to 0.007 (0.465 → 0.466 → 0.472 → 0.480). The "0.10 of the gap" in SYNTHESIS is mostly their frozen
   0.465 base (candidate pool, library and analog layers, rank-1 handling), not the neural scorer. That agrees with this
   result. The next places to look remain G1/G3 (leader-safe merge on our own stage 2, the external-library overlay) and
   class 3.

Integration plan: none recommended. For the record, the measured cost if it were ever wired into
`run_pipeline.py` (after stage 2, as a ranks 2–25 term):
* Featurisation: kit `structure()` at about 90 SMILES/s on 4 CPUs. For 400 molecules × 300 candidates (≈ 120k SMILES),
  that is about 22 min of CPU.
* GPU: under 1 min.
* Weights: 12 MB per model.
* It fits easily in the 9 h budget. It just does not help.

## Files and ids (everything private, nothing committed, nothing submitted)

* **Kaggle dataset:** `homeshwarrao/casmi26-ablation-c-input` (`cand_top300.parquet`, `mol_fold.csv`, `per_molecule.csv`,
  `s2_oof_scores.parquet`, unmodified kit code + NOTICE).
* **Kaggle kernels:**
  * `homeshwarrao/casmi26-ablation-c-kit16`: v1 = smoke test, v2 = full run, 2.7 h.
  * `homeshwarrao/casmi26-ablation-c-kit80`: v1, 3.7 h.
  * `homeshwarrao/casmi26-ablation-c-eval`: v1, CPU.
* **Code:** `kaggle_pkg/ablation_c/kit_train_score.py` (template), `k16/`, `k80/`, `eval/` (kernel dirs with metadata),
  `STATUS.md` (log).
* **Outputs:**
  * `kaggle_pkg/ablation_c/out_kit16/`, `out_kit80/`: per-candidate scores `scores_kit*.parquet`, `checks_kit*.json`
    with all overlap counts, the trained models.
  * `kaggle_pkg/ablation_c/results/`: `eval_tables.md`, `rr_per_molecule.csv`, `truth_rank_per_molecule.csv`.
  * `out_smoke/`: the smoke run.
