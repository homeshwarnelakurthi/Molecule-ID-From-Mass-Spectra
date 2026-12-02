# Ablation A: public fold-safe FPNet vs our PeakFormer first stage (leak-free, our validation holdout)

Question: is the public "fold-safe FPNet" (retrieval loss + BCE, scored f.z) a better first-stage fingerprint model than our
PeakFormer (pure BCE, scored by fingerprint log-likelihood `fp_ll`)? Measured on our 1,750-molecule validation holdout, on our top-300
first-stage candidate list per molecule.

**Answer: no, not by itself.** Leak-free, FPNet's f.z ranks the answer *worse* than our `fp_ll` (wMRR 0.164 vs 0.218, delta -0.054, CI [-0.067, -0.041]),
and adding it to our full first-stage ranking (`model_score`, wMRR 0.333) changes nothing (fusion delta -0.002, CI [-0.009, +0.004]).
It is better only in the tail (class-2 recall@25 given in list: 0.92 vs 0.84). The FPNet-vs-ours model gap does **not** explain the 0.366 vs ~0.49 LB gap
within this candidate set; the remaining candidates for the gap (candidate generation, class 3, priors) are not testable on a top-300 list (see caveats).

## Protocol and leak control

* Fold mapping: `query_map.row` (training-file row of each holdout spectrum) -> `spectra_folds.parquet.fold_identity` (identity-disjoint fold k).
  All spectra of a molecule are in one fold; the stored ik14 of the row equals our ik14 for 5610/5610 spectra; the ik14 -> fold join gives the same fold.
  Folds: 0:359 1:340 2:352 3:344 4:355 molecules.
* Molecule of fold k is scored **only** with `fpnet_fold{k}.pt` (never trained on fold k nor on the 250 NP-example identity groups).
  `check_inputs_fold{0-4}.json`: `passed: true`, `fold_training_overlap: 0`, `panel_training_overlap: 0`. For fold 0 I re-derived it from `split.parquet`
  (153+151 fold-0 e180/public molecules are `hold`, 55 np_ex are `np`; all other holdout molecules are `train` for model 0).
* All 250 `np_ex` molecules (plus 1 `public`) are in NP identity groups, i.e. unseen by **all five** models; only those 251 can be scored by the 5-model ensemble leak-free.
  For all other molecules the ensemble / single-model rows are **LEAKY** (the other 4 models trained on them) and are shown only as a diagnostic:
  class-1 MRR is 0.55-0.60 with a model that saw the molecule vs 0.295 for the unseen model, i.e. memorisation roughly doubles class-1 MRR. Public notebooks
  that score training molecules with the all-data FPNet overstate it the same way.
* Fingerprints: recipe from `casmi/chem.py`: `raw_fingerprint(standardize_smiles(smi))[fp_bits]` (ECFP4/6, FCFP4, RDKit6, AP, TT, MACCS; 10226 selected bits).
  Verified in the kernel against the public `pool_fp.npy`: 4000 random pool molecules, exact row match 100.0%, bit agreement 100.0% (with and without standardisation).
  `fp_bits.npy` is byte-identical to the v2-pool one. 25/487,595 candidate rows failed to fingerprint (zero bits).
* Spectra: `casmi.fpnet.prep_peaks` + `collate` with the training-eval protocol: cleaned like the spectrum cache (<= prec+2, floor 1e-3, top 512), up to 8
  spectra of one polarity merged (`merge_spectra`), mean CE, `n_merged = sum(max(1, n_CE))` capped 8, adduct/precursor of the first spectrum. Per-molecule z = mean over polarity groups.
  Primary (declared before looking at labels) = merged by mode, electron offset corrected like our pipeline (`mode_fix`). Sensitivity: per-spectrum mean, merged by (mode, adduct),
  and offset left in. Differences between them are small (wMRR 0.164-0.170).
* Scores: f.z (candidate bits . logits). The sigmoid log-likelihood sum(b log p + (1-b) log(1-p)) = f.z - sum(softplus(z)): identical ranking within a molecule (verified, identical numbers);
  cosine / soft-Tanimoto of bits with sigmoid(z) are much worse (wMRR 0.02).
* Candidate list: our top-300 per molecule by first-stage `model_score` from `kaggle_pkg/out_holdout_eval_pf2/feats_holdout_pc_fp_oof.parquet`, deduplicated on ik14 (487,595 rows).
  SMILES are resolved by ik14 (PubChem-full for PubChem-tier rows; train.parquet / COCONUT / LOTUS for db-tier rows); in-kernel check: SMILES -> InChIKey14 equals ik14 for 100% of 3000 sampled rows and 100% of the truth rows.
* Metric: MRR@25 per molecule within the list, class weights 0.28/0.20/0.52, tie = favourable to truth like the reference eval (continuous scores, ties negligible).
  Subsets (np_ex / e180 / public) re-normalise the class weights over the classes present. Bootstrap: paired, class-stratified, 2000 resamples, 95% percentile CI.

## Headline (wMRR over the top-300 lists; class 3 has no answer in the list by construction)

| ranking | wMRR all | np_ex | e180 | public | MRR c1 | MRR c2 | delta vs fp_ll [95% CI] |
|---|---|---|---|---|---|---|---|
| ours fp_ll | 0.2182 | 0.2022 | 0.1416 | 0.1732 | 0.466 | 0.439 | - |
| ours fp_cos | 0.2323 | 0.2156 | 0.1573 | 0.1789 | 0.486 | 0.481 | +0.014 [+0.006, +0.022] |
| ours model_score (first-stage LambdaRank) | 0.3332 | 0.3520 | 0.1649 | 0.2733 | 0.819 | 0.519 | +0.115 [+0.101, +0.129] |
| **theirs f.z (fold model k, leak-free)** | **0.1644** | 0.1224 | 0.1343 | 0.1268 | 0.295 | 0.409 | **-0.054 [-0.067, -0.041]** |
| theirs f.z, per-spectrum mean | 0.1699 | 0.1234 | 0.1378 | 0.1333 | 0.305 | 0.423 | -0.048 [-0.061, -0.036] |
| theirs f.z, merged by (mode, adduct) | 0.1691 | 0.1246 | 0.1363 | 0.1326 | 0.305 | 0.419 | -0.049 [-0.063, -0.036] |
| theirs f.z, offset kept | 0.1645 | 0.1222 | 0.1346 | 0.1268 | 0.294 | 0.411 | -0.054 [-0.067, -0.040] |
| fusion z(f.z) + z(fp_ll) | 0.2284 | 0.2058 | 0.1692 | 0.1715 | 0.445 | 0.519 | +0.010 [+0.001, +0.019] |
| fusion z(f.z) + z(model_score) | 0.3309 | 0.3575 | 0.1789 | 0.2636 | 0.779 | 0.564 | +0.113 [+0.100, +0.126]; vs model_score -0.002 [-0.009, +0.004] |
| fusion 2 z(f.z) + z(model_score) | 0.3131 | 0.3297 | 0.1835 | 0.2461 | 0.708 | 0.575 | vs model_score -0.020 [-0.029, -0.011] |
| rank-fusion 1/(3+r) | 0.3019 | 0.3115 | 0.1776 | 0.2400 | 0.681 | 0.556 | vs model_score -0.031 [-0.039, -0.024] |
| *LEAKY* 5-model mean f.z (all molecules) | 0.2905 | 0.1411 | 0.1907 | 0.2824 | 0.605 | 0.605 | not valid except np_ex |
| 5-model mean f.z, **np_ex only (valid)** | - | 0.1411 | - | - | - | - | vs single fold model 0.1224: ensemble +0.019 |

Reference: full shipped pipeline (stage 2) on the same holdout 0.3573 (np_ex 0.385, e180 0.160, public 0.315, renormalised).
Per-fold wMRR of theirs: 0.163 / 0.163 / 0.175 / 0.159 / 0.161 (ours fp_ll 0.208-0.229): no fold effect.

Where the differences are: theirs is clearly worse on class 1 (0.295 vs fp_ll 0.466; the first-stage library features push `model_score` to 0.819) and on np_ex natural products,
roughly equal on e180 (0.134 vs 0.142, CI of the difference includes 0), and slightly better in the tail of class 2.

Recall within the list (all-molecule denominators; class 3 = 0 by construction):

| ranking | c1 top1 | c1 top5 | c1 top25 | c2 top1 | c2 top5 | c2 top25 |
|---|---|---|---|---|---|---|
| ours fp_ll | 0.350 | 0.606 | 0.771 | 0.312 | 0.600 | 0.735 |
| ours model_score | 0.763 | 0.898 | 0.938 | 0.403 | 0.657 | 0.773 |
| theirs f.z (fold k) | 0.173 | 0.456 | 0.709 | 0.258 | 0.598 | 0.807 |
| fusion z(f.z)+z(model_score) | 0.701 | 0.884 | 0.938 | 0.437 | 0.716 | 0.833 |

Truth is in the list for 361/371 class-1, 744/846 class-2, 0/533 class-3 molecules (1105/1750). Conditional on being in the list, class-2 top-25: theirs 0.918, fp_ll 0.836, model_score 0.879; top-1: theirs 0.293, fp_ll 0.355, model_score 0.458.
Mean truth rank in the list (class 1+2): theirs 15.5, fp_ll 24.4, model_score 10.9: FPNet has fewer catastrophic misses but a weaker top-1.
(The retrieval loss does what it was designed for: better ordering of the true structure among hard isomers in the tail; it is not better at the top, where our library/analog features dominate.)

Possible small gain: class 2 with the fusion z(f.z)+z(model_score) is +0.045 MRR (0.564 vs 0.519) while class 1 loses 0.040; net zero with class weights.
A gate that applies the fusion only where the library evidence is weak could capture at most about +0.009 wMRR (0.20 x 0.045). Not tested (would be selected on the holdout).

## Caveats and bias of the candidate set

1. The list is our own top-300: PubChem window (5 ppm) -> top 4000 by our `fp_ll` -> LambdaRank top 300 (uses `fp_ll`, library and fold features). A candidate our model disliked never reaches FPNet.
   This favours our rankings at the top and caps FPNet: for the 10 class-1 and 102 class-2 molecules whose truth is outside the list (and all 533 class-3), a better fingerprint model could have found the answer
   but cannot here. The size of that effect is unknown without scoring FPNet on the full PubChem window (a bigger kernel: ~10^5 candidates per molecule x 1750; not done).
   Evidence that FPNet is complementary on hard cases: among in-list class-1/2 truths that our `model_score` ranked below 100 (3% of them), FPNet puts 77% into its top-25 vs 11% for our fp_ll.
2. Class 3 carries weight 0.52 and cannot be assessed here (no answer in the list). The LB gap is probably concentrated there (candidate generation, popularity/NP priors), which this ablation does not touch.
3. `model_score` is the OOF-LambdaRank score fitted with `fp_ll` features; a fair "swap in FPNet" experiment would retrain the ranker with FPNet features (`z`-score of f.z, rank) in the OOF CV. Only a fixed fusion was tried.
4. FPNet was trained with all libraries including Enveda; our holdout molecules are not leaked into model k (verified), but candidates that are training structures of model k are not special-cased (same as the real test).
5. The per-molecule electron offset convention only matters at the 1e-3 level (no effect: 0.1644 vs 0.1645).
6. Which structure SMILES came from which source (PubChem vs train/COCONUT/LOTUS) can differ from the original pipeline in stereo/charge; fingerprints ignore it and the in-kernel ik14 check passed.

## What went wrong on the way (kept for the record)

The first full run used `data/work/holdout/cands.parquet` to resolve SMILES of db-tier candidates by `cand_id`; that map does not correspond to the `cand_id`s of the Kaggle feature table (SMILES -> InChIKey14 matched 0% for db-tier rows),
so class-1 truths were fingerprinted from the wrong structures (this produced a spurious "FPNet is terrible on class 1/np_ex" result, wMRR 0.082). Fixed by resolving SMILES by ik14 and adding the in-kernel SMILES<->ik14 guard; all numbers above are from the fixed run (kernel version 4).

## Files and ids

* Kaggle dataset (private): `homeshwarrao/casmi26-ablation-a-input` (`cand_top300.parquet`, `mol_fold.csv`).
* Kaggle kernel (private, GPU T4, no internet): `homeshwarrao/casmi26-ablation-a-fpnet`, version 4 is the reported run (v1 = 40-molecule smoke test, v2/v3 = superseded). Run time ~14 min.
  Attached: the dataset above, `homeshwarrao/casmi26-holdout`, `dmitriigluzdov/casmi26-fold-safe-fpnet`, `ahmedberatozer/casmi26-v3-models`, `ahmedberatozer/casmi26-v2-pool`, `metric/rdkit-2026-3-3-wheel`.
* Code: `D:\Enveda CASMI 2026\kaggle_pkg\ablation_a\` : `build_inputs.py` (fold map + candidates + SMILES), `ablation-a-fpnet.py` + `kernel-metadata.json` (kernel), `evaluate.py` (local metrics + bootstrap).
* Kernel outputs: `kaggle_pkg\out_ablation_a\` (`ablation_a_scores.parquet` with all per-candidate scores, `recipe_check.json`, `run_info.json`, `z_primary_f16.npy` = fold-safe logits per molecule, `mol_fold_used.csv`); smoke output `kaggle_pkg\out_ablation_a_smoke\`.
* Result tables: `kaggle_pkg\ablation_a\results\eval_tables.md` (all variants, per class x source, recall, per-fold, NP-group ensemble, bias diagnostics), `rr_per_molecule.csv`, `truth_rank_per_molecule.csv`.
* Public inputs downloaded for reading (small files only): `research\public_nb\dl\` (casmi code, fold files, split.parquet, eval_ckpt.py).
* Nothing committed, nothing submitted; all Kaggle objects private.
