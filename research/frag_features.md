# MetFrag-lite fragment-explanation features

Code: `scripts/features/frag.py` (features), `scripts/features/eval_frag.py` (local sample eval),
`kaggle_pkg_frag/` (Kaggle CPU kernel `homeshwarrao/casmi26-frag-feats` + private dataset `homeshwarrao/casmi26-frag-code`).
Outputs: `data/work/frag/sample_feats.parquet`, `auc.csv`, `mrr_sample.csv`.

## Method

Per candidate SMILES (RDKit graph, implicit H folded into heavy-atom masses):

* **Cleavage events**: `B` = cut one acyclic bond (graph bridge, found by an iterative Tarjan DFS; the side of the cut is
  the DFS subtree, so a side mask is one vectorised comparison); `R` = cut a pair of ring bonds that disconnects the graph
  (for each ring bond e, bridges of G-e that are ring bonds; works for fused/spiro systems, not just SSSR rings).
* **Depth 2**: `BB` and `BR` combinations. The fragments are the non-empty intersections of the two cut sides (these are
  exactly the connected components), so all fragment masses come from 4 matrix products
  `(side*atom_mass) @ side.T` — no per-fragment Python loop. Fragments < 25 Da or ≥ M-1 dropped; masses deduped at 1e-4 Da
  keeping the minimum cost.
* **Cost** (MetFrag-like): single C-C 1.0, single bond to a heteroatom 0.8, double 2.0, aromatic 2.5, triple 3.0; ring cut =
  sum of both bonds; depth-2 = sum of both events; +0.5 per hydrogen shift.
* **Ions**: positive `m + H+ + kH`, negative `m - H+ + kH`, k = -2..+2 (hydrogen rearrangements); `[M+Na]+`/`[M+K]+`
  additionally `m + Na+`/`m + K+`. NH4/formate/Cl/-H2O adducts use the plain (de)protonated series.
* **Spectra**: raw normalised intensities (not the sqrt-scaled baseline vectors), peaks 30 Da … precursor-0.5, ≥1 % of base
  peak, top 30; enveda positive holdout rows get the -1 electron fix (as `features.HOLDOUT_FIX`). Match tolerance
  max(0.005 Da, 10 ppm).
* **Features** (mean over the molecule's spectra): `frag_ei` (explained intensity, |k|≤1), `frag_ei2` (|k|≤2), `frag_np`
  (explained peak fraction), `frag_top10` (# of top-10 peaks explained), `frag_score` (Σ I/(1+cost_min) / Σ I),
  `frag_nfrag`, `frag_dens` (ions per Da; chance-match control), `frag_ei_x` (ei minus expected chance explanation),
  `nl_match_n/int`, `nl_miss_n/int` (neutral losses H2O, CO, CO2, NH3, CH3•, CH3OH, OCH3•, hexose 162.0528,
  deoxyhexose 146.0579, pentose 132.0423, glucuronide 176.0321 observed precursor→peak or peak→peak, split by whether the
  candidate contains the group, via SMARTS).
* In the re-ranker we also add within-molecule `*_rk` (percentile rank) and `*_gap` (max − value) of the main frag features.

## Speed

Local (Windows, 4 spawn workers): **3.9 ms / candidate CPU** end-to-end (fragment enumeration 2.7 ms, matching ~1 ms);
121,525 candidates in 119 s wall. SMILES are almost all unique across molecules (479k unique / 502k rows in holdout top-300),
so the per-SMILES cache rarely helps across molecules.
Kaggle CPU (`casmi26-frag-feats` v1, 4 workers): 502,080 holdout top-300 candidates in **690 s wall, 5.5 ms/candidate CPU**; output `kaggle_pkg_frag/out/frag_holdout_top300.parquet`.

## Sample results (local; all 1,217 class-1/2 holdout molecules × top-100 by OOF `model_score`)

True answer is in the top-100 for 749 of them.

Within-molecule AUC, true vs **same-formula** decoys in the top-100 (mean over molecules):

| feature | class 1 | class 2 |
|---|---|---|
| model_score (current ranker) | 0.972 | 0.790 |
| fp_ll | 0.649 | 0.699 |
| lib_max | 0.951 | 0.487 |
| **frag_score** | 0.738 | **0.876** |
| frag_ei_x | 0.694 | 0.821 |
| frag_ei2 | 0.677 | 0.820 |
| frag_np | 0.661 | 0.816 |
| frag_ei | 0.678 | 0.811 |
| frag_top10 | 0.679 | 0.805 |
| frag_nfrag / frag_dens | 0.42 | 0.48 |
| nl_* | 0.45–0.55 | 0.49–0.51 |

**Leakage control**: on 250 class-2 molecules, recomputing the features with the spectra of a *different* molecule of
similar precursor mass and same polarity drops the AUC to chance (frag_score 0.895 → 0.507, frag_ei 0.828 → 0.522), so the
signal is genuine spectrum explanation, not a structure prior.

Re-ranking: LambdaRank on top-K (lr 0.03, 15 leaves, 300 rounds), out-of-fold by `solution_meta.fold`.
`rerank_base` = same model on `model_score, ms_gap, orig_rank, fp_ll, fp_ll_z, lib_max, in_pubchem, in_coconut,
in_lotus, n_cands` (controls for "re-ranking itself"); `+frag` adds the frag features with `_rk/_gap`.
MRR@25 over all sampled molecules (true outside top-K counts 0), bootstrap 95 % CI on paired per-molecule differences:

| K | class | orig | rerank_base | +frag | Δ vs rerank_base [95 % CI] | Δ vs orig |
|---|---|---|---|---|---|---|
| 100 | 1 (n=371) | 0.820 | 0.821 | 0.816 | -0.005 [-0.019, +0.010] | -0.005 |
| 100 | 2 (n=846) | 0.131 | 0.118 | **0.257** | **+0.138 [+0.118, +0.159]** | +0.126 [+0.106, +0.146] |
| 100 | all 1+2 | 0.341 | 0.332 | 0.427 | +0.095 [+0.079, +0.110] | +0.086 [+0.071, +0.101] |
| 50 | 2 | 0.131 | 0.121 | 0.228 | +0.107 [+0.088, +0.124] | +0.096 |
| 50 | all 1+2 | 0.341 | 0.333 | 0.408 | +0.074 [+0.062, +0.088] | +0.067 |

(The raw-only variant without `_rk/_gap` is +0.114 on class 2 and slightly better on class 1: +0.009 [-0.000, +0.020].)
Larger K helps (more true answers reachable). Including class 3 (0 by construction) the whole-holdout MRR gain is ≈
+0.086 × 1217/1750 ≈ **+0.06**.
Top gains: `frag_score_gap`, `frag_score_rk`, then `frag_dens`, `frag_score`, `frag_nfrag` (size control).
The neutral-loss features carry ~no signal and can be dropped.

### Full holdout (Kaggle features, all 1,750 molecules; class 3 has no true answer in the pool and scores 0 throughout)

Kaggle features reproduce the local ones exactly (identical K=100 numbers). Evaluate with
`python -I scripts/features/eval_frag.py eval --src kaggle_pkg_frag/out/frag_holdout_top300.parquet --k 300`.

| K | class | orig | rerank_base | +frag | Δ vs rerank_base [95 % CI] | Δ vs orig [95 % CI] |
|---|---|---|---|---|---|---|
| 300 | 1 (n=371) | 0.820 | 0.822 | 0.815 | -0.007 [-0.019, +0.006] | -0.006 |
| 300 | 2 (n=846) | 0.131 | 0.120 | **0.295** | **+0.175 [+0.152, +0.197]** | +0.164 [+0.142, +0.186] |
| 300 | all (n=1750) | 0.237 | 0.232 | **0.315** | **+0.083 [+0.071, +0.095]** | +0.078 [+0.067, +0.090] |
| 100 | all (n=1750) | 0.237 | 0.231 | 0.297 | +0.066 [+0.055, +0.078] | +0.060 [+0.049, +0.071] |

K=300 > K=100 > K=50, so use K≥300 (or put the features into the main ranker for all candidates).
The raw-feature variant is slightly positive on class 1 (+0.008 [+0.000, +0.017]) while the `_rk/_gap` variant is
slightly negative there; a class-1 guard (e.g. keep original order when `mol_lib_best` is high) or blending the two
is a cheap follow-up.

## Integration plan

1. **Stage-2 re-ranker** (lowest risk; leaves `ranker.FEATURES` / ranker.txt untouched):
   after `predict()` in `run_pipeline.py`, take top-K per molecule by `model_score`, call
   `frag.compute(topk, frag.build_spec(test_df, holdout_fix=False), workers=4)`, add `_rk/_gap`, score with a
   second LambdaRank (`frag_ranker.txt`) trained on the holdout OOF top-K table (features = `base + frag` as in
   `eval_frag.py`), and re-order the top-K; candidates below K keep their original order. Columns:
   `frag_ei, frag_ei2, frag_np, frag_top10, frag_score, frag_nfrag, frag_dens, frag_ei_x` + `_rk/_gap` of
   `frag_ei, frag_ei2, frag_score, frag_ei_x, frag_top10, frag_np` + `ms_gap, orig_rank`.
2. **Alternatively add to `ranker.FEATURES`** (`frag_score, frag_ei_x, frag_ei2, frag_np, frag_top10, frag_nfrag,
   frag_dens` + within-molecule rank/gap computed in `add_derived`). This needs the features for *all* ~4,000 candidates
   per molecule: 400 × 4,000 × 4 ms ≈ 6,400 s CPU ≈ 30 min on 4 processes — also within budget, and avoids the K cutoff,
   but requires recomputing on the full holdout (5.5 M rows ≈ 1.5 h on a 4-core Kaggle CPU) to retrain the ranker.
3. **Runtime budget** on the hidden test (400 molecules): top-300 → 120k candidates × ~4 ms ≈ 8 min CPU ≈ 2–3 min wall on
   4 processes; negligible vs the 9 h limit. Use `holdout_fix=False` on the real test (it is already electron-corrected).
4. To train the stage-2 model: run `kaggle_pkg_frag` (done: top-300 for all 1,750 holdout molecules), merge with
   `feats_holdout_pc_fp_oof.parquet` (`fp_ll`, `lib_max`, … by `molecule_id, cand_id`), fit on all folds, save
   `frag_ranker.txt` into the artifacts dataset (by whoever owns that dataset's versioning).

## Caveats

* Class-1 (library-hit) molecules don't benefit; the stage-2 model must keep `model_score` dominant there (it does: Δ ≈ 0).
* Only holdout-derived evaluation; the hidden test candidate pool is built the same way, so the gain should transfer, but
  the holdout re-ranker is trained and evaluated on the same 1,750 molecules (OOF folds, structure-grouped).
* Ring-pair × ring-pair (RR) combinations and multi-step rearrangements are not enumerated.
