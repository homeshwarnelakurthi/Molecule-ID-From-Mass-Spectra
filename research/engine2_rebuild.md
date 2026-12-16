# Engine 2: eligible rebuild (2026-12-02)

Goal: re-enable Engine 2 of the exp356 frozen 0.465 pipeline (worth roughly +0.015 LB, `exp356_eligibility.md` §3)
without the ineligible inputs: prvsiyan `rank_train.npz` (#745072), megayak `sim_rank_rows_nofp.npz` (no code),
prvsiyan `fp-models-v2` and the copied candidate tables.

## 1. What Engine 2 is (recovered from frozen cell 32, `ENG_FILES` + `eng_runner.py`)

Source: `FROZEN_B64` in `kaggle_pkg/exp356_fork/casmi26-exp356-fork.ipynb`, frozen cell 32. It writes `pv.py`,
`pv_fp.py`, `casmi_engine.py` and `eng_runner.py` and runs `eng_runner.py` in a subprocess (4 h timeout). Output is
`eng_lists.json` = {molecule_id: {smiles, keys}}, the top 40 unique tautomer-canonical InChIKey14 in blend order.
That feeds RRF fusion (cell 45), ICE union (41), metric-identity fusion (49) and the rank-2 insert (53).

**Run-time settings in `eng_runner.py`:** `RANK.W_A = (0.35, 0.55)`, `RANK.SEEDS = (0, 1)`, `CFG.N_ANALOG = 200`.
`fp_bits.npy` comes from prvsiyan's COCONUT dataset (6,930 bits).

**Per test molecule (`compute_channels`):**
- **Target:** the median neutral mass over the molecule's spectra (`pv.neutral_mass`, adduct table).
- **Candidates:** pool entries within ±10 ppm, or ±30 ppm when the window is empty.
- **Pool:** prvsiyan COCONUT (436,389) ∪ ChEBI+LMSD (sergiomalv, 98,433 new) ∪ PubChemLite CC0 (franciscoangulo, 385,760) ∪ the library's training structures. Every entry has a 6,930-bit packed fingerprint: Morgan r2 4096 | Morgan r3 4096 | RDKit path 2048 (maxPath 6) | MACCS, restricted to `fp_bits` (1,460 m2, 3,283 m3, 2,048 rk, 139 MACCS).
- **Library channel:** the train library rows within ±10 ppm of the target (formula mass preferred). For each candidate:
  - the max entropy similarity (`lib`),
  - the mean (`lib_mean`),
  - the max adduct-shifted similarity (`libsh`),
  - the row count (`lib_cnt`).
- **Analog channel:** one representative spectrum per pool structure (timsTOF first, then the richest). The search is a shifted entropy similarity within ±200 Da. It keeps the top 200 analogs (`ana`), and the same again per polarity (`anapol`).
- **FP model:** prvsiyan FPNet (`pv_fp`: 6-layer, d = 512, 36.0 M parameters, 6,930 outputs). It averages `fp_single_s2.pt` (per spectrum) and `fp_merged_m1.pt` (merged spectrum), giving logits `zlog`.
- **MetFrag-lite:** fragment masses from up to 2 bond breaks (34 bonds at most). It gives the explained-intensity scores `frag`, `frag_ad`, `frag_mean` and `frag_pol`.

**Ranker 1 ("pv", blend weight 0.88).** `fit_pv_rankers(rank_train.npz)`: 8 `HistGradientBoostingClassifier`
(max_depth 6, 500 iterations, learning rate 0.03, min_samples_leaf 80, l2 1.0), priors w1 ∈ {0.30, 0.60} × seeds 0–3,
sample weight w1 for M = 0 and 1 − w1 for M = 1. The features are block `base` = `pv.rank_features`, 31 columns:

| # | feature (per candidate, within the molecule's list) |
|---|---|
| 0–4 | lib, rank_norm(lib), max lib, lib − max, lib > 0 |
| 5–8 | ap = max_j tan(c, analog_j)·sim_j³, rank_norm(ap), max ap, ap − max |
| 9–13 | a1 = max tan·sim, best tan, tan to top analog, sim³-weighted mean tan, top analog sim |
| 14 | log(list size) |
| 15–20 | raw = fp·zlog: z(raw), rank(raw), raw − max, z(raw/√popcount), rank of that, is-max |
| 21–24 | frag, rank(frag), frag − max, z(frag) |
| 25–30 | lib·(1 − mr), ap·(1 − mr), FP-rank agreement of the lib best, FP-rank agreement of the ap best, agreement·max lib, corr(lib, −mr) |

**Ranker 2 ("ours" = megayak rows, weight 0.12).** `fit_rankers(sim_rank_rows_nofp.npz)`: 4 GBMs (W_A 0.35/0.55 ×
seeds 0,1) on blocks `base|libx|anapol|fragx` = 31 + 8 + 5 + 7 = 51 columns, scored with `zlog = None` (FP columns 0).
- `libx`: lib_mean and libsh, each as value, rank and relative value, plus log1p(count) and its relative value.
- `anapol`: polarity-matched analog propagation (ap, rank, relative value, sim⁶ version, top sim).
- `fragx`: frag_ad and frag_mean, each as value, rank and relative value, plus frag_pol.

**Blend:** within-molecule rank blend 0.88·(1 − rank_pv) + 0.12·(1 − rank_ours).

### Schema of the shipped rows (Kaggle kernel `homeshwarrao/casmi26-engine2-schema`, nothing downloaded)

| file | arrays | content |
|---|---|---|
| prvsiyan `rank_train.npz` (+ identical `.parquet`) | X (142,762 × 31 float32), Y, M, G | 819 query molecules (G) × 2 simulations (M = 0 class-1, M = 1 class-2, 71,381 rows each), exactly 1 positive per list (1,638 lists, mean 87 rows, median list size e^f14 ≈ 162 → lists sub-sampled), no structure ids |
| megayak `sim_rank_rows_nofp.npz` | X (399,790 × 51), Y, S, G (4,500), Q (7 query sets), blocks, sets | 2,250 molecules × 2 sims from np/gnps/riken/mona/msdial/massbank/pluskal; pool COCONUT + train (README) |
| megayak `sim_rank_rows_fp16k/fppair.npz` | X (399,790 × 39 = base+libx) | from megayak's own leak-free FPNet (not used by exp356) |

prvsiyan's rows have a strong FP signal: the positive is the FP model's top-1 in 42 % of the lists (feature 20).
megayak's README states that prvsiyan's public FP model "had seen" the library structures, so his class-2 rows are
likely leaky. Our rows are structure-held-out by construction (§2).

## 2. What we rebuilt / replaced (all code in `scripts/engine2/`, edits to public code marked `# E2:`)

| original input | status | our replacement |
|---|---|---|
| prvsiyan `rank_train.npz` (31-feature rows) | ineligible (#745072) | `build_rank_rows.py`: rows produced by **the inference code itself** (`e2_engine.molecule_record` + `features`) on train.parquet queries |
| megayak `sim_rank_rows_nofp.npz` (51-feature rows) | no generation code | the same simulation also writes the `base|libx|anapol|fragx` no-FP block (`X_ours`) |
| prvsiyan `fp-models-v2` (FPNet 6,930 bits) | partial training code | our PeakFormer `fpnet2` ×3 seeds (`scripts/baseline/fp_model2.py`, Morgan-2048 r2, trained with `train_exclude_rows.npy` removed; `homeshwarrao/casmi26-baseline-artifacts`). `pv.rank_features` gained `model_fp=` so model logits are scored on the candidates' Morgan-2048 bits |
| prvsiyan COCONUT copy + `fp_bits.npy`, sergiomalv ChEBI/LMSD, franciscoangulo PubChemLite | copies, no verified build | `build_pool.py` (kernel `homeshwarrao/casmi26-engine2-pool`): our rebuilt COCONUT 2026-11 (473,204) + LOTUS (150,291) from `build_candidate_dbs.py`, ChEBI `chebi.sdf.gz` (199,902 records → 134,145), LIPID MAPS LMSD (50,651 → 44,140), PubChemLite exposomics 2026-09-25 Zenodo 22953038 (469,602 → 468,488), + 275,810 train structures → **1,162,702** structures. Same 4-part fingerprint layout; bit rule = set in ≥100 and unset in ≥100 structures (10,397 bits). |
| eng_runner.py | public | `e2_runner.py` (same output contract) |
| GBM params, priors (0.30/0.60 × 4 seeds; W_A 0.35/0.55 × 2 seeds), 0.88/0.12 blend, ±10 ppm, N_ANALOG 200 | kept | unchanged |

### Structure hold-out (fold safety)
fpnet2 was trained without 153,495 rows; 10,709 structures have **all** spectra removed. Queries are drawn only from
those (minus the 1,750 holdout-evaluation structures → 9,330), so every FP feature in a training row comes from a
model that never saw the structure — a 1-fold hold-out instead of K-fold, chosen because the very same models are
then used at test time (no train/test feature shift, no extra GPU training). Each query structure yields:
- M = 0 (class-1 sim): ≤5 spectra of one source library as query; those rows hidden from the library; the
  structure's representative (analog-index) spectra are never used as queries, so it stays findable by its other spectra.
- M = 1 (class-2 sim): every spectrum of the structure hidden from library and analog search; structure stays in the pool.
- enveda positive-mode query spectra are electron-corrected (as the hidden test is). Lists without the true structure
  in the ±10 ppm window are dropped; lists > 400 keep the positive + 399 random negatives (features computed on the full list).
Caveat: 9,330 query structures are the class-3 Tc ≥ 0.7 neighbours of the holdout, i.e. clustered around ~530
chemotypes; and class-1 sim FP features come from a model that has not seen the structure (at test time class-1
structures were seen), so class-1 rows under-state FP confidence.

### Kaggle runs (all private)
| kernel | what | result |
|---|---|---|
| `homeshwarrao/casmi26-engine2-schema` v1 (CPU) | schema dump of the public Engine-2 inputs | §1 table |
| `homeshwarrao/casmi26-engine2-pool` v1 (CPU, internet) | `build_pool.py` | 1,162,702 structures, fp 10,397 bits + Morgan-2048. The final `manifest.json` write crashed (`srcmask` dtype, fixed in the script). Data files are complete; re-run the kernel once before nominating a final so the manifest (URLs, md5s, dates) is in the output. |
| `casmi26-engine2-rows-pilot-s0` | 24 queries | 33 lists, 862 rows (pilot) |
| `casmi26-engine2-rows-e2v1-s0/s1/s2` | 9,330 query structures, 3 shards | s0 / s1 / s2: 3,107 / 3,106 / 3,105 queries → 4,796 / 4,806 / 4,777 lists, 240,827 / 230,388 / 223,886 rows (total 14,379 lists, 695,101 rows; prvsiyan had 1,638 lists / 142,762 rows, megayak 4,500 / 399,790). 8 % of sims had no positive in the ±10 ppm window; class-1 sims impossible for 37 % of structures (only one source / only representative spectra). |
| `casmi26-engine2-eval-orig` / `-ours` | holdout comparison (§3) | |
| `casmi26-exp356-e2` v1 | exp356_clean + Engine 2, **pilot rows only (862 rows)** | smoke COMPLETE: Engine 2 ran in 203 s on 12 molecules (PeakFormer on cuda), `eng_lists.json` 12 lists, ICE_UNION added 844 Engine-2 candidates, RANK2_OVERLAY inserted 1; `submission.csv` 400 rows, unique ids, 1–25 candidates; no Traceback in any log. **This is the version the coordinator submitted as probe E2. It is under-trained.** |
| `casmi26-exp356-e2` v2 | same code (frozen SHA 954b9e82…), rows = e2v1 s0+s1+s2 | smoke COMPLETE: rankers fitted on 695,101 rows (8 + 4 GBMs, ≈10 min), Engine 2 771 s, 12 lists, ICE_UNION +820, RANK2 inserted 1; submission.csv 400 rows, unique, 1–25; no Traceback. **This is the version to probe.** |

`exp356_e2` edits (`kaggle_pkg/exp356_e2/build_e2.py` regenerates the notebook from exp356_clean). Frozen cell 32:
`ENG_FILES` = our pv.py / e2_engine.py / e2_runner.py; the public eng_runner write removed; `CLEAN_ENGINE2 = True`.
Outer: FROZEN_B64 + FROZEN_SHA256 re-pinned (4513e1ed… → 954b9e82…). Metadata: + `homeshwarrao/casmi26-baseline-artifacts`,
+ kernel outputs engine2-pool and engine2-rows-e2v1-s0..s2. Everything else = exp356_clean. On failure the cell
falls back exactly like the clean version (`ENGINE FAILED -> v4g lists kept`, then the CLEAN Engine-2-off path).

## 3. Holdout comparison (structure-disjoint, 1,217 class-1/2 holdout molecules)

Setup (`scripts/engine2/eval_holdout.py`):
- **Library:** both engines use the holdout library, i.e. train minus `train_exclude_rows`.
- **Queries:** the holdout queries are electron-corrected.
- **Our side:** our rows come from shards s0+s1 (2/3 of the final rows; s2 was not finished when the evaluation started). None of the 1,750 holdout structures is a query, and fpnet2 never saw a class-2 holdout structure.
- **Original side:** prvsiyan pool + fp-models-v2 + rank_train + megayak rows, run as `eng_runner.py` does. Its FP models and rows were built on all of train. We cannot check overlap with the holdout because no ids are shipped, so the original is likely *optimistic*, especially for class 2.

MRR@25 of the Engine-2 output lists (tautomer-canonical ik14). Diff = ours − orig; paired bootstrap 95 % CI:

| list | class 1 ours / orig | diff [CI] | class 2 ours / orig | diff [CI] |
|---|---|---|---|---|
| blend (what the pipeline consumes) | 0.791 / 0.839 | −0.049 [−0.075, −0.024] | 0.149 / 0.135 | +0.014 [+0.003, +0.025] |
| pv-style ranker only | 0.799 / 0.830 | −0.030 [−0.056, −0.004] | 0.149 / 0.134 | +0.014 [+0.003, +0.026] |
| no-FP ranker only | 0.726 / 0.783 | −0.057 [−0.084, −0.032] | 0.145 / 0.125 | +0.021 [+0.010, +0.031] |
| candidate recall (answer in window) | 0.978 / 0.978 | | 0.205 / 0.181 | |

Reading:
- **Class 2:** ours is significantly better. Part of this is recall from the larger pool (our LOTUS + full ChEBI, +2.4 pts), and part is ranking: MRR/recall is 0.73 for ours vs 0.74 for orig, so ranking quality is roughly at parity.
- **Class 1:** ours is clearly worse (−0.049). Recall is identical, so this is a ranking loss. Likely causes:
  - our class-1 rows get FP features from a model that never saw the structure, while at test time class-1 structures were seen, so the rankers under-weight FP agreement;
  - our query set is clustered (class-3 neighbours);
  - 2/3 of the rows.
- **Class-weighted** (0.28·c1 + 0.20·c2, class 3 = 0 for both): ours 0.251 vs orig 0.262, i.e. −0.011 on the Engine-2 lists alone. In the pipeline, Engine 2 enters only through RRF fusion (α 0.6 behind the main list), the ICE union and the rank-2 insert, and class 1 is dominated by Engine 1's library match. So the LB effect should be well under this list-level gap. Expectation: E2 recovers most, not all, of the ≈0.015 Engine-2 value.
- **Fixes to try (not done):**
  - class-1 rows from structures seen by fpnet2, with query spectra from a held-out source library (a spectrum-level, not structure-level, hold-out, matching test-time class 1);
  - rows from the 1,379 holdout class-2/3 structures as well;
  - cap rows per cluster.

## 4. Where exp356_clean's Engine-2-off path differs from the fork (beyond Engine 2 itself)

These are candidates for the 0.096 gap (clean 0.418 vs as-is fork 0.514). They come from a diff of the decoded frozen pipelines, fork vs clean, plus the outer notebook and metadata.

**Frozen pipeline, active only because `ENG = {}`:**
1. **Cell 41, ICE/GL input (ICE_UNION).** The fork feeds `ice_candidates(main top-N ∪ Engine-2 top-40 not in main)` for molecules that *have* an Engine-2 list. Clean feeds `ice_candidates(main top-N)` for *every* molecule. The result: different same-formula groups get forward-scored, there is no GL/ICE evidence for Engine-2-only isomers, and ICE_BUDGET is spent differently.
2. **Cell 41, H1 GLACIER.** An empty result now degrades instead of raising in commit runs. This is commit-only, so it has no effect on the rerun.
3. **Cell 45, fusion and re-order.**
   - The fork: RRF-fuses main + Engine-2 (1/(3+r) + 0.6/(3+r_e)), then applies `ice_fuse.rerank` + `gl_fuse.rerank_multi` to the *fused* list, only for molecules with a non-empty Engine-2 list. It writes FUSION_OVERFLOW = fused ranks 26–40.
   - Clean's `else` branch: runs `fuse2(main, [])` (main order only) and then the same GLACIER `rerank_multi` on the *main list of every molecule with ICE scores*, which **may move rank 1** (it counts `rank-1 changed`). FUSION_OVERFLOW then holds main ranks 26–40 instead of fused ones.
   - This GL-on-unfused-main-list rank-1 movement is the prime suspect: across public ablations, layers allowed to move rank 1 cost 0.018–0.118.
4. **Cell 48, metric audit / safe tail.** The assert was relaxed. Tail filling from Engine-2 lists becomes a no-op, so shorter lists get padded from other sources.
5. **Cell 49, metric-identity fusion.** No-op without ENG; the fork changes lists here.
6. **Cell 50, postflight.** `eng.get` guards are bookkeeping only. Without them, versions 1–3 would KeyError.
7. **Cell 53, Engine-2 rank-2 insert.** No-op (fork: Engine-2 leader inserted at rank 2).
8. **Cell 52, window-40 overlay / cell 51 fragment gap.** These read `FUSION_OVERFLOW`, so with Engine 2 off they see main ranks 26–40 instead of fused candidates.

**Frozen pipeline, independent of Engine 2:**

9. **Cell 36, external reference spectra.** `TABLE → None`, so the 751 MassBank/MoNA/GNPS reference spectra are dropped from the Engine-1 library.
10. **fpnet-full1 not attached.** The Engine-1 FP bank falls back to v4b `fpnet_0.pt` (log: `fpnet_0 (A) FALLBACK`). This touches every Engine-1 list, the PubChem channel, UNIQ and VT.
11. **v4g bundle → Özer originals (v4b, v3, v2-pool).** The audit hash-checked the MANIFEST, but the v4g copies may come from different versions than the current Özer datasets. Verify file SHA-256s against the fork's `v43_mounted_input_hashes.json`.
12. **DreaMS vacant-slot fill dropped** (hengck23 files missing), so empty slots stay unfilled or padded.
13. **Cell 54, `V43_DATASET_SOURCES` changed** (receipt only).

**Outer notebook:**

14. `CLEAN_EXTLIB='ours'` swaps the ext-lib overlay (Source A gnps-full + Source B MassBank) for our library. Same thresholds, but different spectra and rank-1/rank-2 promotions.
15. `CLEAN_FR325=False` turns FR 3-25 off.
16. `CLEAN_VT=False` turns the VT tier off, which also drops scorer-v2/x1full.
17. `COMMIT_MODE 'smoke'` affects commit runs only (`not IS_RERUN` guards).
18. RDKit wheel source changed (software only).

**Suggested bisection:**
- The E2 probe isolates items 1, 3–8 jointly. With pilot rows it is a weak Engine 2, though.
- A run with the fork's assets but `CLEAN_ENGINE2=False` would isolate the Engine-2-off path (1–8) from the asset swaps (9–16).
- Item 10 (fpnet-full1) and items 14 / 16 are the largest single asset changes.

## 5. Status and remaining eligibility caveats
- exp356_e2 v1 smoke: COMPLETE (pilot rows, submitted as probe E2). v2 (full rows): smoke COMPLETE. Hidden-test runtime estimate: Engine 2 ≈ 10 min of fitting + ≈2–4 s per molecule, well inside its 4 h timeout.
- **Caveats:**
  - Engine 2's *code* is the public notebook's (pv.py / casmi_engine.py, prvsiyan lineage, embedded in a public notebook; licence = Kaggle notebook default Apache-2.0, not stated explicitly).
  - fpnet2 and rows are ours with published code.
  - Pool sources are public (COCONUT CC BY, LOTUS CC0, ChEBI CC BY, LMSD CC BY, PubChemLite CC BY) with download URLs. The download dates go into the manifest once the pool kernel is re-run.
  - The rest of exp356_clean keeps its RISKY items (Özer v4b/v3/v2-pool, PubChem popularity tier, ICEBERG/GLACIER wrappers), unchanged by this work.
  - Not bit-reproducible: Kaggle CPU thread order, plus HistGBM is deterministic per seed but its row order depends on shard order (fixed by filename sort).

## 6. Bisect results and path C (2026-12-03)
- **V4G = 0.422** (clean 0.418 + bundle FP-bank model fpnet_full1). Item 10 is worth ~+0.004, so it is not the gap.
  Training our own FP-bank model (kaggle_pkg/train_bank_full, Colab notebook) is shelved.
- Probes pushed 21:3x UTC, both Engine 2 off:
  - **GL0** (kaggle_pkg/exp356_gl0): clean, with item 3 (GLACIER re-order of every main list, may move rank 1) disabled.
  - **ASR** (kaggle_pkg/exp356_asr): clean, with items 10 + 14-16 restored (public ext-lib A+B, FR 3-25, VT tier, bundle).
- Reading: ASR high (>=0.48) -> the gap is in the asset tiers (VT / FR 3-25 / ext-lib); next split those three and
  rebuild the winner with our own build code. ASR ~0.42-0.44 -> the gap is Engine 2 + frozen code (items 1-9, 12):
  GL0 and the full-rows Engine-2 probe (exp356_e2f) are next.
- **BASELINE-FULL = 0.335** (own pipeline v12 = 0.366, with its two models retrained on all training rows; kaggle_pkg/kernel_full).
  Pre-registered 0.37-0.38, so this is a clear miss (-0.031). Likely cause: the downstream stages (scorer / fusion
  weights) were fit on held-out-style model outputs, and full-data models shift those inputs. Do not retrain own models
  on all rows without refitting the stages that consume them.
- **ASR = 0.432** (clean + ext-lib A+B, FR 3-25, VT tier, bundle; Engine 2 off). The public asset tiers together are
  worth only +0.014, so ~0.08 of the fork's 0.514 sits in Engine 2 plus the frozen-code items (9, 11, 12).
- **GL0 = 0.400**. Disabling the Engine-2-off ICE/GLACIER re-order COSTS 0.018, so that re-order is a gain and stays.
  The "prime suspect" in item 3 is cleared.
- Next: **E2 v2** (our Engine 2, full ranker rows) submitted 2026-12-05 ~00:50 UTC, pre-registered 0.44-0.47 / ~0.43.
  E2F (full-data fpnet2 swapped in at inference) is on hold: BASELINE-FULL showed that swapping full-data models
  under stages fit on held-out outputs lost 0.031.

- 2026-12-05 07:04 UTC: **E2 v2 = 0.449** (pre-registered 0.44-0.47 "if more rows make our Engine 2 work"). Full
  ranker rows lift our own Engine 2 from 0.427 (862 pilot rows) to 0.449 on clean (0.418): +0.031 over clean and +0.017
  over ASR (public assets). Eligible base for the next combinations: E2 v2 + public asset tiers (ASR switches) + FFX.
