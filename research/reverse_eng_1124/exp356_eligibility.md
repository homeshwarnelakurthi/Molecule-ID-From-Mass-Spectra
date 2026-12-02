# exp356 (0.511) prize-eligibility audit and clean variant (2026-12-01)

Source read: `research/public_nb/2026-12-01/casmi26-exp356/` (identical code to our fork `kaggle_pkg/exp356_fork/`), the
embedded frozen 0.465 pipeline (`FROZEN_B64`, 59 cells, decoded), its Engine-2 sources (`ENG_FILES`), the P5 runner and
the VT files. Dataset file lists were read with `kaggle datasets files` (nothing downloaded). Rulings: `discussion_synthesis.md`
(#745072, #748882, #753662), `compliance_audit.md`, `datasets_and_gap.md`.

Rule applied: ELIGIBLE = open build code + permitted data. INELIGIBLE-NO-CODE = no build/generation code (or ruled
ineligible). RISKY = build code partial / not bit-exact, or licence or provenance unclear. Host position used for RISKY:
Killian 10-27 (#748882 Q2): author-published training code is enough even if not re-run and not bit-identical; Healey
11-04: intermediates must be reproducible and fully provenanced.

## 1. Where each asset is read (code path → layer)

| # | asset (dataset / file) | read by | layer | verdict | clean variant |
|---|---|---|---|---|---|
| 1 | `sanpier/casmi-spectrum-model-v1` (kit + `final_model.pt`) | `neural_scores.py` via `score_final_lists()` (cell 10) | L1 neural fusion, 0.5·z(v1) | ELIGIBLE (Apache-2.0 kit, train.parquet only) | kept |
| 2 | kernel `popwenman/casmi26-scorer-train-v80` (`final_model.pt`) | `_swap_to_ours()` cell 10; VT neural 0.15 | L1 fusion 0.5·z(v80); VT | ELIGIBLE (the kernel is the build code) | kept |
| 3 | v4g bundle → `casmi26-v4b-models` (casmi code, `fpnet_0`, `fe_A/B/D`, `ranker_v4b.pkl`, `fe_v4/res/*`) | frozen cells 26, 36–39 (`v1engine.V1FE`, `RK` boosters); P5 rerun | Engine 1 (main list) | RISKY (Özer MIT `casmi26-training-code`: not bit-exact, 2 seeds unrecorded, scripts edited after runs; `fe_D` = DreaMS fine-tune, SSL ckpt names NIST20+MoNA as a probing set, host answer pending) | **re-sourced** from `ahmedberatozer/casmi26-v4b-models` (same files, MANIFEST hash-checked) |
| 4 | v4g → `casmi26-fpnet-full1/fpnet_full1.pt` | frozen cell 37 `_FULL` glob → Engine-1 FP bank | Engine 1 fingerprint | RISKY→treated INELIGIBLE: named ineligible by Killian 10-27 (#745072) although Özer's package has `06_train_fpnet.py` | **dropped**: not attached, the frozen code's own fallback loads v4b `fpnet_0.pt` |
| 5 | v4g → `casmi26-v3-models` (FPNet A+B `fpnet_0/1.pt`, `ranker_0.pkl`, casmi code) | frozen cell 34 PubChem channel (`pc_runner.py`); UNIQ FP fallback (cell 23); VT | PubChem channel, UNIQ | RISKY (same Özer package; same status as #3) | re-sourced from `ahmedberatozer/casmi26-v3-models` |
| 6 | v4g → `casmi26-v2-pool` (710,701 pool, `pool_fp`, `fp_bits`, frag tables, `train_structs`) | frozen cell 36; UNIQ; NPX/E180X `pool_meta`; VT | Engine 1 pool, PubChem window, NPX/E180X | RISKY (Özer package builds it; train + COCONUT + LOTUS = permitted) | re-sourced from `ahmedberatozer/casmi26-v2-pool` |
| 7 | v4g → `casmi26-ranker-features/rank_train.npz` (prvsiyan) | Engine 2 `casmi_engine.fit_pv_rankers()` → 8 HistGBMs (priors 0.30/0.60 × 4 seeds), blend weight **0.88** | Engine 2 only | **INELIGIBLE-NO-CODE** (ruled #745072 10-27; prvsiyan's 10-31 builder is partial, inputs/paths gone) | **dropped with Engine 2** |
| 8 | v4g → `casmi26-simulated-ranker-rows/sim_rank_rows_nofp.npz` (megayak, CC0) | Engine 2 `fit_rankers()` → 4 GBMs, blend 0.12 | Engine 2 only | INELIGIBLE-NO-CODE (no generation code, #753662) | dropped with Engine 2 |
| 9 | v4g → `casmi26-fp-models-v2/fp_*.pt` (prvsiyan, 6,930 bits) | Engine 2 `pv_fp.load_fp_models` (zlog features for the pv ranker) | Engine 2 only | RISKY (training scripts released 10-31, partial) | dropped with Engine 2 |
| 10 | v4g → `coconut-casmi26-candidates` (prvsiyan `coco_fp.npy`, `fp_bits.npy`), `casmi-chebi-lmsd-structures` (sergiomalv), `casmi26-pubchemlite-cc0-candidate-fingerprints` (franciscoangulo) | Engine 2 `build_pool` | Engine 2 candidates | RISKY (permitted sources; no verified build scripts) | dropped with Engine 2 |
| 11 | v4g → `hengck23-dreams-enveda-casmi26` (`dreams_np_mass/smiles.npy`) | frozen cell 48 vacant-slot filling | tail fill only | INELIGIBLE-NO-CODE | dropped (file not mounted → fill step skips) |
| 12 | v4g → `casmi26-iceberg`/`-glacier`, `casmi26-spec2mol*`, `rdkit-wheels`, top-level flat files | ICE/GL via the separate Özer datasets; spec2mol not read | — | — | bundle **removed** from metadata |
| 13 | `ahmedberatozer/casmi26-iceberg`, `-glacier` (ms-pred MassSpecGym checkpoints + Özer wrappers, bundled rdkit 2025.3.6 wheel) | frozen cells 41–45 (ICE fallback / GLACIER same-formula re-order); last cell 30 (ICE+GL ranks 2–25) | final re-order | RISKY (licence only: checkpoints allowed; wrapper code has no licence) | kept (our MIT shims in `kaggle_pkg/fwd_models` are the (b) swap if needed) |
| 14 | `dmitriigluzdov/casmi26-fold-safe-fpnet` (`fpnet_fold0.pt`) | PubChem channel (`z_AB + 0.5 z_fold0`), UNIQ fallback, VT | PubChem channel, UNIQ | ELIGIBLE (Apache scripts `train_fpnet.py`, `make_split.py`; train only; Özer arch) | kept |
| 15 | `dmitriigluzdov/casmi26-pubchem-popularity-prior` (`pc_*` tier = Özer PubChem tier copy, `pc_lsid/lpmid/src_mask/np/lotus_refs/lsynonyms`, delta/growth supplements, `pool_lsid/lpmid`, `pool_popularity.csv`) | PubChem channel (frozen 34), pool re-rank (39), Variant-M doc prior (cell 15) | PubChem channel + doc prior | RISKY (`build_pop.py`, `build_sources.py`, `build_annot.py`, `build_delta.py` public; tier from Özer package; PubChem/LOTUS/NPAtlas permitted) | kept |
| 16 | `dmitriigluzdov/casmi26-natural-product-knowledge-table` → `natural_products.parquet`, `lotus_structure_genus` | NPX (24), NPF (25), E180X (26), frozen NP flags; genus only in VT | NP layers | ELIGIBLE (`build_np.py`; LOTUS CC BY, NPAtlas CC BY-NC allowed) | kept |
| 17 | same dataset → `external_reference_spectra/` (751 MassBank/MoNA/GNPS spectra) | frozen cell 36 `_build_external_reference_cache` → Engine-1 library | Engine 1 library | RISKY (only DOWNLOADS.csv / SOURCE_MANIFESTS.json; no generation script; #753900 asked for it) | **dropped**: frozen code's fallback "external reference spectra disabled" |
| 18 | `dmitriigluzdov/casmi26-natural-product-panel-benchmark` | frozen display cells; V43 receipt mount check | none in ranking | ELIGIBLE (replay / `build_folds.py`) | kept (receipt needs it mounted) |
| 19 | `taeyangg4/casmi26-extlib-gnps-full` (198,581 spectra) | ext-lib overlay Source A (cell 18) | L7 rank-1 / rank-2 promotion | INELIGIBLE-NO-CODE (BUILD.json + SHA sums only) | **swapped** to our library |
| 20 | `samartalwar/casmi-2026-spectral-library-massbankharmonized` | overlay Source B | L7 | RISKY (prose recipe only, CC BY-NC-SA) | **swapped** (our build already has MassBank 2026.11) |
| 21 | `taeyangg4/casmi26-fr3to25-clean` (FRNet `fr_model.pt`) | cell 21 FR 3-25 | ranks 3–25 re-rank | RISKY→INELIGIBLE in practice (trainer shipped, shard builder private; negatives incl. KNApSAcK/NPASS) | **dropped** (`CLEAN_FR325=False`) |
| 22 | `ishankarnick/casmi26-vt0` (47.7 M derivatives) | cell 28 VT tier | VT insertion | INELIGIBLE-NO-CODE (no script; README only) | **dropped** (`CLEAN_VT=False`) |
| 23 | `ishankarnick/casmi26-vtlp` (`vt_lp_e1.npy`) | VT prior `W_LP 0.25` | VT | INELIGIBLE-NO-CODE | dropped |
| 24 | `bgunshui/casmi26-scorer-v2-model` | VT neural re-order 0.125 (excluded from base fusion by `_swap_to_ours`) | VT only | RISKY (kit recipe, licence unknown, training notebook removed) | dropped with VT |
| 25 | `ishankarnick/casmi-scorer-x1full` | VT neural re-order 0.375 | VT only | RISKY (kit + config, trained on author's Mac) | dropped with VT |
| 26 | `sanpier/catalogue-experiment-saner` | **never read** (no path reference in any cell) | — | RISKY (licence unknown) | removed from metadata |
| 27 | `ozertuu/quantum-sim-linalg-cache` | not attached to exp356; no reference | — | n/a | n/a |
| 28 | `metric/rdkit-2026-3-3-wheel` | frozen cell 2/26 | metric identity | ELIGIBLE | kept |
| 29 | RR8 learned isomer reranker (`_RR8_MODEL_Z`, weights embedded in cell 16) | only if `V8 in ('RR','BOTH')`; config is `'MASS'` | not executed | (no build code seen) | left off |
| 30 | train.parquet-only layers: consensus/RRF (Rozen), physical MetFrag-lite, mass prior + rule, N-1c + D-L1, APRIOR (LightGBM trained in the rerun), UNIQ, NPX/NPF/E180X (trained in the rerun on #16), NLC, P5 tail (Engine-1 rerun) | cells 9–27 | overlays | ELIGIBLE (code in notebook; permitted data) | kept |

### prvsiyan ranker features in detail
- Consumer: **Engine 2 only** (frozen cell 32, `eng_runner.py` → `casmi_engine.main`). `fit_pv_rankers(rank_train.npz)` fits
  8 `HistGradientBoostingClassifier`s at run time on prvsiyan's shipped rows (feature block `base` = pv.py library,
  analog-propagation, fp-model and fragment features); `fit_rankers(sim_rank_rows_nofp.npz)` fits 4 more on megayak's
  rows; the two are rank-blended 0.88 / 0.12. Engine 1 (`ranker_v4b`), the PubChem channel and all overlays never read it.
- Can Engine 2 run without it? Only as the megayak-only ranker (`w_pv=0`), which is also no-code data, so no.
- Retrain with Özer's MIT code? Not directly: `casmi/traindata.py` builds Engine-1 (fe_v4) rows, not Engine-2 `base`
  features. Rebuilding needs a simulation harness around `casmi_engine.compute_channels` + `BLOCKS` (class-1: own
  library spectra hidden; class-2: structure removed) on train queries, plus the fp-models and candidate tables.
- How it enters the final list: RRF fusion (α 0.6, K 3, frozen cell 45), ICE-union scoring, metric-identity fusion
  (cell 49), rank-2 insert of the Engine-2 leader (cell 53), and tail filling. With `ENG = {}` every one of these is a
  guarded no-op; two hard asserts (cells 48, 50) were relaxed.

## 2. Clean variant `kaggle_pkg/exp356_clean/` (kernel `homeshwarrao/casmi26-exp356-clean`, private)

All edits carry `# CLEAN:` (42 lines in the outer notebook, 8 inside the frozen pipeline; frozen SHA re-pinned
d1e757c2… → d81affe0…; cell indices unchanged so P5's `SKIP=(28,32,34)` still holds).

| fix | type | edit |
|---|---|---|
| Engine 2 off (#7–#10) | (a) drop | frozen cell 32 `CLEAN_ENGINE2 = False` guards the subprocess; cells 48/50 asserts accept empty `ENG` |
| v4g bundle → Özer originals (#3, #5, #6, #11, #12) | (b) swap | metadata: `ahmedberatozer/casmi26-v4b-models`, `-v3-models`, `-v2-pool`; frozen cell 54 `V43_DATASET_SOURCES` updated |
| fpnet-full1 (#4) | (a)/(b) | not attached → Engine-1 bank falls back to v4b `fpnet_0.pt` (existing code path) |
| knowledge-table external spectra (#17) | (a) drop | frozen cell 36 passes `None` instead of `TABLE` → built-in "disabled" fallback |
| ext-lib Source A+B (#19, #20) | (b) swap | cell 18: `CLEAN_EXTLIB='ours'` loads our NIST-free library (kernel output `homeshwarrao/casmi26-ext-library`, `extlib/ext_meta.parquet` + `ext_spec.npz`, 578,813 spectra / 64,753 ik14; MassBank 2026.11 + GNPS2 ALL_GNPS_NO_PROPOGATED; built by `scripts/data/build_ext_library.py`); stored sqrt intensities are squared so the overlay's own sqrt-cosine is unchanged; same TAU 0.80 / tier-2 0.72 / mass gate |
| FR 3-25 (#21) | (a) drop | cell 21 run section under `if CLEAN_FR325:` |
| VT tier (#22–#25) | (a) drop | cell 28 run section under `if CLEAN_VT:` |
| catalogue (#26) | (a) drop | metadata only |
| simulator RDKit 2025.3.6 cp313 wheel | (b) swap | was the bundle's `rdkit-wheels` folder; now `eveliaveldrine/rdkit-wheels` (software only). Version 1 of the clean kernel lacked it, and its P5 Engine-1 rerun failed at frozen cell 26 (Özer's iceberg ships cp312 only). The hidden rerun would have crashed the same way; fixed in version 2 |

### Smoke-run finding (version 3 crash, fixed in version 4)
- **Root cause = our Engine-2 drop, not the smoke subset.** With `BASE_ICE = False`, the ICEBERG/GLACIER input of the
  frozen pipeline (cell 41) is built only by the `ICE_UNION` step, guarded by `if ENG:` (same-formula groups over the
  main top-60 plus the Engine-2 top-40), and by PubChem lists of molecules with lib < 0.9. With `ENG = {}` no main-list
  groups were scored. The 12 visible molecules all have strong library matches, so ICE and GL got 0 molecules, and the
  N1 step raised `H1 GLACIER produced no scores`. That raise is re-thrown only when `not IS_RERUN`.
- **Hidden rerun:** it would **not** have crashed, because N1 degrades when `IS_RERUN`. It would, however, have silently
  lost the whole GLACIER/ICE same-formula re-order of the main lists. In the fork that re-order happens only inside the
  Engine-2 fusion (cell 45, `if ENG:`), and cells 49 and 52 also need Engine 2. Only PubChem lists would still have been
  scored. That is an extra loss on top of the −0.015 estimate (GLACIER was worth roughly +0.01 to +0.02 in the v4h/v4l
  lineage).
- **The as-is fork** does not hit this in smoke mode: its Engine 2 is on, so `ICE_UNION` feeds the main-list groups.
- **Fixes, all `# CLEAN:`:**
  - Frozen cell 41: when `ENG` is empty, add the main-list part of `ICE_UNION`.
  - Frozen cell 41: an empty H1 GLACIER result degrades to H1 behaviour in commit runs too, instead of raising.
  - Frozen cell 45: when `ENG` is empty, apply the same ICE-gate + GLACIER `rerank_multi` to the main list alone
    (`fuse2(main, [])`).
  - `COMMIT_MODE = 'smoke'`.
- **Second crash (smoke version 4), and this one also hits the hidden rerun.** Frozen cell 50 (`_e004_postflight`)
  indexes `eng[mid]` without a guard, outside the smoke-only block: in `'engine2': {mid: eng[mid] ...}` and in
  `engine2_nonempty`. With Engine 2 off this raises `KeyError`, which would have failed the scoring rerun of versions
  1–3. Both lines now use `eng.get(...)` (`# CLEAN:`, version 5).
- **Smoke version 5: COMPLETE.** The run produced a valid `submission.csv` (400 rows, unique ids, 1–25 candidates).
  Checked lines:
  - ICE input: 12 molecules, 646 candidates; ICE and GL status ok, 11 molecules scored.
  - Main-list ICE/GL re-order: 11 lists re-ordered.
  - Our ext library loaded 578,813 spectra (4 rank-1 promotions).
  - FR and VT report disabled.
  - The only Traceback left is upstream P5's smoke-only assertion: the rerun covers 12 molecules and the placeholder
    file has 400. It fails safe (parent file kept), is not caused by our edits, and the fork does the same in smoke mode.
  - Expected degradations: `fpnet_0 (A) FALLBACK`, external reference spectra disabled, and `BUNDLE FALLBACK
    candidates 1` (also in the fork).
- These fixes restore the forward-model re-order, so the §3 estimate (≈0.487) stands.

Kept as RISKY (cannot be fixed by a switch; see §4): Özer v4b/v3/v2-pool, PubChem popularity prior + tier, ICEBERG/GLACIER
wrappers.

## 3. Expected LB of the clean variant

Authors' public-LB ablations (≈125 molecules, one rank-2→1 move ≈ 0.004, SE of a difference ≈ 0.016):

| change | evidence | estimate |
|---|---|---:|
| VT tier off | +0.004 on 0.505, +0.008 on 0.492/0.485 lineages; exp356's kmax=1 + v80 third scorer step 0.509→0.511 | −0.005 (−0.004…−0.008) |
| FR 3-25 off | +0.001 (before P5), +0.001–0.002 after P5 | −0.002 |
| ext-lib A+B → ours | whole overlay is worth +0.007 (off 0.488 vs 0.495); ours has MassBank and 437 k GNPS2 spectra (MSnLib, MoNA, BMDMS-NP, …) but not GNPS MULTIPLEX-SYNTHESIS (98 % of gnps-full) | −0.002 (0…−0.007) |
| Engine 2 off | RRF fusion with Engine 2 +0.016 (0.382→0.398), rank-2 insert +0.002 (0.440→0.442), ChEBI/LMSD set part of +0.003; likely partly redundant with the neural fusion added later | −0.015 (−0.010…−0.022) |
| full1 → fpnet_0 | v4m (full1) 0.378 vs v4l 0.380 | 0 (±0.003) |
| external spectra off | frozen v15 (with PubChem supplements) 0.456 → 0.456 | 0 |
| DreaMS fill off | fills empty slots only | 0 |

**Expected ≈ 0.487 (plausible 0.475–0.495)** against 0.511 for exp356 — still well above our own 0.366. Engine 2 is
the only large loss. The commit run is a `COMMIT_MODE='fast'` placeholder run: it does not exercise the frozen
pipeline, so no score can be read from it.

## 4. Plan: what needs (c) retraining / regeneration (not done)

| item | what to build | effort (dev + Kaggle) | LB to recover |
|---|---|---|---|
| Engine 2 | (i) simulation harness → our own `rank_train`-style rows from train.parquet with `casmi_engine` BLOCKS; (ii) FP models: retrain prvsiyan's architecture with his 10-31 scripts on train, or rewire to our fpnet2 (bit set differs, needs code change); (iii) candidates: COCONUT/LOTUS from our `build_candidate_dbs.py`, add ChEBI + LIPID MAPS (+ PubChemLite) builders | 2–3 days dev; ~3–4 h CPU for sim rows + ~6 h T4 for FP models | ≈ +0.015 |
| VT tier | vt0: Özer `derive.py` (45 transforms) over the v2 pool, mass-sorted arrays (Kaggle CPU 4–8 h, 1 day dev); vtlp: LOO GBM+MLP prior (1 day dev, 2–4 h); x1full / scorer-v2: sanpier kit + published configs (≈4–6 h T4 each; x1full's 210 epochs ≈ 10–12 h) — or drop them and use v1 + v80 (eligible) in the VT neural re-order | 3 days dev, ~20–30 h Kaggle | ≈ +0.005 |
| FR 3-25 | our own training shards (candidate groups from train + our COCONUT/LOTUS/PubChem, no KNApSAcK/NPASS) + taeyangg4's trainer | 1 day dev, 3–5 h T4 | ≈ +0.002 |
| external reference spectra | regenerate from our ext-library build (structures in train, not near-duplicates) | 0.5 day | ≈ 0 |
| fpnet-full1 | rerun Özer `06_train_fpnet.py` (all folds) | 0.5 day, ~6–10 h T4 | ≈ 0 |
| Özer v4b / v3 / v2-pool / PubChem tier (RISKY-kept) | only if the host demands own retraining: Özer's MIT package end to end (FPNets, fe_A/B/D incl. DreaMS fine-tune, LambdaRank, pool, tier) | 4–6 days, 30–50 h GPU | 0 (eligibility only) |
| PubChem popularity arrays (RISKY-kept) | rerun Gluzdov's `build_pop/sources/annot/delta.py` from NCBI FTP, document download dates | 1 day, Kaggle CPU with internet | 0 |

Order: Engine-2 rebuild first (only big item), then VT, then FR. Before a prize selection, ask the host to confirm the
Özer package status (not bit-exact) and the `fe_D` DreaMS probing-set question.
