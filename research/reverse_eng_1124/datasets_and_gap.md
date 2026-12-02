# Datasets behind the 2026-11-24 public notebooks, and what we lack (2026-11-24)

Notebooks in `research/public_nb/2026-11-24/`:

| notebook | author | stated score | what it adds |
|---|---|---|---|
| `casmi26-vt509-repro` | xinghe0124 | 0.509 (a repro of ishankarnick's "LB 0.509, 47.7M Virtual Natural Products") | 0.505 stack (kozykappa NPX + E180X on the 0.500 APRIOR stack) plus the virtual NP tier cell |
| `casmi26-beyond-the-database-virtual-np-tier` | mizeroluckygall | (same stack, rewritten text) | same as vt509 |
| `casmi26-fused-titan-514-keep1off` | dalezhong (fork of rajrajak99 "apex v2335") | title says 0.514, not verified | vt509 stack + nakhun extlib2 (Source C), cross-adduct overlay at TAU 0.78, LOTUS backfill |
| `casmi26-gold-baseline-analog-ranker` | ozertuu | "target 0.515+", not verified | same as fused-titan + NPX lambda 0.38 + LOTUS backfill |

All four run the same base: the **frozen 0.465 pipeline** (Gluzdov "Data Behind Spectra to Structures", built on canqiang
E006 and Özer v4n/v4m, embedded base64 as `FROZEN_B64`, 59 cells; decoded copy in the scratchpad `decode/frozen0465.py`),
then a chain of guarded overlays: neural fusion (v1 + v80 scorers) → leader-safe merge → mass prior → test network N-1c
+ D-L1 → external-library rank-1 overlay → P5 tail → FR 3-25 → APRIOR → UNIQ → NPX → E180X → virtual NP tier.

Method: `kaggle datasets metadata` + `kaggle datasets files` for every dataset (raw output in the scratchpad
`ds_meta/<owner>_<slug>/`), small README/config/log files (< 12 KB each) in `ds_meta/small/`, `kaggle kernels pull`
of popwenman/casmi26-scorer-train-v80 in `kernel_v80/`, `kaggle kernels list --user` for each owner to look for build
notebooks. No dataset payload was downloaded.

Rules used for the risk column (from `research/compliance_audit.md` and `research/public_notebooks_findings.md`):
NIST, METLIN and SIRIUS/CSI:FingerID data and anything derived from them are banned; CC BY-NC is allowed (#750330);
GNPS-NIST14-MATCHES, MassSpecGym, DreaMS, ChEBI/LIPID MAPS, PubChem, COCONUT, Enveda-180 Zenodo are allowed (#748270);
for prize eligibility every intermediate needs its generating code (#745072 ruled `prvsiyan/casmi26-ranker-features`
ineligible "without the original training code"; #751373, #753662). Risk: **L** = code public and inputs allowed,
**M** = reproducible from a public recipe but not by a published script, or licence unclear, **H** = no build code or
an ineligibility precedent.

---

## 1. Inventory

### 1.1 Summary table

| # | dataset | licence (Kaggle field) | files / size | contains | build code public? | used by these notebooks for | risk |
|---|---|---|---|---|---|---|---|
| 1 | samartalwar/casmi-2026-spectral-library-massbankharmonized | CC BY-NC-SA 4.0 | 3 / 0.05 GB | spectral library: 139,744 MassBank spectra, 20,204 structures, Morgan-1024 + MACCS; per-record licence column; `is_casmi_subset` flag (648 old CASMI spectra) | **no**: 6-step prose recipe only (clone MassBank-data, parse, RDKit, drop ND) | external-library overlay, Source B (rows with `is_casmi_subset` dropped) | M |
| 2 | sanpier/casmi-spectrum-model-v1 | Apache-2.0 | 21 / 0.06 GB | **model weights** (spectrum–structure scorer v1, 16 epochs) + the full training kit (`prepare.py`, `train.py`, `model.py`, `features.py`, `inference.py`, `config.json`, data audit, split manifest, `molecules.parquet`) | **yes** (kit in the dataset; trained on train.parquet only, `external_paths: []`) | neural scorer #1 in the 50/50 ensemble; kit used to train v80/v2/x1full | L |
| 3 | taeyangg4/casmi26-extlib-gnps-full | CC BY-NC-SA 4.0 | 5 / 0.21 GB | spectral library: 198,581 spectra of 147,414 structures as float32 [N,128] arrays + meta with `source_library`, `source_id`, licence; 194,652 rows GNPS MULTIPLEX-SYNTHESIS-LIBRARY-ALL; 117 rows GNPS-NIST14-MATCHES | **no** (BUILD.json counts and SHA256SUMS only; author's notebooks are inference only) | external-library overlay, Source A | H (no code). NIST: the 117 GNPS-NIST14-MATCHES rows are allowed by #748270, and the notebooks drop `source_library` rows that mention NIST anyway |
| 4 | dmitriigluzdov/casmi26-fold-safe-fpnet | Other (checkpoints: competition terms; scripts Apache-2.0) | 57 / 1.07 GB | **model weights**: 5 FPNet checkpoints (10,226-bit output), each trained without one identity-disjoint fold and without the 250 NP panel; histories, audits, `fp_bits.npy` | **yes**: `train_fpnet.py`, `train_fivefold.py`, `make_split.py`, eval scripts; architecture = Özer `casmi.fpnet` (MIT) | `fpnet_fold0.pt` in UNIQ 1.1 (FPNet margin fallback), PubChem channel of the frozen pipeline, the VT tier's fingerprint score | L–M (depends on Özer's `fp_bits` from casmi26-v2-pool) |
| 5 | taeyangg4/casmi26-fr3to25-clean | CC BY-NC-SA 4.0 | 10 / 3 MB | **model weights**: FRNet fragment re-ranker (5-layer GINE over 1-/2-cut fragment annotations + 2-layer peak transformer, 767,942 params, val group MRR 0.889); `fr_train_clean_v1.py`; agentili's `model.py`/`fragfeat.py` | **partly**: the trainer is included, but it reads pre-built `train_*.npz` shards (listed by SHA-256) whose builder is private; negatives come from a private `structdb_v1` that includes KNApSAcK, NPASS, CMAUP, CMNPD | FR 3-25 layer | M–H (no shard builder; KNApSAcK/NPASS have no clear open licence) |
| 6 | dmitriigluzdov/casmi26-natural-product-knowledge-table | Other (LOTUS CC BY 4.0, NPAtlas CC BY-NC 4.0, PubChem counts) | 106 / 0.14 GB | **candidate / prior tables**: `natural_products.parquet` (153,964 LOTUS + NPAtlas NPs with class, organisms, reference counts, scorer keys), `lotus_structure_genus`, descriptors, `external_reference_spectra/` (1,384 public spectra not near-duplicates of train), sugar/acyl-loss tables | **yes**: `build_np.py`, `sugarloss_units.py`, method JSONs | NPX training (NPs vs enveda-180), E180X NP registry, frozen pipeline NP membership and its 751 external spectra (`external_delta.parquet`) | L–M |
| 7 | dmitriigluzdov/casmi26-natural-product-panel-benchmark | Other (competition terms; helper Apache-2.0) | 61 / 0.23 GB | **validation tables**: 250 enveda-np-examples with the public pipeline's candidate lists and scores (1.94 M PubChem candidates), cached FPNet logits, identity-disjoint folds of the whole train file | **yes**: replay/eval scripts, `build_folds.py` | frozen pipeline reads `panel.parquet` (EDA/diagnostics); threshold choice offline. Not needed for a submission | L |
| 8 | dmitriigluzdov/casmi26-pubchem-popularity-prior | Other (PubChem NLM terms; LOTUS CC0; NPAtlas CC BY-NC) | 129 / **80.4 GB** | **candidate tier + prior**: PubChem tier of 105.9 M mass-sorted structures (`casmi26-pubchem-tier/pc_*.npy`, a byte copy of ahmedberatozer/casmi26-pubchem-tier), per-structure documentation arrays (`pc_lsid`, `pc_lpmid`, patents, MeSH, synonyms, depositor `src_mask`, `pc_np`, `pc_lotus_refs`), structural fingerprints for the tier, `pool_popularity.csv` for the 711 k pool, growth/delta supplements | **partly**: `scripts/build_pop.py`, `build_sources.py`, `download_sources.py`, `build_annot.py`, `build_delta.py`; the tier itself is Özer's, whose selection code we have not found | PubChem channel `S = z(fp) + 0.15·pop` + bonuses; `pool_popularity.csv` in the Variant M DocPrior on ranks 2–25 | M |
| 9 | dmitriigluzdov/casmi26-attributed-v4g-reproduction-assets | CC BY-NC-SA 4.0 (each folder keeps its source licence) | 237 / **20.1 GB** | bundle of byte copies: Özer `casmi26-v4b-models` (66 files: FPNet pair, LightGBM rankers, feature nets incl. DreaMS-derived `fe_D.pt`), `casmi26-v3-models`, `casmi26-v2-pool` (710,701 train + COCONUT structures with FPs and fragment masses), `casmi26-fpnet-full1`, ICEBERG + GLACIER (ms-pred, MassSpecGym checkpoints) runners; prvsiyan `casmi26-fp-models-v2`, **`casmi26-ranker-features`**, COCONUT and ChEBI/LIPID MAPS candidates; megayak simulated ranker rows; hengck23 DreaMS resource (6.9 GB); sergiomalv ChEBI/LMSD; franciscoangulo PubChemLite CC0 fingerprints (385,760); Gluzdov's own `casmi26-spec2mol` (+ TRAINING.md); RDKit wheels | mixed: ms-pred source and Özer's `casmi` package (MIT, incl. `traindata.py`) are included; Gluzdov's spec2mol has training code; **prvsiyan's ranker features have no training code (#745072 ruled them ineligible)**; Özer's rankers/feature nets depend on notebooks we have not verified | the whole frozen 0.465 pipeline (both engines, PubChem channel, GLACIER/ICEBERG re-order), UNIQ, NPX, E180X (`pool_meta.parquet`), VT tier (pool + derive transforms) | **H** for a prize (contains a ruled-ineligible asset and several "Other" models of unclear build code) |
| 10 | bgunshui/casmi26-scorer-v2-model | unknown | 4 / 0.01 GB | **model weights**: sanpier kit, 80-epoch schedule (best epoch 52), full refit; diag MRR@25 0.660 vs kit 0.484 | recipe only; its training notebook `bgunshui/casmi26-scorer-train-public` was removed. Reproducible with the sanpier kit + its `config_used.json` | VT tier re-score (weight 0.125); earlier the "0.480 neural ensemble" | M (licence unknown, code removed) |
| 11 | ishankarnick/casmi-scorer-x1full | CC BY-NC-SA 4.0 | 4 / 0.01 GB | **model weights**: sanpier kit, 210 epochs on all identities (trained on the author's Mac), config + loss curve | recipe only (kit + `config_used.json`) | VT tier re-score (weight 0.375) | M |
| 12 | ishankarnick/casmi26-vt0 | CC BY-NC-SA 4.0 | 7 / 4.5 GB | **candidate tier**: 47.7 M one-step derivatives of the 710,701-structure pool via the 45 transforms of Özer's `derive.py`; mass-sorted SMILES + offsets, `vt_npar` (parent count), `vt_pc` (also in PubChem), `vt_tfmask` (which transforms) | **no** script; README says "built from the pool only, no NIST" | virtual NP tier cell (last layer, +0.001…0.008 per the author's table) | M–H |
| 13 | ishankarnick/casmi26-vtlp | CC BY-NC-SA 4.0 | 3 / 0.29 GB | **prior**: one logit per vt0 row, "how likely this derivative is a reported structure"; GBM + 3 MLP seeds, trained leave-one-out on the pool | **no** | VT tier prior (`W_LP` 0.25, `vt_lp_e1.npy`) | H |
| 14 | sanpier/catalogue-experiment-saner | unknown | 47 / 0.03 GB | experiment outputs: combiner pkls (29-feature learned combiner), per-query results, replay checkpoints, `learned.py`, `ranking.py` | partial (2 of 12 helper modules) | attached only; vt509's credits say "this run does not read it" (no file reference found) | M (unused; licence unknown) |
| 15 | popwenman/casmi26-scorer-train-v80 (kernel) | Kaggle default Apache-2.0 | 3.2 KB script | training script for the v80 scorer (see §1.3) | **yes** (this is the build code) | neural scorer #2 (v80) via kernel output | L |
| 16 | godgod3/casmi26-scorer-train-v80-1 | unknown | 33 / 0.09 GB | byte copy of the v80 kernel output (`final_model.pt`, best/last validation checkpoints, histories, validation predictions) + the staged kit | via #15 | v80 scorer in fused-titan (instead of the kernel source) | L–M (licence field unknown; rebuild by rerunning #15) |
| 17 | takumuhata/casmi26-extlib | CC0 | 6 / 0.26 GB | spectral library "GNPS + MassBank + MoNA merged", `coconut_index` | **no** (no description, no code; owner's public notebooks are inference forks) | none here: the lineage replaced it with #3 for provenance (log line still says "Loading Takumu Hata extlib") | H |
| 18 | nakhun/casmi26-extlib2 | Other | 7 / 0.13 GB | spectral library: 490,840 spectra / 62,782 structures (GNPS2 `ALL_GNPS_NO_PROPOGATED.mgf` 432 k, MassBank 2026.11 44 k, MSnLib 14 k), flat m/z + intensity arrays; offline eval on the 250 panel | **no** (`build_log.txt` and summary only; owner has no public notebooks) | Source C of the overlay in fused-titan and gold-baseline (`ENABLE_EXTLIB2`) | H (no code; ALL_GNPS includes GNPS-NIST14-MATCHES, filtering depends on whether `source_library` survives in its meta) |
| 19 | ahmedberatozer/casmi26-v3-models | Other (code MIT; weights from train + COCONUT) | 18 / 0.41 GB | engine code (`casmi` package: `fpnet.py`, `traindata.py`, `derive.py`, `engine.py`, …) + 2 FPNet checkpoints + LightGBM `ranker_0.pkl` | code yes; full training run notebooks not verified | UNIQ FPNet runner, VT tier (`derive.py` transforms); also inside #9 | M |
| 20 | qwertykeypadapple/casmi26-lotus-candidates | CC0 | 2 / 7 MB | candidate table: 149,983 LOTUS structures (ik14, formula, mass) | README with steps, no code | LOTUS 15 ppm backfill (fused-titan, gold-baseline) | M (we already rebuild it: `scripts/data/build_candidate_dbs.py lotus`) |
| 21 | ozertuu/quantum-sim-linalg-cache | CC0 field, NOTICE says Apache-2.0 | 21 / 0.63 GB | **unrelated**: Google Quantum AI VQCC circuit files (`dqi.kmb` 618 MB, `invsqrt.kmb`, `dfthcsos/`), created 2026-11-24 | n/a | attached to gold-baseline; fused-titan only rglobs `*linalg-cache*` and prints "mounted". No CASMI code reads it | flag: irrelevant, unexplained attachment with a licence mismatch; never adopt |

### 1.2 Risk flags

1. **Prize eligibility of a fork is poor.** Every one of these notebooks needs #9 (contains prvsiyan's ranker features,
   ruled ineligible in #745072) and at least one library without build code (#3, #17 or #18), plus #12/#13 (no build code).
   Forking them is fine for leaderboard rank, not for the prize.
2. **NIST.** No dataset is NIST-library data. Two contain GNPS-NIST14-MATCHES rows (#3: 117 rows, labelled; #18: unknown,
   inside ALL_GNPS). The host allowed that library (#748270), and the notebooks drop NIST-labelled rows on load. Our own
   `build_ext_library.py` drops anything mentioning NIST, which is the safe choice.
3. **No METLIN or SIRIUS/CSI:FingerID** appears in any file list, description or notebook.
4. **Licence mismatches.** #20 and the LOTUS parts of #6/#8 call LOTUS CC0 while the Zenodo record is CC BY 4.0; NPAtlas is
   CC BY-NC (allowed). #21 says CC0 on Kaggle and Apache-2.0 in its NOTICE. #10, #14, #16 have "unknown" licences.
5. **Removed build code.** #10's training notebook was deleted; it stays reproducible only because the sanpier kit and
   popwenman's kernel (#15) remain public.
6. **Private training inputs.** #5 publishes its trainer but not the shard builder; its negative pool includes KNApSAcK
   and NPASS (no open licence).
7. **Size.** #8 is 80 GB and #9 20 GB; the notebooks use a fraction (the PubChem tier arrays are 7.2 GB).

### 1.3 How the v80 scorer is trained (popwenman/casmi26-scorer-train-v80)

The kernel is a 52-line wrapper around Saner Turhaner's kit (#2). It copies the kit, patches `prepare.py` to accept the
`normalized_smiles` column, sets `epochs = 80` (kit default 16) and generous time budgets, and runs `prepare` + `train`.
Output: `final_model.pt` + `config_used.json` (+ `model.py`, `features.py`), which the notebooks auto-discover.

- **Data.** `train.parquet` only (`external_paths: []`): 2,539,608 rows → 2,430,327 spectra of 273,833 identities after
  dropping < 3 peaks and duplicate inputs. Identity = stereo-stripped, tautomer-canonical InChIKey14. 10 % of identities
  form a random (not scaffold-disjoint) validation set, used only for epoch selection.
- **Inputs.** Spectrum: top 96 peaks by intensity, each a 4-vector (m/z/1000, sqrt int, log int, neutral loss/1000) plus
  10-frequency sin/cos encodings of m/z and loss → 44-d token; a CLS token carries precursor m/z, collision energy,
  polarity (MLP) and an adduct embedding (10 adducts). Structure: Morgan radius 2, 2,048 bits, after stereo removal and
  tautomer canonicalisation.
- **Model** (`SpectrumCandidateModel`, ~3 M params): pre-norm transformer encoder, width 192, 6 heads, 3 layers. CLS → (a)
  a 192-d L2-normalised spectrum embedding, (b) a 2,048-bit fingerprint head. Molecule tower: MLP 2048 → 512 → 192, L2-norm.
- **Labels and loss.** Positive = the spectrum's own structure. Retrieval cross-entropy (temperature 0.1) over in-batch
  positives plus 16 hard negatives per query sampled from a 128-structure pool (same formula first, then nearest mass;
  training identities only; duplicate candidates masked) + 0.5 × class-weighted BCE on the fingerprint head
  (pos_weight clipped to 1–20).
- **Score at inference.** `cos(spec, mol) / 0.1 + 2.0 · (fp · p̂) / 2048`.
- **Schedule.** Batch 96, 500 steps per epoch, AdamW lr 2e-4, wd 0.01, AMP, patience 4 on the validation diagnostic
  (MRR@25 among 256 candidates), then a full-data refit for the best number of epochs. bgunshui's identical v2 run
  stopped at epoch 56 (best 52), diagnostic MRR 0.660 against 0.484 for the 16-epoch kit model.
- **How it is used.** Per-molecule z-score ensemble 0.5·z(v1) + 0.5·z(v80), fused into the pipeline order by
  `1/(3+b) + w/(3+n)` with w = 0.25 at rank 1 and 0.75 on ranks 2–25. bgunshui: replacing v1 with the long model alone
  scored 0.460, the ensemble 0.480; second-model weight 0.3/0.4/0.6 all gave 0.474.

---

## 2. Gap analysis: what the public stack has that we do not

Our stack (v12, `kaggle_pkg/kernel/casmi26-baseline.py`): own library from train; candidates train + COCONUT + LOTUS
(rebuilt) + our PubChem full table; PeakFormer FP models (fpnet2, Morgan-2048); first-stage LambdaRank; stage 2 on the
top 300 with fragment, analog, ICEBERG/GLACIER (MassSpecGym) and PubChem-popularity features (`build_pubchem_pop.py`);
gen_tier2 class-3 insertion; `dup_lib` rule. Present but off or unwired: `ext_lib.py` (our own MassBank + GNPS2 build,
`EXT_LIB = False`), `network.py` (N-1c clone, not called from `run_pipeline.py`), `dedup_study.py` (tautomer-key dedup,
study only).

Ordered by expected value (public-board deltas are the authors' own, ~125 public molecules, 1 rank-2→1 move ≈ 0.004).

| # | capability we lack | public asset / where | public LB evidence | adopt directly? | what to build |
|---|---|---|---|---|---|
| G1 | **Leader-safe fusion**: rank 1 kept from the pipeline (neural w 0.25), ranks 2–25 re-sorted (w 0.75); library match ≥ 0.9 locks rank 1; every later layer keeps rank 1 (or 1–2) | code only (Rozen `consensus.py`, alexchilton) | w_top 0.5 → 0.448, 1.0 → 0.359 vs 0.472; APRIOR allowed to move rank 1: 0.459 vs 0.498 | n/a (no data) | Rewrite our final merge: first-stage order for rank 1, stage-2 order for 2–25, plus a lock when lib_max ≥ 0.9. Our stage 2 moves rank 1 freely: still the most likely main gap |
| G2 | **Joint spectrum–structure contrastive scorer** (2 models, z-ensembled) | #2 kit + weights, #15 v80, #10, #11 | 0.479 → 0.480 (ensemble); fusion itself 0.465 → 0.466 → 0.472 with w_mid | **#2 yes** (Apache-2.0, code public, train-only). #10/#11/#16 weights: not needed | Run the kit ourselves on Kaggle GPU (16 and 80 epochs, ~2–6 h T4 each) = fully eligible. Add as a stage-2 feature and as the ranks 2–25 fusion term. Our `fp_model3.py` retrieval loss is the nearest thing we have, but it scores fingerprints, not a learned joint embedding |
| G3 | **External-library overlay with tier-2 hedge and cross-adduct neutral mass** (cos ≥ 0.80, ≥ 4 peaks → rank 1; 0.72–0.80 → rank 2; skip if own lib ≥ 0.9; NIST rows dropped) | #3, #1, #18; #17 legacy | overlay off 0.488 vs on 0.495; TAU 0.85 → 0.80: +0.006 | **no** (#3, #17, #18 have no build code; #1 prose only) | We already have `ext_lib.py` + `scripts/data/build_ext_library.py` (MassBank + GNPS2 ALL_GNPS_NO_PROPOGATED, NIST-free). Add: tier-2 hedge, neutral-mass cross-adduct matching, MSnLib MGFs (public, as in #18), and switch it on. Check whether GNPS MULTIPLEX-SYNTHESIS-LIBRARY (98 % of #3) is in our build |
| G4 | **APRIOR**: per-adduct LightGBM (Morgan counts + 22 acid/base SMARTS + 11 descriptors) trained on enveda-180 in the notebook; ranks 2–25 re-sorted by `-1.5 ln(rank) + 0.5·ll(adduct pattern)` | code only (goodpjw2008) | +0.003 (0.495 → 0.498) | n/a | Implement; train on train.parquet enveda-180 only. Eligible |
| G5 | **UNIQ**: one structure per test molecule across the test set (owner by best reference cosine, FPNet fallback) | code + #4 fold0 | 0.495 alone, part of 0.498 | n/a (we can use our own FP model as fallback) | Implement on our final lists |
| G6 | **NPX** natural-product-likeness classifier (LOTUS/NPAtlas vs enveda-180, ranks 2–25, rank 1 only if p_np < 0.02) and **E180X** (sink enveda-180 synthetic non-NPs) | #6 `natural_products.parquet`, #9 `pool_meta` | 0.500 → 0.505 (kozykappa, NPX + E180X) | #6 maybe (build_np.py public, NPAtlas CC BY-NC) | Train NPX on our rebuilt LOTUS + COCONUT vs enveda-180 structures; E180X needs only train + our NP tables |
| G7 | **Test-set network** N-1c + D-L1 (train consensus anchors, edit-mass edge weights, 2 steps, leader kept) | code only | 0.487 → 0.494 → 0.495 | n/a | Wire `network.py` into `run_pipeline.py`; add D-L1 (A)–(C) |
| G8 | **timsTOF mass prior + mass rank-1 rule** (centre −1.5 ppm, free 3 ppm, full penalty at 8 ppm on ranks 2–25; rank-1 swap if leader > 5 ppm off and rank 2/3 within 3 ppm, lib < 0.9) and dual-mode mass sync | code only (Rozen v8) | part of 0.481 → 0.484 line | n/a | We have `abs_ppm` / `ppm_cal` as stage-2 features; add the explicit rule after G1 |
| G9 | **PubChem channel with a fixed documentation prior**: 105.9 M tier, precomputed FPs, `S = z(fp) + 0.15·pop` + NP / depositor / synonym / LOTUS-ref bonuses, top-200 best-documented always shortlisted, gated merge (lib < 0.9) | #8, #9 PubChem tier | panel 0.512 → 0.951; LB +0.010 (Gluzdov) | **no** for the tier (Özer selection code not found); #8 build scripts are public but 80 GB | We have our own PubChem full + `pubchem_pop` (n_sid, n_pmid, n_patent). Missing: depositor-group mask, synonyms, NP/LOTUS-ref bonuses, and a fixed-weight prior applied before the FP prefilter (ours is only a stage-2 feature after the 4,000-candidate cut). Extend `build_pubchem_pop.py` (CID-Synonym, SID-source files are public NCBI FTP) |
| G10 | **FR 3-25 learned fragment GNN re-ranker** on ranks 3–25 (`-rank + 3·z`) | #5 | 0.487 → 0.488; after P5: +0.001–0.002 | **no** (training shards private; KNApSAcK/NPASS negatives) | Train FRNet (agentili architecture + #5's trainer as reference) on our own candidate groups from train + COCONUT + LOTUS + PubChem; or add it as a stage-2 feature. Low value per LB |
| G11 | **Virtual NP tier**: 47.7 M one-step derivatives of the whole pool + learned "is it real" prior, scored by fold-safe FPNet + 2 kit scorers, inserted only with margin (c1 1.5 at rank 1, c 1.0, ≤ 10 per molecule, band 3–8) | #12, #13, #11, #10, #4 | +0.001 to +0.008 depending on base (0.505 → 0.509) | **no** (#12/#13 no build code) | We generate on the fly from analog seeds (gen_tier2). A pool-wide tier is buildable from Özer's MIT `derive.py` (45 transforms) over our own pool on Kaggle CPU; the prior needs our own LOO model. Low priority: 1–2 molecules |
| G12 | **P5 tail**: Engine-1 rerun with "transformable-first" analog parents, new candidates only into ranks 3–25 | code only | +0.002 | n/a | Our gen tier covers part of this; low priority |
| G13 | **Second engine / extra candidate sources**: ChEBI + LIPID MAPS, PubChemLite (385,760), COCONUT FP 6,930-bit models, analogue propagation | #9 folders (sergiomalv CC BY 4.0, franciscoangulo CC0, prvsiyan CC BY-NC-SA) | no isolated number; second engine + its rank-2 insert are part of the frozen 0.465 base | sergiomalv/franciscoangulo copies: maybe (no build scripts verified); prvsiyan: **no** (#745072) | Add ChEBI, LIPID MAPS and PubChemLite to `build_candidate_dbs.py` from their official downloads |
| G14 | **Metric-exact dedup** (stereo strip → tautomer canonical → InChIKey14) with backfill | code only | ~8 % of molecules had a tautomer copy of the truth | n/a | Move `dedup_study.py` logic into the final writer |
| G15 | **Validation set like the test** (250 enveda-np-examples panel; identity-disjoint folds) | #7, #4 | authors tuned thresholds on it | #7 yes for offline use only (not needed in the submission) | We already have np_ex in our holdout; #7's cached candidate tables would let us replay public rules quickly |

### 2.1 What we already match or exceed

- Forward models: our ICEBERG + GLACIER stage-2 features with [M+NH4]+ / [M-H2O+H]+ proxies equal the public N1 path.
- Candidate pool: train + COCONUT + LOTUS + PubChem, all rebuilt by our own scripts (eligible); the public pool is 710,701
  structures + a 105.9 M PubChem tier.
- Popularity counts: our own NCBI-FTP build (n_sid, n_pmid, n_patent), eligible.
- Fingerprint model: our own PeakFormer (fpnet2). The public FPNet is a different model (10,226 bits, Özer); its fold-safe
  version (#4) ranks 68 % top-1 on unseen identities and 33 % on unseen natural products. An earlier lineage author
  (write-up embedded in vt509, cell 5) reports that 7 self-trained FPNet swaps all lost 0.013–0.038 on the board
  despite +26.5 % offline Tanimoto, so swapping the fingerprint model is not where the gap is.

### 2.2 Recommended order (prize-eligible path, everything rebuilt by our code)

1. G1 leader-safe merge + G14 dedup (no new data; tests the main hypothesis for our 0.366 vs 0.48–0.51 gap).
2. G3 external-library overlay on (our NIST-free build) with the tier-2 hedge.
3. G2 train the sanpier kit ourselves (16 + 80 epochs) and fuse at w 0.25 / 0.75.
4. G4 APRIOR, G5 UNIQ, G6 NPX/E180X, G7 network wiring, G8 mass rule: each small, all trainable from train.parquet and
   our own NP tables.
5. G9 PubChem prior extensions; G13 ChEBI/LMSD/PubChemLite; G10–G12 last.

Assets that may be adopted as files (licence and build code allow it): #2 sanpier kit and weights (Apache-2.0),
#15 v80 kernel (rerun it ourselves rather than copy #16), #4 fold-safe FPNet (scripts public; competition terms),
#6 NP knowledge table (build_np.py), #7 panel (offline only). Everything else should be rebuilt or left out.
