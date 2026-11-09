# Public State of the Art: Enveda CASMI 2026, reverse-engineered

Snapshot 2026-11-07. Public LB top 0.537 (0.513 on 10-27, 0.516 on 10-29). Best public notebooks show 0.481-0.482. Public split is about 31% of roughly 400 molecules, so about 125-132 molecules. One molecule moving from rank 2 to rank 1 is worth about 0.004, a full hit about 0.008, and rerun noise is up to about 0.006. Sources are in `research/raw/notebooks/*.txt` (about 50 notebooks), `research/raw/datasets_meta/` (licences and file lists for 30 datasets), `research/raw/dsfiles/` (sanpier kit, Özer `casmi` code, bgunshui v5 config, LOTUS README) and `research/raw/kernels_by_score.txt`.

Lineage (each step's displayed public LB):
prvsiyan analog-propagation (0.254 → 0.345) → Özer v2 engine (0.348) → v3 PubChem channel (0.353) → v4f ICEBERG (0.369) → v4h GLACIER (0.378) → v4n full1 FPNet (0.382) → seyitkaangunes two-engine fusion (0.398) → popularity prior (0.400/0.418) → b416 PubChem promotion (0.425) → rel>250 promotion (0.433) → flexonafft v80 metric-identity fusion (0.436) → samanyu ICE-where-GL-blind (0.438) → canqiang E006 (0.440) → Özer v7c fraggap (0.441) → E2 rank-2 insert (0.443) → rel>150 (0.451) → N1A GLACIER proxies (0.452) → PubChemLite in E2 (0.454) → POP_LAM 0.15 (0.456) → N1 challenger (0.462/0.464) → sanpier candidate-specific promotion (0.465, the "frozen 0.465 pipeline") → sanpier neural RRF 0.25 (0.466) → romanrozen V2 leader-safe (0.468) → w_mid 0.75 / Tamrazov fragment check (0.472) → busyaprime m1 (0.477) → baidalinadilzhan MIDX doc prior + dedup (0.479) → bgunshui dual-neural ensemble (0.480) → zz3t3rn41 Gold Apex V22 (NP_W 0.12, gate 0.78, LOTUS backfill) → romanrozen v9 / popwenman / alexchilton mass prior (0.481-0.482).

---

## 1. End-to-end architecture of the best public pipeline (Gold Apex V22 + mass prior)

The notebook embeds the frozen 0.465 notebook as base64 with a SHA-256 pin and runs it in a subprocess. It then runs neural scoring, consensus, the fragment check and the final layer as separate processes, so GPU memory is freed between stages. Each stage falls back to the previous file on any error.

### 1.0 Preprocessing and adducts
- Neutral mass is M = |z|·m/z − Δadduct, taking the median over the molecule's spectra. Constants: H+ 1.007276, Na+ 22.989221 (one notebook uses 22.989218), NH4+ 18.033826, K+ 38.963158, [M−H2O+H]+ = H − 18.010565, [M+FA−H]− 44.998201, Cl− 34.969402. The 10 test adducts are all singly charged, and the test has no dimers.
- Up to 16 spectra are used per molecule. Views are per-spectrum plus one merged spectrum per polarity, and the logits are averaged 0.5/0.5.
- Mass windows: ±10 ppm with a 30 ppm fallback (pool and engine). Analog search uses a ±200 Da window (engine 2) and n_analog = 100 with sim_power 4 (engine 1). LOTUS backfill uses ±15 ppm.
- Calibration notes: on timsTOF the true exact mass sits at −1.5 ppm median (93% within ±3 ppm, 98% within ±5 ppm). Positive-mode calibrant Na is 0.55 mDa too heavy (discussion 743395).

### 1.1 Candidate sources
| Source | Size | Used by | Licence |
|---|---|---|---|
| Training structures + COCONUT ("v2-pool") | 710,701 structures; 10,226 selected FP bits packed; fragment masses | Engine 1 | train.parquet (cleared as open) + COCONUT CC BY |
| Class-3 generation (`casmi.derive`) | derivatives of the top 6 spectral analogs (sim ≥ 0.3), ≤2 edit steps, ≤60 per parent, ≤150 total, tol max(4 mDa, 10 ppm) | Engine 1 | Özer MIT code |
| COCONUT 2.0 (prvsiyan) | 436,389; 6,930-bit FP (subset of a 10,407-column Morgan r2/r3 + RDKit path + MACCS vector) | Engine 2 | CC BY-NC-SA label |
| ChEBI + LIPID MAPS (sergiomalv) | 98,433 not in COCONUT | Engine 2 | CC BY 4.0 |
| PubChemLite CC0 (franciscoangulo) | 385,760 not in COCONUT | Engine 2 | CC0 |
| PubChem tier (Özer) | 105.9M CIDs, 150-1250 Da, CHNOPS + halogens, stereo-stripped; FP precomputed in the popularity-prior dataset (10x faster) | PubChem channel | NCBI public |
| LOTUS (qwertykeypadapple) | 149,983 InChIKey14-unique, 100-1500 Da | tail backfill only | CC0 |
| DreaMS structure lists (hengck23) | Enveda180 / MassSpecGym embeddings | tail fill of empty slots | MIT |
| External spectra | 1,384 MassBank/MoNA/GNPS spectra (Gluzdov knowledge table) | reference library (adds evidence, not structures) | per record |

Coverage facts:
- Removing PubChem-only candidates took 0.464 → 0.409.
- Aryan Awasthi estimates only about 18% of hidden class-2/3 answers are in train ∪ COCONUT.
- Class 1 (library hits) is about 16% of the public test: plain cosine gives LB 0.150 at class-1 MRR 0.94.

### 1.2 Engine 1: Özer `casmi` v1 engine + fe_v4 (the "v4n" main engine)
- **Library search:** entropy-weighted cosine and modified-cosine (shifted) against train.parquet spectra, plus `search_shift`. Features: lib_max/mean/top3/n/gap/same_adduct.
- **Analog propagation:** the top 100 analogs (mass-shifted search, ±analog_win). For each candidate the feature is the max over analogs of Tanimoto(candidate, analog) × sim^4, plus variants (NP-library-only, zero-shift, sum, mean).
- **FPNet:** transformer, d = 512, 8 layers, 8 heads, about 50M params (198 MB). Peaks: top 160 peaks, sqrt intensity, multi-scale sinusoidal m/z and neutral-loss embeddings, plus a global token carrying precursor, CE, adduct and mode. Output: 10,226 fingerprint logits plus a 10-element count head. Candidate score is f·z (Bayes log-likelihood up to a constant). Training used a mass-window (±10 ppm) contrastive ranking loss with hard negatives. Features derived: fz, z-score, rank, gap, softmax entropy, fp_ll, fp_cos, fp_tan, element-count error.
- **Cross-encoder (`xenc`):** optional, with graph tokens.
- **Fragmentation:** pool fragment masses explaining peaks (fr_int, fr_strict, ...) plus subformula explained intensity (formula-level).
- **fe_v4 families:** derivation evidence and class-3 priors; "frag2"/fragnet features; analog-structure relations; DreamsFP views. These use fe_A.pt/fe_B.pt (FPNet-size) and fe_D.pt (486 MB, a DreaMS fine-tuned to fingerprints).
- **Ranker:** LightGBM lambdarank bag of 4 seeds (lr 0.03, 63 leaves, min_data 40, 600 rounds). It was trained on "sim1x" simulated queries from the v1-engine run with structure-grouped CV.
- **Banks:** FPNet bank `fpnet_full1` (trained on all folds including np-examples) replaced `fpnet_0` (+0.003). flexonafft used full1 + A (+0.001).
- **Output:** top 60, re-ranked as z(ranker) + 0.15·pop over pool structures only (+0.010 LB). Generated candidates keep their slots. pop = ln(1+#PubChem SID) + ln(1+#PMID).

### 1.3 Engine 2: prvsiyan analog propagation + megayak "two-ranker" (BIO + AFIX)
- Candidates: COCONUT + ChEBI/LMSD + PubChemLite + train.
- Channels:
  - library match, including adduct-shifted matches;
  - analog propagation (N_ANALOG 80, ANALOG_WIN 200 Da, SIM_POWER 3, entropy-weighted spectra, MZ_TOL 0.01);
  - 6,930-bit FP models (`fp_single_s2`, `fp_merged_m1`: d 512, 6 layers);
  - MetFrag-lite.
- Ranking: two sklearn HistGBM rankers (max_depth 6-7, 500 iterations, lr 0.03, 8 seeds), blended with w_pv = 0.88. The rankers were trained on `prvsiyan/casmi26-ranker-features` (142,762 rows × 31 features) and megayak simulated rows.
- Output: top 40 with metric InChIKey14 keys.

### 1.4 PubChem-only channel
- Uses the FPNet A+B ensemble (v3 models). Pass 1 computes a partial f·z on the ECFP4 block and keeps the top N1 = 5000 (it was 1000). Pass 2 computes the full f·z.
- Fold-safe FPNet: five models, each excluding one identity fold plus the 250-molecule panel. Half of their mean z-score is added.
- Score = z(f·z) + POP_LAM·doc. POP_LAM was 0.25 and is now 0.15 (+0.001). The 200 most-documented structures in the window are always unioned in (POP_UNION 200).
- doc = pop + small bonuses: spectral-library depositor, COCONUT/LOTUS/NPAtlas membership +1.0, 0.5·ln(1+LOTUS refs), synonyms.
- Keeps the top 25 whose keys are not in the pool.
- **Gated merge:**
  - If lib_max ≥ 0.9 the list is untouched.
  - Otherwise, with rel = best PubChem f·z − best pool f·z: rel > 600 inserts into slots {2,4,6,8,10}; else into {4,8,12,16,20}, later plus a sixth slot at 24.
  - **Promotion to rank 1:** (S > 6 and pop ≥ 5) or rel > 150 (was 250). Since sanpier 0.465 this is judged on the promoted candidate's own S, pop and margin.

### 1.5 Forward models (isomer re-scoring)
- **ICEBERG** (ms-pred, MassSpecGym msg_all checkpoint) and **GLACIER** (ms-pred, MassSpecGym) run in subprocesses with rdkit 2025.3.6 and pure-torch DGL/torch_scatter shims. Budgets: ICE 5400 s, GL 4000 s. Molecules with no library match get priority.
- Main list: z(score) + 1.0·z(ICE) + 1.0·z(GL) inside same-formula groups.
  - The 0.5 → 1.0 weights gave +0.001. GL_LAM 1.5 gave −0.020.
  - GLACIER uses only real [M+H]+ spectra (+0.006).
  - ICEBERG in the base-list fusion was turned off (b420 vs b421: ICE+GL 0.402, GL-only 0.417).
- **N1A / N1 challenger (flexonafft):** for molecules without [M+H]+, [M+NH4]+ and [M−H2O+H]+ spectra are relabelled as [M+H]+ proxies. NH4: M = prec − 18.033823, drop peaks ≥ M+1.007−1.5. These get merged-CE GLACIER predictions, and lists are re-ordered jointly by ICE + proxy GL. N1A gave +0.001; keeping proxies where ICE exists (N1) gave +0.008 (0.456 → 0.464).
- **CFM-ID 4** (LOTUS in-silico DB) and **FIORA** were tried and lost (section 4). There is no CFM-ID or FIORA in the final pipeline.

### 1.6 Fusion of the engines (E006)
- Identity-aware weighted RRF: score = 1/(3 + r_main) + 0.6/(3 + r_E2). Each metric identity gets one vote per engine. The top 40 are kept.
- GLACIER re-ranks same-formula groups in the fused top 40 (window 40; 80 was tried). Where GLACIER has no score, ICEBERG is the fallback.
- v7c fraggap: where neither forward model has a score, a MetFrag-lite re-rank with λ = 0.5.
- E2 rank-2 insert: engine 2's top-1 goes to rank 2 if it is not already rank 1 (+0.002).
- DreaMS / overflow tail fills vacant slots.
- Result: the frozen 0.465 file, plus `frozen_candidate_evidence.parquet`.

### 1.7 Neural spectrum→structure scorer (sanpier kit) and leader-safe consensus
- Scores the final 25 plus up to 20 "outsider" candidates per molecule (fusion overflow, E2, E1 tail, PubChem).
- Ensemble: 0.5·z(public sanpier v1) + 0.5·z(self-trained). The self-trained model is bgunshui scorer-train-public (kernel output now deleted), v2/v5, or popwenman/alexchilton v80.
- **Consensus:** for pipeline rank b and neural rank n, score = 1/(3 + b) + w/(3 + n).
  - Rank 1 uses w_top = 0.25. The neural model can only take the lead if the leader sits at neural rank ≥ 18 and the runner-up is the neural favourite.
  - Ranks 2-25 use w_mid = 0.75 ("CUSTOM"). V2 is w_mid = 0.50.
  - The candidate set is never changed. Tail rescue (3 slots) is off.

### 1.8 MetFrag-lite fragment check (Tamrazov "Spectral Parallax", Aksoy `frag_rescore.py`)
- Enumerates connected pieces after removing ≤2 bonds of the heavy-atom graph. A peak matches neutral piece + dh·H + adduct-allowed carrier, with dh ∈ [−2, +3], tol 0.005 Da. Credit is 1 for 0-1 cuts and w2 = 0.6 for 2 cuts. Score = explained intensity share, averaged over spectra. Isomer-panel AUC is 0.757 vs 0.5 for formula-level explained intensity.
- **Rank-1 rule:** applies when lib_max < 0.87 and the molecule has ≥3 spectra. A candidate from ranks 2-6 with the same formula can take rank 1 if all hold:
  - fragment margin ≥ 0.095 (new config), ≥ 0.028 (old config);
  - neural margin ≥ 0.23;
  - votes ≥ 0.75 (vote step 0.025), with support from the engines' top-5 lists or GL/ICE;
  - depth ≤ 6.
- Swaps (≤2 adjacent same-formula swaps in ranks 2-11) and a rank-25 outsider are also defined, but variant M keeps only the leader move.
- **Variant M (busyaprime m1):** the check runs on the V2 (w_mid 0.5) order. If it moved the leader, the answer is [new leader, old leader pinned at 2] followed by the 0.75 order. Otherwise the answer is the 0.75 order. Running it on the 0.75 order picks different contenders and loses.

### 1.9 Final layer (baidalinadilzhan MIDX → Gold Apex V22)
Ranks 2-25 are re-sorted by:

`1/(3+b) + 0.75/(3+n) + POP_W·pop/20 + SPEC_W·[lib_max ≥ LIB_HIT_GATE]·src_spectral_library + NP_W·is_np + mass_pen`

- MIDX values: POP_W 0.10, SPEC_W 0.05, NP_W 0.02, gate 0.87.
- Gold Apex V22 values: POP_W 0.10, SPEC_W 0.10, NP_W 0.12, gate 0.78.
- is_np = COCONUT | LOTUS | NP-source flag (from `pool_popularity.csv`).
- After sorting:
  - PIN_OLD_LEADER after a fragment-check leader move.
  - InChIKey14 dedup with the metric's own key (RDKit 2026.03.3, RemoveStereo + TautomerEnumerator).
  - Empty slots are filled with scored outsiders that have new identities, best neural score first.
  - Remaining slots get the LOTUS ±15 ppm backfill. It displaces no existing candidate.

### 1.10 timsTOF mass prior (romanrozen v9, V8 = 'MASS')
- Ranks 2-25: ppm error from MASS_CENTER = −1.5. There is no penalty within MASS_FREE = 3 ppm. The penalty ramps to MASS_W = 0.15 at MASS_FULL = 8 ppm, which is larger than NP_W. Only candidates with a different formula move.
- Rank-1 rule: if the leader is > 5 ppm off (MASS_LEAD_OFF), rank 2 or 3 lies within 3 ppm, and lib_max < 0.9, the in-band candidate becomes leader and the old leader goes to rank 2.
- The 'RR' option (LightGBM lambdarank same-formula isomer reranker, 102 features, z(−log pos) + 1.0·z(score), training structures frozen, lib < 0.9) scored 0.461 when combined with the mass prior. It was off in the 0.481 version.

### 1.11 Other overlays seen
- heliosli RR3: a GNN + transformer same-formula reranker. Training-set structures score about 0.34 SD lower, so the overlay freezes them in place. It needs a private dataset.
- Özer v25: rank-1 uniqueness across molecules (unscored).
- Kunal Desale MID: biological pathway prior, gate 0.80 (0.478 page, 0.476 on rerun).
- zz3t3rn41 v35: NP-runner promotion when leader pop < 15 and is synthetic, margin 0.02; outsider rescue in slots 8/14/20/24. On reruns it scored 0.477 and 0.474.

---

## 2. Models

| Model | Architecture | Training data | Size | Training time / where | Licence / eligibility |
|---|---|---|---|---|---|
| FPNet A/B, `fpnet_0`, `fpnet_full1` (Özer) | transformer d512 × 8 layers, 8 heads, 10,226-bit + element head; contrastive mass-window loss | train.parquet (full1 = all folds incl. np-examples) | 198 MB each | not published; Özer's own GPUs | Code MIT; weights "Other". **No training script published → hosts ruled full1 ineligible** |
| fe_A / fe_B (feature FPNets), fe_D (DreaMS→FP fine-tune), LightGBM `ranker_v4b.pkl`, v3 ranker | as above; DreaMS 116M-param backbone | train.parquet (+ DreaMS pretrain) | 199/199/486/14 MB | not published | same risk: no generation code for weights or simulated training rows (`traindata.py` exists, sim1x driver missing) |
| Fold-safe FPNet ×5 (Gluzdov) | Özer FPNet arch | train minus fold k minus panel | 5 ckpts | `train_fivefold.py`, `make_split.py` in dataset (Apache-2.0) | **Reproducible**; best-documented FPNet |
| prvsiyan FP models `fp_single_s2`, `fp_merged_m1` | FPNet d512 × 6 layers, 6,930 bits | train.parquet export | 144 MB | 20-24k steps, bs 256; scripts recovered to GitHub (cubres) | CC BY-NC-SA; training source "recovered", the data export producer is not fully bound → medium risk |
| Engine-2 rankers | HistGBM, 8 seeds | `prvsiyan/casmi26-ranker-features` (142,762×31), megayak sim rows (CC0) | small | trained at runtime | **ranker-features ruled ineligible without generation code** (12 FP columns depend on unpublished logit caches) |
| sanpier spectrum-candidate model v1 | peak transformer (44-d peak tokens incl. sin/cos of m/z & loss, 3 layers, width 192, 6 heads) + CLS meta/adduct; molecule MLP 2048→512→192 on Morgan r2 2048; score = cos/τ(0.1) + 2.0·(fp·p)/2048; InfoNCE with 16 hard negatives from 128-pool + 0.5 aux FP BCE | train.parquet, 2.43M spectra / 273,833 identities, random 10% identity holdout | 11.9 MB | 16 × 500 steps, ~17 s/epoch on T4 (minutes) + full refit | **Apache-2.0, full train code** → eligible |
| Long model (Özer) | same | same | same | 40 × 2000 steps | code from sanpier; eligible. LB alone −0.019 |
| bgunshui v2/v5, popwenman/alexchilton v80, prvsiyan seeds | same kit; v5 width 320 / 8 heads, 200 epochs; v80 = 80 epochs | same | 12-23 MB | ~2.3 h T4 (public kernel, now deleted); v5 on own server | v80 kernel public → eligible; diag MRR 0.48 (v1) → 0.63-0.72 (long), but random holdout |
| ICEBERG 2.1 / GLACIER | ms-pred fragment-DAG generators + intensity | MassSpecGym | stripped ckpts | pretrained | Hosts: MassSpecGym/GLACIER allowed (744338); retraining code is upstream |
| DreaMS (hengck23, fe_D) | DreaMS transformer | GeMS + MassSpecGym | 386 MB | pretrained | Official DreaMS checkpoints allowed (754610) |
| Aryan FP MLP v2/v3 | MLP 3×4096, Morgan2048 + MACCS | train | — | 1-2 h GPU, code public | eligible; standalone LB 0.272 |
| MetFrag-lite | untrained | — | — | — | Apache-2.0 |
| Learned isomer reranker RR8 (romanrozen) | LightGBM lambdarank, 102 feats | same-formula training isomers, scaffold-grouped OOF MRR 0.728 vs 0.691 | embedded | — | code embedded; lost on LB |

**Reproducibility risk (host ruling, 10-27: every weight or intermediate needs its original training code):**
- **High (ineligible as-is):**
  - Özer fpnet_full1, FPNet A/B (v3/v4b), fe_A/fe_B/fe_D, ranker_v4b and the v3 ranker. This is the whole engine 1, roughly 70% of the 0.465 base's signal.
  - prvsiyan ranker-features.
  - prvsiyan coconut/chebi banks: rebuildable, but the producer is unbound.
  - Gluzdov `casmi26-spec2mol` (TRAINING.md added later; check it).
  - heliosli RR3 (private).
- **Medium:** prvsiyan FP models (recovered scripts); megayak sim rows; the popularity-prior arrays (built from PubChem; build scripts should be checked).
- **Low:** sanpier kit and all scorer retrains; fold-safe FPNet; LOTUS/ChEBI/PubChemLite banks (simple documented builds); ms-pred models; DreaMS; MetFrag-lite; all fusion and prior code.

A prize-eligible team must retrain engine 1 (FPNet plus LightGBM) with its own published code. alexchilton reports that 7 of 7 own FPNet/fe_D retrains lost 0.013-0.038 on the board (0.456 → 0.418-0.443) despite better offline Tanimoto. Matching the public weights is non-trivial.

---

## 3. Runtime budget on Kaggle (T4, 9 h)

Outputs are stripped from all downloaded notebooks, so these figures come from budgets, logs quoted in notebooks, and discussion 749251.

| Stage | Time (hidden test, ~400 molecules) |
|---|---|
| Engine 2 (subprocess, first while GPU is empty) | ~20-40 min (timeout 4 h) |
| PubChem channel (5000 pass-1 over ±10 ppm of 106M, 5+2 FPNets) | ~20-40 min (timeout 4 h; precomputed FP made it 10× faster) |
| Engine 1 (library build from 2.5M spectra, analogs, generation, FPNet, fe_v4, LightGBM) | ~40-60 min |
| ICEBERG | budget 5400 s |
| GLACIER (+ N1 proxies 1200 s) | budget 4000 s + 1200 s |
| Whole E006/E007 pipeline | **2 h 38 min-2 h 44 min measured** (749251) |
| Neural scoring (final 25 + 20 outsiders per scorer) | minutes per scorer |
| Fragment check | budget 1500 s (PHYSICAL_POST_SECONDS) |
| RR8 reranker | 1800 s; never starts past 8.5 h |
| TIME_GUARD_HOURS | 7.5 (optional stages skipped) |

Total is about 4-5.5 h, leaving roughly 3 h of headroom. Time guards make scores machine-dependent: alexchilton saw identical code differ by about 0.002, and dariushafshar measured a largest rerun gap of 0.006. The commit run uses a "fast"/"smoke" path of 12 molecules; only the hidden rerun runs in full.

---

## 4. Ablations reported (public LB deltas)

### Positive
| Change | Δ LB |
|---|---|
| prvsiyan: + FP neural channel | +0.034 (0.273→0.307) |
| prvsiyan: seed-averaged ranker + merged-spectrum FP models | +0.025 |
| Özer gated PubChem channel | +0.005 (probe P_pubchem = 0.037 alone) |
| ICEBERG re-score (w 0.5) | +0.016 (0.353→0.369) |
| GLACIER added | +0.009 |
| Fusion with engine 2 (RRF α 0.6, K 3) | +0.016 (0.382→0.398) |
| Popularity prior: main list μ 0.15 / PubChem λ 0.25 | +0.010 / +0.004 (0.400→0.418 combined) |
| GLACIER only on [M+H]+ | +0.006 |
| PubChem promotion S>6 & pop≥5 | ≥+0.024 (claimed) → 0.425 |
| Promotion also on rel>250 | +0.007; rel>150: +0.003-0.006 on 4 parents |
| Metric-identity fusion (one vote per key) | +0.003 |
| GL window 40→80 + ICE where GL blind | +0.002 |
| fraggap MetFrag-lite (λ 0.5) | +0.001 |
| E2 rank-2 insert | +0.002 |
| E2 ranker depth 7 + more seeds | +0.001-0.004 |
| CC BY ChEBI/LMSD; PubChemLite in E2 | +0.001 each |
| N1 proxies kept where ICE exists | +0.008 (0.456→0.464) |
| Candidate-specific promotion | +0.001 |
| Neural RRF 0.25 | +0.001 |
| Leader-safe w_mid 0.50 | +0.002 |
| w_mid 0.75 | +0.004 (0.70/0.80 same) |
| Fragment check on V2 + 0.75 order (m1) | +0.005 (chosen from 13 submissions) |
| MIDX doc prior + K14 dedup + outsider fill | +0.002 |
| Dual-neural z-ensemble (0.5/0.5) | +0.001 |
| NP_W 0.12 / gate 0.78 / LOTUS backfill / mass prior | +0.001-0.002 total |
| Aryan stand-alone: fragmentation +0.023, ranker + analogs +0.011, FP v3 +0.016 | (low-base pipeline) |

### Negative / flat
| Change | Δ LB |
|---|---|
| Remove PubChem-only candidates | −0.055 |
| Analog parents 6→20 for generation | −0.008 |
| GL_LAM 1.0→1.5 | −0.020 |
| ICE + GL both on fused list (vs GL only) | −0.015 |
| Combined promotion + heavier FM weights | lower than previous |
| GL at every stepped CE (FIORA-style merge) | −0.004 |
| MSEntropy centroiding | 0 |
| Per-polarity/adduct merged spectra in E2 FP | −0.016 |
| JESTR RRF | −0.022 |
| CFM-ID 4 same-formula reorder (lib<0.7) | 0 at w 0.25, −0.018 at w 1.0 |
| fraggap joined to ICE | −0.001 |
| Neural w_top 0.50 / 1.00 | −0.024 / −0.113 |
| RRF offset 3→1 | −0.002 |
| w_mid 1.00 | −0.002; 0.875: −0.004 |
| Tail rescue 3 slots | 0 / −0.006 |
| Outsiders 20→40 + rescue | −0.008 |
| Drop PubChem gate (aggressive insert) | −0.013 |
| Self-trained scorer replacing public | −0.020 |
| Long-trained scorer replacing public | −0.019 |
| Second-scorer weight 0.3 / 0.4 / 0.6 instead of 0.5 | −0.006 each |
| Fragment check on 0.75 order with long model | −0.008 |
| NX isomer reranker w 2 | −0.058; on V2: −0.008 |
| RR8 learned isomer reranker + mass | −0.020 (0.461) |
| Provenance reranker | 0 |
| Own FPNet/fe_D retrains (7 swaps) | −0.013 to −0.038 |
| Frag-check knobs (vote step 0.015, margin 0.08) | −0.004 each; lib gate 0.9, 2 spectra, margin 0.015: 0 |
| Fold-safe 5 models vs 1 | 0 |
| Test-set molecular-network propagation; FIORA negative-mode blend | offline −0.003 / −0.014 |
| Popular forks rerun verbatim (heliosli 0.478 page → 0.468; zz3t3rn41 0.481 → 0.477/0.474) | rerun/selection gap up to −0.010 |

---

## 5. Weaknesses, overfitting risks, gaps

1. **No cross-validation.** Since about 0.43, every component was selected on roughly 130 public molecules. 95% of the 470 version steps are smaller than one standard error (dariushafshar). Rerun noise reaches 0.006. The last +0.017 (0.465 → 0.482) is about 2 molecules, and the m1 step was picked from 13 submissions.
2. **Private-shift risk.** The split is 31/69; class proportions may differ, with speculation that the private set is class-3-heavy. Constants tuned on the public split (rel>150, NP_W 0.12, gate 0.78, w_mid 0.75, fragment-check margins) will regress.
3. **Rank-1 fragility.** All rank-1 decisions are hand gates: PubChem promotion, fragment-check leader, mass rule, engine-2 rank-2. Any neural influence on rank 1 loses heavily. The neural model is weak on the test domain: the long model got diag 0.72 but LB −0.019 alone.
4. **Coverage is the ceiling.** Class 1 is ~16%. For classes 2/3, the answer is often outside train ∪ COCONUT (~18% inside) and only reachable through PubChem's 106M, where the documentation prior does the work. Class 3 (novel) is almost unaddressed: generation is ≤150 derivatives of 6 analogs, and wider generation hurt. No public team reports class-3 LB gains (thread 751300).
5. **Domain mismatch.** Models train on all instruments (46% timsTOF; Orbitrap HCD, dimers). The only timsTOF natural-product panel is 250 molecules, and every one has public spectra elsewhere (optimistic). The visible test is enveda-180 (synthetic), so it is useless for validation.
6. **Isomer separation is the remaining error.** ~98% of in-list misses are same-formula. Forward models are MassSpecGym-trained, not timsTOF-tuned, and only weights 1.0 work.
7. **Popularity priors** favour documented compounds. They help public natural products but are a trap for novel ones (Aryan "popularity-prior trap"; Udam: curated-DB flags looked great on holdout and hurt on LB).
8. **Fragile engineering.** Glob mount bugs silently disabled ICE/GL; time guards skip stages; there are ~30 pinned datasets. The bgunshui kernel output was deleted, so forks silently fall back to a single scorer.
9. **Eligibility (most important for a prize).** The engine-1 weights, ranker features and several banks lack training code and are ruled ineligible. Most of the 0.48 is not a valid prize basis without retraining, and own retrains have lost so far.
10. **Wasted structure.** Fusion is heuristic RRF with fixed offsets. No learned meta-ranker over all channels (lib, FPNet, neural, ICE/GL/MetFrag, doc, mass, engine ranks) trained on held-out timsTOF data was found. heliosli's `combiner_all.pkl` (sanpier catalogue experiment) is the only attempt.

---

## 6. Opportunities to go from 0.48 to 0.54+

Ordered by expected value. Gains are estimates in public-LB units.

1. **Own, eligible engine 1 retrained on timsTOF-weighted, identity-disjoint folds.** FPNet with the contrastive mass-window loss, published code, an ensemble of seeds/folds (fold-safe style), dropping dimers, and timsTOF/natural-product upweighting. Required for prize eligibility anyway. Target parity first (0.465 base), then upside from instrument conditioning and the CE-merged view.
2. **Learned meta-ranker replacing the RRF/gate stack.** Train LightGBM lambdarank over the union candidate set with all channel scores, engine ranks, doc priors, mass ppm, formula-group stats and per-molecule context (lib_max, #spectra, adducts). Use simulated queries that mimic class mix and coverage: answer removed from the library (class 2), answer removed from the pool except via PubChem, and enveda-180 holdout structures with no public spectra (Aryan S2). Calibrate on the 250 np-examples. This replaces ~15 hand gates tuned on 130 molecules. +0.02-0.04, and more robust on private.
3. **Better spectrum→structure scorer.** The current anchor is a 12 MB, 16-epoch model.
   - Use MassSpecGym/DreaMS pretraining (allowed) and fine-tune with candidate-aware hard negatives drawn from the real candidate generators (PubChem window plus isomers), not random pool negatives.
   - Add cross-attention between peaks and the molecular graph. Formula-annotated peaks (subformula assignment) are a cheap strong input.
   - Validate on scaffold-disjoint timsTOF natural products.
   - Ensembles help (+0.001 each); a stronger, domain-matched model could be +0.01-0.03.
4. **Isomer stage (biggest error mode).** Use a GNN/transformer fragment-explanation model (MetFrag-lite + learned bond-cleavage likelihoods, MAGMa/SIRIUS-tree features). Fine-tune ICEBERG/GLACIER on timsTOF training spectra, which is permitted with code. Use a proper per-formula-group learned combination instead of z-sums. Learned rerankers lost when bolted onto the RRF order; they need to be part of the meta-ranker with training-structure bias handled (heliosli found the 0.34 SD bias).
5. **Coverage.**
   - Wider PubChem pass 1 (5000 → 20-50k), possibly a GPU top-k over the full window.
   - Rank-time candidates from PubChemLite, LOTUS, NPAtlas and COCONUT merged with doc features.
   - Class 3: biotransformation/derivative generation (glycosylation, methylation, hydroxylation, acylation over LOTUS/COCONUT scaffolds with sugar-loss evidence; the hexose-loss precision is 0.59-0.71), scored by FP likelihood and forward models. Insert only into lower slots when the class-3 probability is high.
   - A cheap test: is the true formula even present?
6. **Rank-1 confidence model.** Predict P(top-1 correct) and P(class) from lib_max, FP margin, engine agreement and mass error. Use it to choose between leader sources (library, engine 1, PubChem, fragment check) instead of fixed thresholds. Each net rank-1 fix is worth +0.004-0.008.
7. **Exploit instrument physics.** Mass prior (−1.5 ppm centre; ~0.5 mDa positive-mode calibrant offset on fragments), tight fragment tolerance on timsTOF, CE-specific merging, isotope/MS1 not available. Cross-molecule uniqueness of rank-1 (Özer v25), since the test molecules are distinct.
8. **Validation discipline.** Build a three-class CV from np-examples (250) plus enveda-180 no-public-spectra holdouts (~500) plus Zenodo Enveda-180 extras (816 absent structures, allowed). Mirror the full candidate generation, so coverage is measured too. Decide on CV with paired bootstrap; use the public LB only as a sanity check. Pick final submissions robust to the 31/69 split rather than public-maximal ones.

A realistic path to 0.54+:
- an eligible retrained base at about 0.47;
- plus a learned meta-ranker (+0.02-0.03);
- plus a stronger domain-matched spectrum scorer (+0.01-0.02);
- plus isomer/forward-model fine-tuning (+0.01);
- plus coverage and class-3 generation (+0.01-0.02).
