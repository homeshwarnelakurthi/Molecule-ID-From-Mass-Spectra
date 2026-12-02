# Reverse-engineering: "Gold Baseline Analog Ranker" (0.505) and "Fused Titan 514 keep1off" (0.487)

Snapshot: 2026-11-24. Sources (third-party code, read only, nothing was run):

- `research/public_nb/2026-11-24/casmi26-gold-baseline-analog-ranker/` (ozertuu, public LB 0.505), referred to below as **gold**.
- `research/public_nb/2026-11-24/casmi26-fused-titan-514-keep1off/` (dalezhong, public LB 0.487), referred to below as **titan**.
- Comparison notebooks: `casmi26-beyond-the-database-virtual-np-tier` (0.509, referred to as **VT509**) and `casmi26-vt509-repro`. The repro carries the
  lineage write-ups of the 0.495, 0.498 and 0.500 notebooks, which include **LB ablations**. Those ablations are the only hard LB numbers in this report.

This report covers only what is new since `public_notebooks_findings.md` and `public_notebooks_1110_top.md`. Those reports already cover:

- the frozen 0.465 base;
- leader-safe fusion `1/(3+b) + w/(3+n)`;
- the documentation prior;
- the gated PubChem merge;
- the external library at 0.80;
- the N-1c test network at λ 0.35;
- RR8 and its −0.020.

Line numbers below refer to the `.txt` extracts.

## 0. Headline facts

1. **Neither notebook has saved outputs.** The `.ipynb` files contain zero output cells, so no per-stage counts of changed lists or rank-1 moves can
   be read. The counts below come from the code, from the authors' own statements and from the LB ablation tables in the lineage write-ups. Every
   "simulated" number in the gold markdown (cells 41–48) comes from synthetic data and is not an LB measurement.
2. **"Analog ranker" is not a model.** Nothing in gold is a trained "analog ranker". The title refers to two things:
   - the **within-test molecular-network "analogue re-ranking" (N-1c)**: Tanimoto propagation over test-test spectral edges, with no training;
   - P5's transformable-first **analog generation** inside Engine 1.

   The only learned components gold adds on top of the frozen base are the scorers and LightGBMs already in the 0.500/0.505 lineage: v80 scorer,
   FRNet, APRIOR, NPX.
3. **Titan is gold with eight config values changed.** Every embedded module (frozen base64, consensus, physical, P5 runner, VT core/runner and the
   rest) is byte-identical (`awk length>3000` md5 match). The **only** code-path differences are in the config cell and in the dataset list (§3).
   "Fused" means "ozertuu's architecture fused with Govind's ExtLib2 cross-adduct matching". It is **not** a new model ensemble. Its neural fusion is
   the same 50/50 z-blend of v1 and v80.
4. **Lineage of the score** (from the vt509-repro write-ups, one public submission per row):

| Notebook / change | LB |
|---|---:|
| guhongbin v589 (extlib + v80) | 0.487 |
| + taeyangg4 GNPS-full extlib rebuild | 0.487 |
| + FR 3-25 (ranks 3-25 only) | 0.488 |
| + P5 tail (new candidates into ranks 3-25) | 0.490 |
| + N-1c network λ 0.35, before the overlay | 0.494 |
| + D-L1 (train anchors, edit-mass weights, 2 steps, rank-1 lock) = taeyangg4 | 0.495 |
| + goodpjw2008 overlay checks (K14 identity, exact-mass check, tier-2 rank-2 hedge) + APRIOR (keep1) + UNIQ | 0.498 |
| + FR moved after P5 (omerfarukmerey) | 0.500 |
| + NPX + E180X (kozykappa) | 0.505 |
| + VT 47.7M virtual tier (mizeroluckygall) | 0.509 |
| **gold** = the 0.505 stack + VT + gold-only layers (§1, "unique") | **0.505** |
| **titan** = gold + 8 config changes incl. APRIOR rank-1 unlock | **0.487** |

   Other LB facts from the same write-ups:

| Change | LB effect |
|---|---|
| Overlay off | −0.007 |
| Overlay threshold 0.85 → 0.80 | +0.006 |
| Strict overlay (cos ≥ 0.95) | as bad as no overlay (0.489 vs 0.496) |
| APRIOR λ 0.75 | −0.001 |
| APRIOR-G (rank 1 unlocked under a gate) | **0.459 vs 0.500** |
| DreaMS-analog rerank of the "weak group" | 0.500 → 0.472 (→ 0.423 at 2× weight) |
| E180X on the 0.492 + APRIOR + VT lineage | 0.501 → 0.501 |
| VT on the 0.492 lineage | 0.492 → 0.500 |
| VT on the 0.495 lineage | 0.495 → 0.497 |
| VT on the 0.500 lineage | 0.500 → 0.501 |
| VT on the 0.505 lineage | 0.505 → 0.509 |

## 1. Gold (0.505): layers in execution order

R1 marks whether a layer may change rank 1.

| # | Cell / lines | Layer | Algorithm, key constants | Inputs / assets | R1? | Stated LB |
|---|---|---|---|---|---|---|
| 0 | c1 41-185 | Config | `VARIANT='CUSTOM'` (w_top 0.25, w_mid 0.75), `V8='MASS'`, ExtLib 0.80/0.72, K=4, 15 ppm, N1C λ 0.35/τ 0.60/shield 0.90, D-L1 on, P5 → FR, FR w=3, APRIOR λ .5 γ 1.5 **KEEP1=True**, UNIQ, NPX λ **0.38** γ 1.5, E180X | — | — | rollback flags: V28 = 0.495, V29 = 0.500 |
| 1 | c13 → frozen 0.465 | Frozen pipeline (Engine 1, Engine 2, PubChem channel, gated merge, fusion, GLACIER/ICEBERG window-40, …) | unchanged, SHA-pinned (`FROZEN_SHA256 d1e757c2…`), run in its own process | attributed-v4g (holds a **copy of `casmi26-v3-models`**, so the explicit dataset is not needed), fold-safe-fpnet, NP tables, pop prior | yes | 0.465 |
| 2 | c13 843-942 | Dual-neural scoring | public `sanpier/casmi-spectrum-model-v1` (pinned) and "ours" = first `final_model.pt` whose path contains `casmi26-scorer-train-v80` (popwenman kernel output); `0.5·z(v1)+0.5·z(v80)` per molecule, also for 20 outsiders/molecule | spectrum-model-v1, scorer-train-v80 (kernel source) | — | 0.480 (bgunshui ensemble) |
| 3 | consensus.py | Leader-safe fusion CUSTOM | rank 1 = argmax `1/(3+b)+0.25/(3+n)`, ranks 2-25 by `1/(3+b)+0.75/(3+n)` | — | yes | 0.472 (w_mid 0.75) |
| 4 | c14, `_post` | Spectral-parallax physical check on **V2** (w_mid 0.50) | MetFrag-lite ≤2 cuts. Rank-1 swap only if lib_max < 0.87, ≥3 spectra, a same-formula contender at ranks 2-5 with frag ≥ 0.27, frag margin ≥ 0.095 (old ≥ 0.028), energy votes ≥ 0.70, neural margin ≥ 0.23 SD, neural_cos ≥ leader + 0.003, fp ≥ leader − 0.012, and ≥1 engine top-5 support or a simulator vote, with no simulator against. Also ≤2 adjacent same-formula swaps (ranks 2-11) and a tail-25 outsider replacement | test spectra | yes | "0.472/0.477" lineage |
| 5 | c18 1101-1207 | Variant M merge + DocPrior | Takes only the physical rank-1 moves onto CUSTOM and pins the old leader at rank 2. Ranks 2-25 are re-sorted by `1/(3+b)+0.75/(3+n)+0.12·pop/20+0.12·speclib·[lib≥0.78]+0.12·NP` **+ MASS_PEN**. `NP_PROMO_MARGIN=None` (NP rank-1 promotion off) | `pool_popularity.csv`; np_map **augmented with all LOTUS ik14 from `candidates_lotus.parquet`** | via #4 only | 0.477–0.479 |
| 6 | c18 1323-1390 | K14 dedup + backfill | Metric key (stereo-free, tautomer-canonical ik14). Freed slots are refilled from CUSTOM, then V2, then neural-scored outsiders, then **LOTUS ±15 ppm** (ordered by ppm error, pop as tie-break) | `qwertykeypadapple/casmi26-lotus-candidates` (150k LOTUS, `candidates_lotus.parquet`) | no | "0.480 → 0.481+" (claimed) |
| 7 | c18 1413-1463 | v8 mass prior (ranks 2-25) | ppm = (exact−neutral)/neutral; centre −1.5 ppm; free ±3 ppm; linear penalty to −0.15 at 8 ppm (feeds #5) | test adducts (11-adduct table) | no | — |
| 8 | c18 1485-1530 | **v8 mass rank-1 rule** | if lib_max < 0.90 and leader \|ppm+1.5\| > 5: promote the first of ranks 2-3 within 3 ppm | — | **yes** | — ("Version 22 rule") |
| 9 | c20 1553-1712 | **Omni-adduct N-1c** (gold variant) | Graph over test molecules: modified cosine (sqrt, top-120 bins at 0.01 Da, shift-aware) ≥ 0.60 with ≥6 matches, **same adduct, any of 10 adducts**. Score `N_i = Σ_nbrs cos⁴·(1+lib_max_nbr)·Σ_top5 p_j·Tanimoto(c_i, nbr_j)`. Order `z(−log rank)+0.35·z(N)`. **Rank 1 frozen when own lib_max ≥ 0.90**; otherwise rank 1 may flip, and a post-network mass guard then promotes a ≤3 ppm runner-up over a >5 ppm leader | test.parquet, frozen evidence | **yes (lib < 0.9)** | 0.492 benchmark (lineage N-1c); omni/shield/lib-weight unmeasured |
| 10 | c22 1737-2228 | N-1c D-L1 | Adds up to 5 train.parquet structure anchors per query (consensus spectra per (ik14, adduct), [M+H]+/[M-H]- only, sparse prefilter then exact mcos ≥ 0.6 with ≥6 matches); edges ×0.5 if the Δm is none of 23 edit masses (±max(0.01 Da, 10 ppm)); 2-step propagation; **rank 1 locked** to #9's leader | train.parquet | no | +0.001 (0.494 → 0.495) |
| 11 | c23 2231-2314 | **Dual-mode mass sync** (gold only) | If a molecule has both [M+H]+ and [M-H]- and they agree within 25 ppm: neutral = mean × (1+1.5e-6). Every rank-2..25 candidate >3 ppm away is moved below the ≤3 ppm ones (stable) | test | no | none stated |
| 12 | c25 2465-2850 | ExtLib overlay (A+B; C off) | Sources: A `taeyangg4/casmi26-extlib-gnps-full` (rows with `source_library∋NIST` dropped), B MassBank harmonised (minus `is_casmi_subset`), C nakhun extlib2 (**off**). Skipped if lib_max ≥ 0.90. Precursor ±(10 ppm + 2 mDa), same polarity, greedy sqrt cosine at 0.015 Da with ≥4 matches. Exact-mass gate **15 ppm** (VT509 uses max(3 mDa, 10 ppm)). cos ≥ 0.80: hit goes to rank 1 (inserted if missing) and the old leader goes to rank 2. 0.72 ≤ cos < 0.80: hit goes to rank 2 and rank 1 is kept. CES-FSE entropy and TAP-SV functions are **defined but never called** | extlib-gnps-full, massbank-harmonized | **yes** | overlay +0.007; 0.85 → 0.80 +0.006; tier-2 "+0.002" |
| 13 | c27 2871-3182 | P5 tail | Engine-1 rerun (frozen cells 2-38 in its own process) with parents ordered "transformable first" (Δm admits ≤2-step `derive` transforms), `gen_n_analog=6`, `gen_max_total=150`. Only newly generated structures from parents outside the old top-6 are inserted at their Engine-1 rank 3..25; **ranks 1-2 locked**; dedup by (heavy-atom composition, K14) | frozen pipeline | no | +0.002 (0.488 → 0.490) |
| 14 | c29 3188-3602 | FR 3-25 | `taeyangg4/casmi26-fr3to25-clean` FRNet (5-layer GINE over 1-/2-cut fragment annotations + 2-layer peak transformer, 768k params, claimed val MRR 0.889). Ranks 3..n re-sorted by `−rank + 3·z(logit)`; **ranks 1-2 locked**; needs ≥3 merged peaks | fr3to25-clean (SHA-pinned) | no | +0.001; after P5 another +0.001/0.002 |
| 15 | c31 3608-3892 | APRIOR | 4 LightGBMs (300 trees, 63 leaves) trained in-kernel on 60k enveda-180 ik14s. Labels: observed as [M+H]+, [M-H]-, [M+CH2O2-H]-, [M+Na]+. Features: Morgan-count 1024 + 22 SMARTS + 11 descriptors. `ll` = Bernoulli log-likelihood of the molecule's observed adduct set (p clipped to [1e-3, 1−1e-3]). Order `−1.5·ln(rank)+0.5·ll`; **KEEP1=True** | train.parquet | no (in gold) | +0.003 (within 0.495 → 0.498) |
| 16 | c33 3898-4508 | UNIQ 1.1 | Duplicate rank-1 ik14 across molecules: the owner is chosen by best same-adduct greedy cosine vs train spectra of that ik14 (≥0.60, Δ 0.05, ≥4 matches); otherwise by FPNet margin (v3 ModelBank + fold0, pool window ±10 ppm). Each loser swaps ranks 1↔2. Sink: a structure owned at ≥0.85 by one molecule is moved to the tail of other lists (margin 0.10). Up to 3 rounds | train.parquet, v3 code/models (copy inside v4g), pool_meta | **yes** | part of 0.495 → 0.498 |
| 17 | c35 4514-4838 | NPX | LightGBM (300 trees) trained in-kernel: 25k NP (`natural_products.parquet`: COCONUT/LOTUS/NPAtlas, minus np-examples) vs 25k enveda-180 non-NP. Features: 1024 Morgan counts + 19 descriptors, stereo-free. Gate: hold-out AUC ≥ 0.90 and median p on the 250 np-examples ≥ 0.60, else no-op. Ranks 2-25 by `−1.5 ln r + λ·clip(logit p, ±4)`, **λ = 0.38 (VT509: 0.35)**. Rank-1 swap only if p_lead < 0.02, the leader is absent from the NP table (NP ∪ np-examples ∪ pool `src ≥ 2`), and a table NP with p > 0.6 sits at ranks 2-5 | knowledge table, pool_meta, train | yes (narrow) | NPX + E180X: 0.500 → 0.505 |
| 18 | c37 4844-5029 | E180X | Tier A = enveda-180 ik14 not in any NP table: sunk to the bottom **at every rank, rank 1 included**. Tier B = other train-only non-NP: sunk within ranks 2-25. `_EX_COMMON_MIN = 2` ("multi-library exemption") is **declared and never used** | train, pool_meta, NP table | **yes** | +0.001 (goodpjw2008); 0 on another lineage |
| 19 | c50 5737-5918 | VT virtual NP tier | `ishankarnick/casmi26-vt0`: 47.7M one-step `derive.py` products of the 710k pool. Window −3.0..+4.6 ppm. `s = z_window(f·z FPNet A+B+fold0) + 0.25·learned route logit (vtlp)`. Top 40 re-sorted by s + 0.125·z(scorer-v2) + 0.375·z(x1full). Merge: insert channel candidate j before pipeline answer i if `s_j > z_i + c`, with **c = 1.5 for rank 1** and 1.0 elsewhere, ≤10 inserts. Then the 8 best leftovers fill ranks 3-10. Only in the "notrestpos" stratum (lib ≥ 0.825, or ExtLib changed rank 1, or any negative spectrum) | vt0, vtlp, scorer-v2-model, x1full, v3 code | **yes** | +0.004 (0.505 → 0.509) |
| — | c39-48 | Audit and simulation figures | read only. Synthetic sims claim: N-1c omni coverage 66 → 93 %, sim MRR 0.7065 → 0.7237; ExtLib2 sim 0.5402 → 0.5611 with promotions 19 → 30; margin gate sim +51 vs +29 net flips | — | — | not LB |

`ozertuu/quantum-sim-linalg-cache` is only globbed and printed ("acceleration cache mounted"). It has no functional use. `sanpier/catalogue-experiment-saner`
and `prvsiyan/…seeds` are not referenced by name. At most they are fallback checkpoint sources for `_seed_folders`, which takes v80 first.

### The "analog ranker" pieces in detail (#9 and #10)

- **Not trained.** It is label propagation. Each test molecule's candidates get credit for structural similarity to the top-5 answers of spectrally
  similar test molecules, plus up to 5 known train structures in D-L1. Similarity is Morgan r2 2048 Tanimoto. Neighbour answers are weighted by
  normalised 1/rank.
- **Gold's own changes** compared with the lineage N-1c (VT509 cell 19, base arm):
  - edges for all 10 adducts, not only [M+H]+/[M-H]-;
  - edge weight `cos⁴·(1+lib_max_neighbour)`, so library-confident neighbours count up to 2×;
  - a **rank-1 shield at lib_max ≥ 0.90**, where the lineage N-1c may flip rank 1 everywhere;
  - a mass guard after the rerank.

  None of these four has an LB number. The flip rule is the threshold `0.9410/0.35 = 2.69 SD` of the N z-gap.

```python
if lib_shield is not None and lib_max.get(m, 0.0) >= lib_shield:
    o = np.argsort(-(z(base[1:]) + LAM * z(N[1:])), kind='stable'); nl = [lst[0]] + [lst[1 + i] for i in o]
else:
    o = np.argsort(-(z(base) + LAM * z(N)), kind='stable'); nl = [lst[i] for i in o]   # + >5 ppm mass guard
```

### LOTUS candidates dataset (gold only)

- `qwertykeypadapple/casmi26-lotus-candidates` provides `candidates_lotus.parquet`, with about 150k LOTUS structures (columns smiles, inchikey14,
  monoisotopic_mass). It is used twice:
  1. Every LOTUS ik14 is set to `np_map = 1`. That adds a **+0.12 NP_W** term in the rank 2-25 DocPrior.
  2. It **backfills** lists that still have fewer than 25 entries after dedup, outsiders and alternatives, with ±15 ppm LOTUS structures sorted by
     ppm error.
- It never touches rank 1.
- VT509 and titan carry the same backfill code but do **not** attach the dataset, so for them the backfill is a no-op.
- Expected value is small: a filled slot is worth at most 1/(rank ≥ ~20) for the rare short list.

## 2. Titan (0.487): exact difference from gold

The code is identical. These are the only differences:

| Item | gold | titan | Effect |
|---|---|---|---|
| `APRIOR_KEEP1` (l.98) | True | **False** | APRIOR may change rank 1, except in "protected" lists (lib_max ≥ 0.90, or ExtLib changed the leader) |
| `EXTLIB_TAU` (l.60) | 0.80 | 0.78 | more rank-1 promotions |
| `EXTLIB_TIER2_TAU` (l.61) | 0.72 | 0.70 | more rank-2 hedges |
| `ENABLE_EXTLIB2` (l.66) | False | True | adds Source C `nakhun/casmi26-extlib2` (GNPS2 + MassBank + MSnLib). **No NIST filter is applied to C** |
| `EXTLIB_CROSS_ADDUCT` (l.67) | False | True | the index switches to neutral mass with ±(12 ppm + 2 mDa); a query may match a reference of a compatible adduct (pos {H, NH4, −H2O+H}, neg {−H, formate, acetate}) |
| `NPX_LAM` | 0.38 | 0.35 | the 0.509 value; ranks 2-25 only |
| datasets | lotus-candidates, quantum cache, popwenman v80 (kernel) | **+ takumuhata/casmi26-extlib, + ahmedberatozer/casmi26-v3-models**, godgod3 `scorer-train-v80-1` (dataset copy), no lotus-candidates | Source A is chosen by `sorted(glob('**/ext_meta.parquet'), key=len)[0]`. The shorter `takumuhata/casmi26-extlib` path probably **replaces the GNPS-full rebuild as Source A**. That would lose the `source_library` NIST filter and bring back the legacy extlib of unclear provenance (inference, not verified). The LOTUS backfill and np_map augmentation become no-ops |
| `COMMIT_MODE` | smoke | fast | the commit writes dummy SMILES; the scoring rerun runs everything (same path) |

### What "keep1off" switches off, and the rank-1 evidence

```python
def ap_rerank(candidates, ll, lam=0.5, gamma=1.5, keep1=_AP_KEEP1):
    score = [-gamma * math.log(i + 1) + lam * (v if v is not None else med) for i, v in enumerate(ll)]
    order = sorted(range(len(candidates)), key=lambda i: (-score[i], i))
    if keep1: order = [0] + [i for i in order if i != 0]          # <- the only line titan disables
```

- **Flip threshold.** With keep1 off, the candidate at rank i takes rank 1 when `ll_i − ll_1 > 3·ln i`:
  - rank 2: 2.08 nats;
  - rank 3: 3.30 nats;
  - rank 5: 4.83 nats.

  `ll` is a sum of 4 Bernoulli log-likelihoods, each between −6.9 and 0. One adduct that the model calls unlikely (for example p = 0.12 against
  0.88) is already worth 2 nats. So in every unprotected list where the leader's adduct pattern is mildly "off", the rank-2 or rank-3 candidate
  takes over. Unprotected lists are those with lib_max < 0.90 and no ExtLib promotion. They include the whole "weak group", which holds about 0.127
  of the 0.500 score.
- **Knock-on effects (inferred).** APRIOR runs before UNIQ, NPX, E180X and VT, so rank-1 changes propagate:
  - UNIQ sees new duplicate rank-1 claims.
  - VT's stratum test compares the rank 1 before ExtLib with the rank 1 before UNIQ (`cmp1`). An APRIOR rank-1 flip therefore looks like an
    "ExtLib change". It moves the molecule into VT's active stratum, where VT can also insert at rank 1 (c1 = 1.5).
- **LB evidence about rank-1 rules:**
  - The gold config comment and the vt509-repro write-up say it outright. APRIOR-G is a gated version: a challenger from ranks 2-5 is allowed only
    when the FPNet z-gap is ≤ 0.5, with library-protected leaders. It scored **0.459 against 0.500 (−0.041)**, which the authors read as "about
    nine wrong rank-1 changes among ~125 molecules". Offline it was +0.0024 on held-out data and +0.0082 on the NP examples, with 16 right / 6
    wrong flips. **The offline harness pointed the wrong way.** Their explanation: the stack's leaders carry library, network, neural and mass
    evidence that the adduct or FPNet model does not see.
  - Titan's unlock is **wider** than APRIOR-G (no z-gap gate, any rank) but keeps the same protection. It lost **−0.018 against gold**.
  - At about 128 molecules, one rank-1→2 demotion costs 0.0039. So −0.018 ≈ **4-5 net wrong rank-1 changes**, or 2-3 answers lost entirely.
- **The attribution is confounded.** Titan changed 4 things at once: the APRIOR unlock, ExtLib 0.78/0.70 with C and cross-adduct, Source A probably
  swapped, and NPX 0.35.
  - NPX 0.35 is the 0.509 value and only touches ranks 2-25, so it is about neutral.
  - The ExtLib loosening was only ever "validated" on a synthetic sim (cell 48). Gold itself shipped it **off** ("ablation gate … until ExtLib2 is
    validated"), and a leftover header "(Adduct-Aware ExtLib2 TAU=0.78, K=3)" shows that ozertuu had it on in an earlier version and reverted it.
  - The only one of the four changes with a measured large loss is the APRIOR rank-1 unlock (−0.041 under a stricter gate). So most of the −0.018
    most likely comes from keep1off. The ExtLib loosening may have added or subtracted about 1 molecule.
  - The parent `rajrajak99/casmi26-apex-v2335-fused-titan-514` ("514" is a title target; it has no verified score) is not available locally. If it
    had keep1 on and the rest as in titan and really scored about 0.512-0.514, then keep1off alone cost about 0.025 (≈ 6 rank-1 demotions).
- **The pattern across the board (every unlock of rank 1 by a secondary prior loses):**

| Change | LB effect |
|---|---|
| APRIOR-G | −0.041 |
| APRIOR keep1off (titan, confounded) | −0.018 |
| RR8 isomer LGBM | −0.020 |
| DreaMS-analog rerank | −0.028 |
| Neural rank-1 weight 0.5 / 1.0 | −0.029 / −0.118 |

  Every *winning* post-hoc layer in the 0.487 → 0.509 climb either **locks rank 1** (D-L1, P5, FR, APRIOR, DocPrior, dual-sync) or moves it only
  on **strong spectral evidence**:
  - ExtLib cos ≥ 0.80;
  - test-network consensus;
  - UNIQ duplicate resolution;
  - VT with a 1.5 SD margin;
  - NPX p < 0.02 with a table NP;
  - E180X tier A.

## 3. Scorer models and overlays

| Asset | Role in gold / titan |
|---|---|
| `sanpier/casmi-spectrum-model-v1` | public spectrum↔candidate scorer (SHA-pinned bundle); 50 % of the neural z-blend |
| `popwenman/casmi26-scorer-train-v80` (gold, kernel output) / `godgod3/casmi26-scorer-train-v80-1` (titan, dataset copy) | second scorer ("ours"), the other 50 %; picked by the path substring `casmi26-scorer-train-v80` |
| `bgunshui/casmi26-scorer-v2-model` | VT top-40 neural rerank, weight 0.125 (and a lower-priority fallback for "ours") |
| `ishankarnick/casmi-scorer-x1full` | VT top-40 neural rerank, weight 0.375 (trained by the VT author on train.parquet with the public scorer code) |
| `ahmedberatozer/casmi26-v3-models` | casmi v3 code + FPNet A/B: PubChem channel (frozen), UNIQ FP runner, VT runner. Gold gets it from the copy inside `attributed-v4g`; titan also mounts it directly (redundant) |
| `dmitriigluzdov/casmi26-fold-safe-fpnet` | `fpnet_fold0.pt`, third FPNet for UNIQ FP and VT |
| `taeyangg4/casmi26-fr3to25-clean` | FRNet fragment-graph reranker (ranks 3-25) |
| `ishankarnick/casmi26-vt0`, `casmi26-vtlp` | 47.7M virtual structures with transform masks; learned route prior `vt_lp_e1.npy` |
| ExtLib sources | A `taeyangg4/casmi26-extlib-gnps-full` (GNPS/MassBank/MoNA/MSnLib rebuild, `source_library` column, NIST rows dropped); B `samartalwar/…massbankharmonized` (minus `is_casmi_subset`); C `nakhun/casmi26-extlib2` (titan only, no NIST filter); `takumuhata/casmi26-extlib` (titan only, legacy, provenance unclear, probably shadows A by path length) |

## 4. Unique to gold / unique to titan / shared with the 0.509 virtual-tier notebook

| Component | gold 0.505 | titan 0.487 | VT509 0.509 |
|---|---|---|---|
| Frozen 0.465, v1 + v80 50/50 z-blend, CUSTOM 0.25/0.75, parallax physical on V2 → Variant M, DocPrior 0.12/0.12/0.12 at gate 0.78, K14 dedup + outsider fill | yes | yes | yes (shared) |
| v8 mass prior + mass rank-1 rule (5 ppm / 3 ppm, lib < 0.9) | yes | yes | yes (shared) |
| N-1c, [M+H]+/[M-H]- only, no shield, `cos⁴` | — | — | **yes** |
| **Omni-adduct N-1c + lib ≥ 0.9 rank-1 shield + `cos⁴(1+lib_max)` + mass guard** | **gold only** | inherited | — |
| D-L1 (train anchors, edit-mass, 2-step, lock1) | yes (separate cell) | yes | yes (arm D) |
| **Dual-mode [M+H]+/[M-H]- neutral-mass sync, ranks 2-25** | **gold only** | inherited | — |
| ExtLib A+B, 0.80 / 0.72 tier-2, NIST drop, K14 identity, exact-mass gate | yes (15 ppm gate) | 0.78 / 0.70 | yes (10 ppm / 3 mDa gate) |
| **ExtLib2 Source C + cross-adduct neutral-mass matching** | code present, **off** | **on** | — |
| **LOTUS candidates: backfill ±15 ppm + np_map augmentation** | **gold only** (dataset attached) | code only, no data | code only, no data |
| P5 → FR 3-25 | yes | yes | yes |
| APRIOR λ 0.5 γ 1.5 | KEEP1=True | **KEEP1=False** | KEEP1=True |
| UNIQ 1.1 | yes | yes | yes |
| NPX | λ **0.38** | λ 0.35 | λ 0.35 |
| E180X (tier A all ranks, tier B 2-25) | yes (+ unused `_EX_COMMON_MIN`) | yes | yes |
| VT tier (identical `VT_RULE` and `VT_CFG`) | yes | yes | **origin** |
| Dead or cosmetic code: CES-FSE, TAP-SV, quantum linalg cache, simulation figures | gold (inherited by titan) | inherited | — |

**Net reading.** VT509 is 0.505 stack + VT = 0.509. Gold is the same stack + VT + the gold-only layers = 0.505. So gold's own additions are
**net −0.004, about one molecule**. The gold-only layers are the omni N-1c with shield, dual-mode sync, LOTUS, NPX 0.38 and the 15 ppm gate. This
is within rerun noise (±0.002) plus one molecule, so none of them is a proven win. Titan's additions are net −0.018 against gold.

## 5. Biggest-ticket items we lack (ranked by stated or inferred LB impact on these public stacks)

Our pipeline (0.366) has none of the post-base layers below. Most of our gap is the base itself: the frozen 0.465 has candidate generation, the
documentation prior and the gated merge. That is covered in the earlier reports. Among layers on top of a base, in order of impact:

1. **Rank-1 discipline as an architectural rule** (−0.02 to −0.04 each time it is broken).
   - Every secondary prior should re-order **only ranks 2-25**. Rank 1 moves only on strong, independent spectral evidence. Our stage-2 LambdaRank
     moves rank 1 freely, and this is the most consistent board-measured effect in the whole lineage.
   - The offline harness of the APRIOR authors approved the rank-1 unlock (+0.0024 offline, 16/6 right/wrong flips), and it lost 0.041 on the
     board. **Do not trust offline gains for rank-1 rules.**
   - Implementation: put a `keep1` lock on every reranker, and write a whitelist of what may change rank 1.
2. **External-library rank-1 overlay with a tier-2 hedge** (+0.013 total: on/off 0.007, threshold 0.85 → 0.80 +0.006, tier-2 hedge about +0.002).
   - The rule: lib_max < 0.9, precursor ±(10 ppm + 2 mDa), sqrt cosine at 0.015 Da with ≥4 matched peaks, exact-mass check ≤10 ppm.
   - cos ≥ 0.80: the hit goes to rank 1 (insert it if absent) and the old leader to rank 2.
   - 0.72 ≤ cos < 0.80: the hit goes to rank 2.
   - A *strict* overlay (cos ≥ 0.95) scored as badly as none: timsTOF test spectra match references at lower cosines than references match each
     other.
3. **Within-test molecular network N-1c + D-L1** (+0.005: 0.490 → 0.495; earlier +0.005: 0.487 → 0.492).
   - Graph: modified cosine ≥ 0.6 with ≥6 matches. Candidate score: `z(−ln rank) + 0.35·z(Σ cos⁴·Σ p_j·Tanimoto)`.
   - D-L1 adds 5 train-structure anchors and a ×0.5 weight on edges whose Δm is not a known edit, and locks rank 1.
   - CPU only, and it uses only test and train data, so it is eligible.
4. **NPX + E180X** (+0.005 together: 0.500 → 0.505; E180X alone +0.001/0).
   - NPX: an NP-vs-enveda-180 LightGBM on Morgan counts + descriptors, trained in-kernel. It re-orders ranks 2-25 by `−1.5 ln r + 0.35·logit`.
   - NPX rank-1 gate: p_lead < 0.02, the leader not in any NP table, and a table NP with p > 0.6 at ranks 2-5.
   - E180X: sink enveda-180 non-NP structures, rank 1 included.
   - Cheap to build, and it fits our class-3 / NP problem directly.
5. **VT virtual one-step-derivative tier** (+0.004 on 0.505; +0.008 on the 0.492 lineage).
   - Every one-step `derive` product of the 710k pool is scored with FPNet z inside a −3.0..+4.6 ppm window, plus a learned route prior.
   - Insert at rank 1 only with a 1.5 SD margin over the leader. Otherwise insert with a margin of 1.0, then fill ranks 3-10.
   - Only on molecules with lib ≥ 0.825, an ExtLib change or a negative spectrum.
   - This is the only layer that adds new structures (the novel class, weight 0.52). Heavy: 47.7M rows.
   - A pool-scale version of our generator would be the analogue.

   ```python
   c = rule.get('c1', rule['c']) if not out else rule['c']          # 1.5 for the rank-1 slot, 1.0 below
   if j < len(new) and n < rule['kmax'] and (i >= len(L) or new[j][1] > tz[i] + c): out.append(new[j][0])
   ```
6. **APRIOR adduct-pattern prior, ranks 2-25 only** (+0.003).
   - 4 LightGBM classifiers predict P(observed as [M+H]+ / [M-H]- / formate / Na) from structure. Train them on enveda-180, the test's own
     timsTOF campaign.
   - Re-order by `−1.5 ln r + 0.5·ll(observed adduct set)`, keep1 = True.
   - Cheap and eligible.
7. **UNIQ test-set uniqueness** (part of +0.003 with APRIOR): a structure that is rank 1 for several molecules goes to the best-matching molecule;
   the losers swap ranks 1↔2. Cheap; it needs our FP model as the tie-breaker.
8. **P5 tail + FR 3-25 learned fragment reranker** (+0.003 together, locked ranks 1-2).
   - P5: insert new analog-derived candidates into ranks 3-25.
   - FR: re-order ranks 3-25 with a fragment-graph GNN at `−rank + 3·z`.
9. **Second scorer z-blend + leader-safe fusion** (0.465 → 0.472 → 0.480): w_top 0.25 at rank 1, w_mid 0.75 for ranks 2-25. Partly covered by our
   existing plan.
10. **Unmeasured gold-only ideas, cheap to try in our own harness but no proven LB value:**
    - dual-mode neutral-mass sync: demote candidates more than 3 ppm from the averaged [M+H]+/[M-H]- neutral mass, ranks 2-25;
    - the mass rank-1 rule: a leader more than 5 ppm off a −1.5 ppm centre yields to a ≤3 ppm rank 2-3 (lib < 0.9);
    - omni-adduct network edges with a lib ≥ 0.9 shield;
    - LOTUS ±15 ppm backfill.

    Gold carries all of them and scored 0.004 *below* VT509, which has none of them.

**Compliance notes.**

- Titan's Source C has no NIST filter, and a probable takumuhata Source A would also slip past the NIST filter. Both are risky under host rule
  750330.
- VT, the v80/x1full scorers and the FRNet weights are third-party datasets. Most have public code, but before reuse for a prize submission each one
  needs a build-code check.
