# Public 0.509 notebooks: "virtual NP tier" stack, layer by layer (snapshot 2026-11-24)

Sources (read only, nothing run):
- `research/public_nb/2026-11-24/casmi26-beyond-the-database-virtual-np-tier/` (mizeroluckygall, a re-explained copy of
  ishankarnick's "casmi26-lb-0-509-47-7m-virtual-natural-products")
- `research/public_nb/2026-11-24/casmi26-vt509-repro/` (xinghe0124, the original ishankarnick notebook with all the upstream
  write-ups kept: 0.484 → 0.495 → 0.498 → 0.500 → 0.505 → 0.509 tables)

Embedded sources were decoded for this analysis (the `MODULES[...]` strings, `_physical`, `_post`, `_RR8_*`, `_P5_RUNNER`,
`_UNIQ_FP_RUNNER`, and the base64 `_VT_FILES`: `vt_core.py`, `vt_runner.py`, `vt_kit_features.py`, `vt_kit_model.py`).
Both notebooks were saved in `COMMIT_MODE='fast'`, so **no hidden-test output was saved**: per-layer counts of changed
lists and rank-1 moves on the hidden test are **not available**. All LB numbers below are the authors' own submission
tables quoted in the markdown.

What was already known (see `public_notebooks_findings.md`, `public_notebooks_1110_top.md`): the frozen 0.465 core,
leader-safe RRF fusion (w_top 0.25 / w_mid 0.75, offset 3), PubChem documentation prior, gated PubChem merge,
metric-exact dedup, the external-library rank-1 overlay at TAU 0.80, the N-1c test-set network (λ 0.35), the second
neural scorer, and the RR3/RR8/NX isomer rerankers (which lose). Everything marked **NEW** below is not in those files.

---

## 0. Lineage and LB contribution of each layer (authors' own submissions, public LB ~125 molecules, 1 rank-2→1 ≈ 0.004)

| step | layer added | LB | Δ |
|---|---|---:|---:|
| Gluzdov frozen pipeline (E006 + Özer engines + PubChem channel + GLACIER/ICEBERG) | base | 0.465 | |
| + neural RRF w 0.25 (Saner Turhaner v1 scorer) | | 0.466 | +0.001 |
| + leader-safe V2 (ranks 2-25 at 0.50) | | 0.468 | +0.002 |
| + ranks 2-25 at 0.75 | | 0.472 | +0.004 |
| + fragment-check leader moves taken from the V2 order, old leader pinned at 2 (busyaprime m1) | | 0.477 | +0.005 |
| + doc prior on ranks 2-25 + InChIKey14 dedup + outsider fill (Baidalin midx) | | 0.479 | +0.002 |
| + second scorer z-average (bgunshui 480) | | 0.480 | +0.001 |
| + **mass prior** (romanrozen v8 `V8='MASS'`, popwenman Gold Apex V22) | | 0.481 | **0.000** (MASS vs BASE both 0.481) |
| + ext-lib overlay, TAU 0.85→0.80 (ozertuu / guhongbin) | | 0.484 | +0.006 (TAU 0.85: 0.478) |
| + popwenman v80 as the second scorer (guhongbin v589) | | 0.487 | +0.003 |
| taeyangg4: ext-lib rebuilt with provenance (`casmi26-extlib-gnps-full`) | | 0.487 | 0.000 |
| taeyangg4: **FR 3-25** learned fragment re-ranker | NEW | 0.488 | +0.001 |
| taeyangg4: **P5 tail** (Engine-1 rerun, new candidates at ranks 3-25) | NEW | 0.490 | +0.002 |
| taeyangg4: N-1c network λ 0.35 before the overlay | | 0.494 | +0.004 |
| taeyangg4: **network variant D-L1** | NEW | 0.495 | +0.001 |
| goodpjw2008: **UNIQ 1.0/1.1** + **overlay checks** (ik14 identity, mass check, rank-2 hedge 0.72-0.80) | NEW | 0.495 | 0.000 |
| goodpjw2008: + **APRIOR** (ranks 2-25 only) | NEW | 0.498 | +0.003 |
| Arsokan: **FR moved after P5** | NEW | 0.500 | +0.002 (+0.001 on the 0.495 base) |
| kozykappa: **NPX + E180X** | NEW | 0.505 | +0.005 (combined; no split published) |
| ishankarnick: **virtual NP tier (casmi26-vt0)** | NEW | **0.509** | **+0.004** |

Ablations / negatives quoted in the notebooks (NEW unless noted):
- Ext-lib overlay OFF: 0.495 → 0.488 (−0.007). "Strict" overlay (cos ≥ 0.95, or ≥ 0.90 with 8 peaks): 0.489, as bad as off.
  Their offline holdout said 9/11 promotions at cos 0.80-0.95 were wrong; the board disagrees (timsTOF test spectra match
  library spectra of the same structure at lower cosine than library-vs-library).
- APRIOR allowed to change rank 1 (APRIOR-G): 0.498 → **0.459** (−0.039, ≈ 9 wrong leaders). APRIOR λ 0.75: 0.499 (−0.001).
- FR re-tuning (W 2/5, ranks 3-10, past 25): ±0.001. More P5 parents / neighbour parents: 0.496 both.
- UNIQ alone (several margins): 0.495, no change at three decimals.
- Enveda-180 reference overlay (3,719 Zenodo structures not in train): 0.490 → 0.490. Extlib "plus" 1,653 rows: no change.
- E180X on the 0.492 lineage with APRIOR + tier: 0.501 → 0.501 (so NPX probably carries most of the +0.005; inferred).
- VT tier on other bases: l4 λ0.35 (0.492 lineage) 0.492 → 0.500 (+0.008); same without ExtLib 0.485 → 0.493 (+0.008);
  taeyangg4 0.495 → 0.497; 0.500 APRIOR stack → 0.501; 0.505 → 0.509.
- VT author's "weak group" probes (no library match > 0.825, no ExtLib change, positive spectra only; holds 0.127 of the
  0.500 score): reversing those lists 0.127 → 0.006 (answer is at rank 1 or absent in that group); re-ranking by DreaMS
  train analogs 0.500 → 0.472 (0.423 at 2× weight); the tier's own top 25 there scored 0.000 (and 0.024 outside it);
  ordering the tier by network neighbours or a LOTUS taxonomy prior: 0.000.
- Older (busyaprime/alexchilton): rank-1 neural weight 0.50 → 0.448, 1.00 → 0.359; RR8 isomer reranker −0.020; NX −0.058;
  long-trained neural model instead of v1 −0.019; own retrained FPNet (+26.5 % offline Tanimoto) lost 0.013-0.038 in 7/7 swaps.

---

## 1. Execution order (both notebooks run the identical code; see §4)

### L1 Base run: frozen 0.465 pipeline (cell 9, `run_public_pipeline()`)
- The full Gluzdov 0.465 notebook is embedded byte-for-byte (`FROZEN_B64`, ~0.5 MB, SHA-checked; identical md5 in both
  notebooks). It is executed in a subprocess with Saner Turhaner's six helper modules plus Roman Rozen's `consensus.py`
  and `outsiders.py`.
- Models/data it loads: `dmitriigluzdov/casmi26-attributed-v4g-reproduction-assets` (Özer's `casmi` package/engines,
  ranker_*.pkl, fpnet_*.pt "v3 models", 710,701-structure candidate pool `pool_meta.parquet`/`pool_fp.npy`/`fp_bits.npy`
  from train + COCONUT + LOTUS, ICEBERG/GLACIER), `casmi26-fold-safe-fpnet` (fpnet_fold0.pt), `pubchem-popularity-prior`,
  `natural-product-knowledge-table`, `natural-product-panel-benchmark`. Engine 1 includes the analog `generate` step
  (6 parents, cap 150, public `derive.py` transforms); Engine 2 and the PubChem channel are fused by the frozen code.
- **Neural scorers in the base**: `_swap_to_ours()` picks the attached `final_model.pt` whose path contains
  `scorer-train-v80` (popwenman's kernel output). `score_final_lists()` runs twice, public `sanpier/casmi-spectrum-model-v1`
  and v80, and combines them per molecule:
  ```python
  _a['neural_score'] = 0.5 * _z(_a['neural_score']) + 0.5 * _z(_b['neural_score'])   # z within molecule
  ```
  `bgunshui/casmi26-scorer-v2-model` and `ishankarnick/casmi-scorer-x1full` are explicitly **excluded** from the base
  (`_hits = [h for h in _hits if 'casmi-scorer-x1full' not in str(h)]`); they are used only by the VT tier (L13).
- Outsiders: up to 20 per molecule (fusion overflow, Engine 2, main-engine tail, PubChem channel) are scored too.
- Consensus (`consensus.py`): `1/(3+b) + w/(3+n)`, w_top 0.25 at rank 1, w_mid 0.75 on ranks 2-25, rescue 0
  (writes `variants/submission_V2.csv` (0.25/0.50) and `submission_CUSTOM.csv` (0.25/0.75)).

### L2 Fragment check ("Spectral Parallax", cell 10) on the **V2** order
Untrained MetFrag-lite (`frag_rescore.py`, ≤2-bond cuts): rank-1 move only when lib < 0.87, ≥ 3 usable spectra, a
same-formula candidate from ranks 2-6 explains clearly more intensity, has a better neural rank and has engine/forward-model
support (shields `margin ≥ 0.095, votes ≥ 0.75, nmargin ≥ 0.23, depth ≤ 6`); plus ≤ 2 adjacent swaps in 2-11 and one
same-formula outsider at rank 25. Provenance re-ranker attached but `PROVENANCE=False`.

### L3 Mass prior table (cell 14) — timsTOF centre −1.5 ppm (romanrozen v8)
```python
MASS_CENTER, MASS_FREE, MASS_FULL, MASS_W = -1.5, 3.0, 8.0, 0.15
ppm = (exact_mass - nm) / nm * 1e6          # nm = median over the molecule's spectra of precursor_mz - adduct
d = abs(ppm - MASS_CENTER)
if d > MASS_FREE: pen = -MASS_W * min(1.0, (d - MASS_FREE) / (MASS_FULL - MASS_FREE))
```
Used only as an additive term on ranks 2-25 inside the L4 merge. LB value: 0 (MASS vs BASE both 0.481).

### L4 Variant-M merge + documentation prior + dedup (cell 15)
- Rank 1: if the fragment check moved the V2 leader (`p[0] != v[0]`), its leader goes to 1 and the old V2 leader is
  pinned at 2 (`PIN_OLD_LEADER`); otherwise the CUSTOM (0.75) leader.
- Ranks 2-25 re-sorted by
  ```python
  1/(3+br) + 0.75/(3+nr) + POP_W*(pop/20) + (SPEC_W if lib_max >= 0.78 else 0)*spec_lib_flag + NP_W*np_flag + mass_pen
  # POP_W = SPEC_W = NP_W = 0.12 ; pop from pool_popularity.csv ; np = coconut|lotus|src_natural_product
  ```
- Metric-exact dedup (stereo removed, tautomer canonical, InChIKey14), backfill from CUSTOM/V2, then scored outsiders,
  then LOTUS structures within ±15 ppm.

### L5 Mass rank-1 rule (cell 17)
```python
if lib_max < 0.9 and abs(ppm[leader] - (-1.5)) > 5.0:
    first of ranks 2-3 with abs(ppm - (-1.5)) <= 3.0 becomes rank 1, old leader -> rank 2
```
RR8 isomer reranker present but off (`V8='MASS'`; 'RR'/'BOTH' scored 0.460/0.461).

### L6 Test-set network N-1c λ 0.35, variant D-L1 (cell 19) — NEW: D-L1
- Edges: same-adduct modified cosine ≥ 0.6 with ≥ 6 matched peaks (0.0101 Da, sqrt intensities, top 120 peaks).
- Score: Σ_neighbours cos⁴ · Σ_top5 (1/rank normalised) · Tanimoto(Morgan r2 2048); list re-sorted by
  `z(-ln rank) + 0.35·z(score)`. **The plain N-1c step can move rank 1 (no library gate).**
- D-L1 adds (A) up to 5 known-structure nodes per query from consensus spectra of `train.parquet` (K 5, M 100 exact
  checks, 8 rows merged per (ik14, adduct)), (B) edge weight ×0.5 when the precursor difference is not one of 23 edit
  masses (2.016, 14.016, 15.011, 15.995, 18.011, 28.031, … 162.053, 176.032, 176.047), (C) two propagation steps; the
  plain-N-1c leader is locked at rank 1, so D-L1 only reorders ranks 2-25. 1,800 s budget, memory guard.
- LB: +0.004 (network) + 0.001 (D-L1).

### L7 External spectral-library overlay (cell 21) — NEW: provenance rebuild, NIST drop, mass check, tier-2 hedge
- Libraries: `taeyangg4/casmi26-extlib-gnps-full` (198,581 spectra / 147,414 structures; 194,652 from GNPS
  MULTIPLEX-SYNTHESIS-LIBRARY-ALL + GNPS/MassBank/MoNA/MSnLib/MS2DeepScore/MassSpecGym; rows with `source_library`
  containing "NIST" dropped on load = 117 GNPS-NIST14-MATCHES rows) + `samartalwar` MassBank harmonized
  (minus `is_casmi_subset`).
- Match: same polarity, precursor within `10 ppm + 0.002 Da`, greedy sqrt-intensity cosine at 0.015 Da, ≥ 4 peaks.
- Rule (skipped when pipeline `lib_max ≥ 0.90`; first row of evidence used):
  ```python
  if cos >= 0.80 and mass_ok:   matched structure -> rank 1 (moved by ik14 if present, else inserted)
  elif cos >= 0.72 and mass_ok: matched structure -> rank 2, pipeline rank 1 kept      # tier-2 hedge
  mass_ok = abs(ExactMolWt(match) - median_neutral_mass) <= max(0.003, 10e-6 * M)
  ```
- LB: worth +0.007 (off: 0.488). Saves `submission_pre_apex_extlib.csv`, which L13 later reads to define its stratum.

### L8 P5 tail (cell 25) — NEW
- Reruns Engine 1 of the frozen pipeline alone in a subprocess (frozen cells 2-38 without Engine 2 / PubChem, then cell 39),
  with one change: the analog list handed to `Engine.generate` is "transformable first" (analogs whose mass gap to the
  query matches a transform combination go first; `gen_n_analog` 6 and `gen_max_total` 150 unchanged).
- Inserts only rows generated from parents the original run did **not** use, at tail rank
  `2 + position among Engine-1 rows not in the final top 2`, only if ≤ 25 and the ik14 is new. Ranks 1-2 byte-identical,
  parent order preserved. Budget 5,400 s, session guard 8.6 h. LB +0.002.

### L9 FR 3-25 learned fragment re-ranker (cell 27), now after P5 — NEW
- FRNet = agentili's public architecture (`model.py`, `fragfeat.py`) with taeyangg4's own weights
  (`taeyangg4/casmi26-fr3to25-clean/fr_model.pt`, trained on train with negatives from public structure DBs).
- Per list: z-score FR score over the whole list; ranks 3..n re-sorted by `key = -rank + 3.0 * z`
  (`_F3_W = 3.0`, `_F3_KEEP = 2`, ≥ 3 merged peaks, CPU fp32, 2,400 s, skipped past 8.2 h). Nothing added/dropped.
- LB +0.001 (before P5) and +0.001-0.002 more when moved after P5.

### L10 APRIOR adduct-pattern prior (cell 29) — NEW
- Trains in the scoring rerun: 60,000 enveda-180 molecules, one LightGBM per observed adduct
  (`[M+H]+, [M-H]-, [M+CH2O2-H]-, [M+Na]+`, label rates 0.93/0.38/0.06/0.06), 300 trees, lr 0.05, 63 leaves.
  Features (1,057): Morgan **count** r2 1024 + 22 acid/base SMARTS counts + 11 descriptors. Held-out AUC
  [M-H]- 0.946, formate 0.903, [M+H]+ 0.824, [M+Na]+ 0.751.
- Score and order (rank 1 locked, `_AP_KEEP1=True`):
  ```python
  ll(s) = sum_a y_a*ln p_a(s) + (1-y_a)*ln(1-p_a(s))      # p clipped to [1e-3, 1-1e-3]; y = adducts seen in test.parquet
  key   = -1.5*ln(rank) + 0.5*ll                          # missing ll -> list median
  ```
  λ 0.5 because on the 250 NP examples the log-likelihood gaps are over-confident. Absence of an adduct is soft
  evidence (the test keeps ~half of each molecule's spectra). LB +0.003; with rank-1 changes −0.039.

### L11 UNIQ: one structure per molecule (cell 31) — NEW
- For an ik14 that is rank 1 of ≥ 2 molecules: e(m,X) = best same-adduct cosine between m's spectra and X's
  reference spectra in train (0.01 Da bins ±1, sqrt, one-to-one, ≥ 4 peaks, ≤ 48 refs). Owner = max e if
  `e_owner ≥ 0.60`; every other claimant with `e_owner − e ≥ 0.05` swaps ranks 1↔2. No references → FPNet fallback
  `g = z(f·z of X) − max z(other candidates)` over the ±10 ppm pool window, δ 0.0 (every group decided). 3 rounds.
- SINK: an X with a unique owner at `e ≥ 0.85` is sent to the end of other lists where it sits at 2-25 (δ 0.10).
- LB 0.000 alone; kept. It runs after APRIOR, so a demoted leader's replacement is APRIOR's rank 2.

### L12a NPX natural-product likeness (cell 33) — NEW
- LightGBM (300 trees) on 25,000 NPs (COCONUT/LOTUS/NPAtlas from `natural_products.parquet`) vs 25,000 enveda-180
  structures not in any NP table; stereo-free features (Morgan count r2 1024 + 19 descriptors: Fsp3, ring counts,
  N/O per heavy atom, halogens, chiral-centre count, …). The 250 `enveda-np-examples` are excluded from training.
- Gate: holdout AUC ≥ 0.9 **and** median p on the 250 NP examples ≥ 0.6, else no-op.
- Order:
  ```python
  ranks 2-25: key = -1.5*ln(rank) + 0.35*clip(logit p_np, -4, 4)
  rank 1: if p_np(leader) < 0.02 and leader not in NP table and a table NP with p_np > 0.6 is in ranks 2-5:
          that NP -> rank 1, old leader -> rank 2
  ```

### L12b E180X demotion of enveda-180 synthetic structures (cell 35) — NEW
- Tier A = enveda-180 ik14s minus NP keys (pool `src ≥ 2` COCONUT keys ∪ `natural_products.parquet` ik14/scorer_key):
  moved to the end of the list **at every rank including rank 1**. Tier B = other train-only (non-enveda-180, non-NP-example)
  structures that are not NPs: moved to the end from ranks 2-25 only. Stable order; nothing dropped.
- Rationale: enveda-180 holds 4 of 151,885 LOTUS NPs and none of the 250 NP examples; promoting enveda-180 matches had
  lost before (flexonafft 0.492 → 0.478). LB: E180X alone 0.000 on the 0.492 lineage; NPX+E180X +0.005 on 0.500.

### L13 Virtual natural-product tier (cell 37, `casmi26-vt0` / `casmi26-vtlp` / `casmi-scorer-x1full`) — NEW, the 0.509 step
**Tier construction (offline, not in the notebook).** All 710,701 pool structures (train + COCONUT + LOTUS, Özer's pool)
run through the **45 single-step transforms of the pipeline's own `derive.py`** (±CH2, ±OH/O, ±acetyl, ±sugar, ±double
bond, …); products already in the pool are removed → **47.7 M** structures, mass-sorted. Files: `vt_mass/off/smiles.npy`
(PubChem-tier layout), `vt_npar` (number of pool parents yielding the row), `vt_tfmask` (bit t = produced by transform t),
`vt_pc` (also in PubChem), `vt_tf_names.json`. `vtlp/vt_lp_e1.npy` = one float16 per row, a **learned "is this a real,
reported structure" log-odds**, trained leave-one-out on the pool. 45 per-transform log-odds are hard-coded in
`vt_runner.py` (`TF_LOGODDS`, −3.66 … +4.18) but unused in this config.

**Scoring per molecule (subprocess, CPU, `fork` pool over all cores, 6,000 s budget, stops before 8.75 h):**
1. FPNet logits exactly like the PubChem channel: bank = the 2 v3 `fpnet_*.pt` + `fpnet_fold0.pt`;
   `z = 1.5 * 0.5 * (mean over single spectra + mean over per-polarity merged spectra)`.
2. Window: tier rows with `-3.0 ≤ (target − m)/m·1e6 ≤ +4.6` ppm (target = median neutral mass); median ≈ 2,800 rows.
3. Every row: `fz = fp[bits] · z`; `s = (fz − mean_window)/sd_window + 0.25 · lp` (`W_TF = W_NP = 0`, `W_LP = 0.25`).
4. Walk down s, compute the metric key, drop pool keys and duplicates, keep K = 50.
5. Neural re-order of the first 40 (`NEURAL_K`): `comb = s + 0.125·z(scorer-v2) + 0.375·z(x1full)` (z within the 40;
   both use the public kit architecture, Morgan r2 2048 on stereo-free tautomer-canonical SMILES, spectrum mean of
   up to 64 spectra). **Each candidate keeps its own s for the merge test** — the reorder only changes which candidate is
   tried first ("scorer preference AND high f·z", chosen on a "specbench" simulation).

**Gating (stratum `'notrestpos'`) — counter-intuitive, important:**
```python
restpos = {m : lib_max(m) < 0.825 and rank1_unchanged_by_ExtLib(m) and all spectra positive}
strat   = all_molecules - restpos      # the tier acts ONLY where lib_max >= 0.825, ExtLib changed rank 1, or any negative spectrum
```
Rank 1 "unchanged by ExtLib" is compared against `submission_pre_uniq.csv` (`cmp1`), so a UNIQ swap is not mistaken for an
ExtLib change. The weak group (restpos) is left alone because every probe there scored 0.

**Merge rule (`vt_core.merge`, `VT_RULE = {'mode':'score','c':1.0,'c1':1.5,'pmin':1,'kmax':10,'fill':[3,8],'cmp1':True}`):**
```python
tz_i = (fz(pipeline answer i) - window_mean) / window_sd        # pipeline answers get only z(f.z), no prior; no fp -> -50
# walk both lists; at each output slot:
c = 1.5 if slot == 1 else 1.0
if n_inserted < 10 and s_new[j] > tz[i] + c:  out.append(new[j]); j += 1     # virtual goes in front of pipeline answer i
else:                                         out.append(L[i]);   i += 1
# then 'fill' [3, 8]: the first 8 virtual candidates not already above are placed as a block starting right after the
# pipeline's own ranks 1-2 (wherever those ended up); everything else follows; cut at 25
```
So in every stratum list that gets scored, ranks 3-10 become virtual candidates (the pipeline's old ranks 3-10 drop to
11-18 and its old 18-25 fall off), and a virtual structure takes rank 1 only if its z(f·z)+0.25·lp beats the leader's
z(f·z) by more than 1.5. The cell must run last (NPX after it pushed most inserts down in a local check).
Rank-1 counts on the hidden test are not published; the cell prints them (`first insert at rank 1: …, 2-5: …`) only in
the hidden run. Commit smoke: 12/12 molecules scored, first insert at ranks 2-5 in every one.
LB: +0.004 on 0.505; +0.008 on the 0.492 lineage; NB/TAX/neighbour variants of the same cell are present but off.

---

## 2. Rank-1 merge rules, in order (what can still change rank 1)

| layer | can change rank 1? | condition |
|---|---|---|
| L1 consensus | yes | `1/(3+b) + 0.25/(3+n)`: neural can only take the lead if the leader is neural rank ≥ 18-ish and runner-up is the neural favourite |
| L2+L4 fragment check | yes | lib < 0.87, ≥ 3 spectra, same-formula from ranks 2-6, five shields; old leader pinned at 2 |
| L5 mass rule | yes | lib < 0.9, leader > 5 ppm from −1.5, rank 2-3 within 3 ppm |
| L6 network | yes (plain N-1c step, ungated) | λ 0.35 z-sum; D-L1 itself locked to the N-1c leader |
| L7 ext-lib | yes | lib_max < 0.90, cos ≥ 0.80, ≥ 4 peaks, mass check; 0.72-0.80 → rank 2 |
| L8 P5, L9 FR, L10 APRIOR | no | ranks 1-2 (P5, FR) or 1 (APRIOR) locked |
| L11 UNIQ | yes (swap 1↔2) | duplicate leader across molecules, loses by ref cosine (δ 0.05) or FPNet gap |
| L12a NPX | yes (swap) | leader p_np < 0.02 and not tabled, tabled NP with p > 0.6 in ranks 2-5 |
| L12b E180X | yes | leader is an enveda-180 non-NP structure → sent to the end |
| L13 VT | yes | in stratum only, virtual s > leader z(f·z) + 1.5 |

Every rule that moved rank 1 on a learned score without a hard evidence gate lost on the board (APRIOR-G −0.039, RR8
−0.020, NX −0.058, neural rank-1 weight 0.5 −0.024). The surviving rank-1 movers are evidence-gated (library cosine,
mass error, identity conflicts, hard NP/synthetic flags) or use a big margin (VT c1 = 1.5 SD).

---

## 3. Data/model inventory

| asset | used by |
|---|---|
| `dmitriigluzdov/casmi26-attributed-v4g-reproduction-assets` (casmi engines, v3 FPNets, ranker_0.pkl, pool, ICEBERG/GLACIER) | L1, L8, L13 (casmi package + 2 FPNets + pool) |
| `dmitriigluzdov/casmi26-fold-safe-fpnet` (fpnet_fold0.pt) | L1 PubChem channel, L11 FP fallback, L13 |
| `dmitriigluzdov/…pubchem-popularity-prior` (`pool_popularity.csv`) | L1, L4 doc prior |
| `dmitriigluzdov/…natural-product-knowledge-table` (`natural_products.parquet`), `…panel-benchmark` | L1, L12a, L12b |
| `sanpier/casmi-spectrum-model-v1` + kernel `popwenman/casmi26-scorer-train-v80` | L1 neural fusion (0.5/0.5 z) |
| `bgunshui/casmi26-scorer-v2-model`, `ishankarnick/casmi-scorer-x1full` | L13 only (0.125 / 0.375) |
| `ishankarnick/casmi26-vt0`, `ishankarnick/casmi26-vtlp` | L13 |
| `taeyangg4/casmi26-extlib-gnps-full`, `samartalwar/…massbankharmonized` | L7 |
| `taeyangg4/casmi26-fr3to25-clean` | L9 |
| `sanpier/catalogue-experiment-saner` | attached, not read |
| train.parquet (enveda-180, NP examples, other libs) | L6 (D-L1 nodes), L10, L11, L12a/b |

---

## 4. vt509-repro vs beyond-the-database: no functional difference

- Same 24 code cells in the same order; all embedded sources (8 `MODULES`, `_physical`, `_post`, `_PUBLIC_RERANKER`,
  `_RR8_*`, `_P5_RUNNER`, `_UNIQ_FP_RUNNER`, the 4 `_VT_FILES`) are byte-identical; `FROZEN_B64` has the same md5;
  `kernel-metadata.json` lists the same 15 datasets and the same v80 kernel source.
- The only code-cell differences are comments: mojibake in vt509-repro's box-drawing characters and en-dashes (encoding),
  and one stale comment in the ext-lib cell ("cosine >= 0.85" in vt509-repro vs "TAU (0.80)" in beyond-the-database;
  the executed value is `TAU = 0.80` in both).
- Differences are in markdown only: vt509-repro keeps every upstream write-up and the LB tables quoted in §0;
  beyond-the-database rewrites them as a 13-section explainer and drops the tables. Only the docker image digest differs.
- Both should score the same (0.509 ± run-to-run noise of ~0.002 from time guards).

---

## 5. Biggest-ticket items we lack (ranked by stated or inferred LB impact)

Our 0.366 vs their 0.509 is a 0.14 gap; all overlays together are worth only ~+0.044 over the frozen 0.465 core, so
most of the gap is the base retrieval, then a handful of overlays.

1. **The base retrieval/ranking quality of the frozen 0.465 core** (~+0.10 over us). Ingredients: PubChem channel
   scored by a 3-FPNet bank with a strong documentation prior, Özer's Engine 1 with analog generation, engine fusion,
   GLACIER/ICEBERG forward-model features, a 710 k train+COCONUT+LOTUS pool. Not a single trick; this is where the bulk
   of the gap is.
2. **Leader-safe neural fusion + fragment-check leader moves** (0.465 → 0.477, +0.012; second scorer z-average +0.003-0.004
   more). Rank 1 is only moved by a weak neural weight (0.25 at offset 3) or by hard-evidence rules; ranks 2-25 get the
   strong neural weight 0.75. If our stage-2 still moves rank 1 freely, this is the cheapest big item.
3. **External-library rank-1 overlay** (+0.006-0.007, stated twice): GNPS/MassBank/MoNA/MSnLib rebuild, sqrt cosine
   ≥ 0.80 with ≥ 4 peaks → rank 1 (inserted if absent), 0.72-0.80 → rank 2, exact-mass check, skipped when own lib ≥ 0.90.
   A strict threshold is as bad as none.
4. **NPX natural-product likeness (+ E180X)** (+0.005 combined; E180X alone measured 0, so NPX likely carries it). Cheap:
   one LightGBM trained in the rerun on NP tables vs enveda-180, gated by AUC ≥ 0.9 and NP-example median p ≥ 0.6;
   ranks 2-25 `-1.5 ln r + 0.35 clip(logit)`, rank-1 swap only for p < 0.02 untabled leaders.
5. **Test-set molecular network** (+0.004 N-1c λ 0.35, +0.001 D-L1 train-structure nodes, edit-mass edge weights, 2 steps).
6. **Virtual NP tier** (+0.004 on 0.505, +0.008 on the 0.492 lineage). Differences from our `gen_tier*.py` class-3 tier:
   (a) exhaustive offline enumeration of all single-step derivatives of the whole 710 k pool (47.7 M rows) instead of
   per-query analog seeds; (b) a learned "realness" prior per row; (c) score = z(f·z) inside the precursor window, then
   two spectrum scorers re-order the top 40; (d) insertion gated on the **confident** stratum (lib ≥ 0.825, ext-lib
   changed, or any negative spectrum), not on a class-3 detector — in the "weak" positive-only, no-library group every
   probe was 0; (e) a fixed block of 8 virtual candidates at ranks 3-10 below the pipeline's top 2, rank 1 only at a
   1.5-SD margin. Heavy to build (offline, Kaggle CPU) but runs in ~100 min.
7. **APRIOR adduct-pattern prior on ranks 2-25** (+0.003). Cheap, eligible, trained in-rerun on enveda-180;
   `-1.5 ln r + 0.5 ll`. Must not touch rank 1 (−0.039 when it did).
8. **P5 tail + FR 3-25 after P5** (+0.002 +0.002): more Engine-1 analog-generated candidates on ranks 3-25 only, then a
   learned fragment re-ranker on ranks 3-25 (`-rank + 3 z`).
9. Small / zero-measured but cheap guards: UNIQ (0.000), mass prior centre −1.5 ppm with 3/8 ppm ramp (0.000 as a
   ranks-2-25 term; the mass rank-1 rule at 5 ppm is part of the same 0.481 step), metric-exact dedup with backfill.
