# Public notebooks 2026-12-05: what they add, eligibility, and what we can port

Source: `research/public_nb/2026-12-05/<owner>_*/*.ipynb` (code cells parsed and MD5-hashed, then diffed cell by cell). None of
the downloads have saved outputs, so every LB number below is the author's claim. Read only: nothing was run or submitted.

## 0. Lineage: these are not exp356 descendants

All seven pipeline notebooks share **40 identical code cells**: the "V66AG" chain (josepedrosolano V66AG 0.517 → dennis6886
reproduction → koushikrudra AN2 / kozykappa AS355 merge 0.521 → omerfarukmerey STRAT 0.524). Not one cell hash matches the
public exp356 notebook (`research/public_nb/2026-12-01`), which is our base. V66AG has its own analog channel and evidence
overlay but keeps the same late-stage scaffolding as ours: `frozen_candidate_evidence.parquet`, `submission_pre_apex_extlib.csv`,
`submission_pre_uniq.csv`, `submission_before_vt.csv`, the VT `restpos` stratum and the ICE/GL `rerank_multi`. So their
post-processing ports onto our files almost unchanged.

| notebook | code vs 0.524 base | claimed LB |
|---|---|---|
| omerfarukmerey "rerank only where it helps" | **the base**: 0.521 merge + 3 new cells (snapshot, `_weak_group`, STRAT) | 0.524 (0.521 without STRAT) |
| mizeroluckygall "group-aware late reranking" | code **byte-identical** to omerfarukmerey; only the markdown differs | (0.524) |
| kozykappa "beyond 0.524" | one constant: `AN2_TOP_SHARE 0.5 → 1.0` | none ("variant C", pending) |
| banany338 "0.522 explained" v6 | base + "AN2 challenger" cell (rank-1 lock with an exception) | pending (v214 lock alone 0.522; fuse75+FCLC 0.523) |
| davutkursun "guarded overlay cell" | base + a 30 kB experiment cell, shipped with `EXPERIMENT='none'` | 0.522 (v3) / pending (v4 = base) |
| ozertuu = romantamrazov (byte-identical files) "spectral parallax" | base + one parallax cell after STRAT | none (the "0.509+" title is stale) |
| hukumjailer "phase4 OOF meta ranker" | standalone **training** notebook: no submission | none (OOF only, no outputs saved) |

## 1. Mechanisms

### 1.1 STRAT, the weak-group undo (omerfarukmerey, +0.003 claimed)
- **Snapshot.** `submission.csv` is copied to `submission_pre_overlay.csv` after the VT tier and VT×analog agreement, before the
  three late rerankers:
  - the formula-consensus overlay (can move rank 1 from ranks 2-4);
  - AN2, the analog insert at rank 2;
  - free ICE+GL (weights 0.5/0.5, `min_covered=2`, may move rank 1).
- **Gate `_weak_group(lib_tau=0.825)`.** This is the VT 'restpos' stratum. A molecule is weak when all three hold:
  - `max(library_max) < 0.825`;
  - rank 1 in `submission_pre_apex_extlib.csv` equals rank 1 in `submission_pre_uniq.csv` (ExtLib left the leader alone; both
    default to the `submission_before_vt` list);
  - every spectrum is positive mode.

  The visible test has 270 weak molecules out of 400.
- **Action.** Every weak molecule gets back its whole snapshot list. Non-weak molecules keep their final list.
- **Mirror knob.** `STRAT_GROUP='nonweak'`; another knob selects the snapshot `submission_pre_icegl2.csv` (undoes ICE+GL only).
- **Rationale.** ishankarnick's board probes found that in weak lists the answer is at rank 1 or missing, and ranks 2-25 hold
  about 0.001. Outside the weak group, rank 2 holds about a tenth of the score. So a reranker can only lose in the weak group.
- **Failed arms on the same base (author's table):**

  | arm | LB |
  |---|---|
  | fill weak ranks 2-9 with documented NPs of the right mass | 0.517 |
  | fill weak ranks 2-9 with NPs + analogs | 0.518 |
  | restore the old leader when the analog channel agrees | 0.521 |

  So weak ranks 2-4 are **not** free: answers do sit there.
- **Not ablated:** which of the three stages causes the gain.

### 1.2 AN2, the analog rank-2 insert (base cell; kozykappa share variant)
- **Gate:**
  - the V66AG analog channel's `direct < 0.80` (no direct library match);
  - the top analog's LightGBM score is ≥ −0.5;
  - the molecule is in the top `AN2_TOP_SHARE` (0.5) of the eligible molecules by ranker score.
- **Action:**
  - the analog goes to rank 2; rank 1 is never replaced;
  - if the analog is already in the list, it is moved instead.
- **Interaction with the rest:**
  - It runs *before* free ICE+GL, so GLACIER can promote it to rank 1.
  - STRAT later undoes it in the weak group, so AN2 is live only in non-weak molecules with no direct match (negative mode, or
    where ExtLib changed the leader).
- kozykappa sets the share to 1.0 (all eligible molecules). No score is given.

### 1.3 AN2 challenger, a rank-1 lock with one exception (banany338)
- `gl_fuse.rerank_multi` is wrapped so that ICE/GL may reorder ranks 2-25 only, i.e. rank 1 is locked (the jiyuhao1213 v214
  idea, 0.522).
- **Exception:** the list's rank-2 item is the AN2 analog (detected by diffing `submission_pre_an2.csv` with `submission.csv`).
  - The *free* fusion runs on that list.
  - If it ranks the analog first, the analog takes rank 1.
  - Otherwise the analog is moved to rank 25 (`AN2_LOSER_TO_END`).
- **Board facts reported by the author:**

  | variant | LB |
  |---|---|
  | V10 (AN2, free fusion) | 0.521 |
  | V16 (AN2 + lock) | 0.515 |
  | V17 | 0.518 |

  Under a lock, an inserted analog at rank 2 only pushes the true rank-2 answer down. **A rank-2 insert needs a promotion
  path, or it loses about 0.006.**
- Note: the banany338 metadata does not attach `ahmedberatozer/casmi26-iceberg|glacier`. ICE/GL then runs only if the
  packages are found under another attached dataset; otherwise the cell is a no-op. This is unverified.

### 1.4 Spectral parallax (ozertuu / romantamrazov)
Runs after STRAT, on **weak molecules only**, with a budget of ≤240 queries and 1,050 s.

- **Challengers** come from two independent channels:
  - the analog channel (`direct < 0.80`, its top 5 with pred ≥ −0.5);
  - the VT tier list (its top 5 with `(fz − anchor)/sd ≥ −0.30`, where anchor is the best tower fz among the top-5 leaders).
- **A single-channel challenger must be strong:**
  - analog: rank 0, pred ≥ 0, margin to the runner-up ≥ 0.30;
  - VT: rank 0, z ≥ 0.35.
- **Each challenger must also pass:**
  - |ppm + 1.5| ≤ 8;
  - same formula as rank 1 or rank 2;
  - at least 2 same-formula references in the top 8.
- **Scoring:** ICEBERG and GLACIER are run on the challenger and its references. Accept when:
  - min(ice, gl) ≥ 0.25;
  - min(ice − max ref ice, gl − max ref gl) ≥ 0.045 for a two-channel consensus, or ≥ 0.085 for a single channel.
- **Placement:**
  - a consensus challenger goes to rank 3, or rank 2 if it has the same formula as the leader and a margin ≥ 0.10;
  - a single-channel challenger goes to rank 5;
  - rank ≥ 4 if its formula differs from the leader's;
  - **never rank 1**.
- No score is reported. It targets weak ranks 2-5, which the probes value at about 0.001 overall, so the expected gain is small.

### 1.5 davutkursun experiment cell (off in the published version)
- **`lock_unconfirmed`.** A VT take-over of rank 1 survives only if the VT×analog agreement step gave that structure its bonus
  (the analog channel proposed it independently). Otherwise the VT merge is rerun with `c1 → never`, so the old leader comes back.
  - In the commit run, 3 take-overs out of 12 tier molecules, none confirmed.
  - The public "c1=99" arm scored 0.511, the same as the default, so this is a hedge with no measured gain.
- **`isotope`.** Ranks 3-25 only, and only where the leader agrees with the measured ratio.
  - Measures the precursor M+1/M ratio from the MS2 peaks at prec and prec+1.00335 (±0.01 Da, precursor ≥ 2 % of the base peak).
  - Fits the transmission on the leaders (median, clipped to 0.4-1.3) and a robust sigma (≥ 0.05).
  - Demotes candidates with z ≥ 3 and z − best ≥ 1.5.
  - Untested on the board. Most errors are same-formula, so the ceiling is low.
- **Probes:** `canary` (reverse ranks 2-25), `probe_r1` and `probe_r12` (cut the lists to 1 or 2). These are tools for measuring
  where the score sits.

### 1.6 hukumjailer phase-4 OOF meta ranker (training only)
- **Data:** 2 × 500 NP queries from `dmitriigluzdov/casmi26-identity-disjoint-validation-folds` (folds 0 and 1). The candidate
  window is ±15 ppm, top 40 by DreaMS-GINE, top 25 to GLACIER.
- **Features:**
  - DreaMS-GINE cosine and z-score / diff-to-top1;
  - **GLACIER fine-tuned on timsTOF train spectra** vs pretrained GLACIER (`gl_timstof_minus_pre`);
  - 9 MAGMa-style physical fragmentation features (sqrt-intensity coverage, bond penalty, ring/RDA ratio, unexplained top-5,
    neg×ring);
  - mass Gaussian;
  - LOTUS/NPAtlas flags, refs/organisms;
  - formula-consensus share, same-formula group size.
- **Stacker:** LGBM lambdarank (truncation 25, a custom MRR@25 early-stopping feval, 15 leaves, depth 4) plus CatBoost
  QuerySoftMax. Folds are 5 scaffold-grouped folds. The two are combined 50/50.
- No numbers are saved.

## 2. Inputs and eligibility (our docs: compliance_audit, discussion_synthesis §5, engine2_rebuild §5)

| input | used by | status |
|---|---|---|
| `test.parquet`, our pipeline's own snapshots (`frozen_candidate_evidence.library_max`, `submission_pre_apex_extlib/uniq`, `submission_before_vt`) | STRAT gate, isotope, lock profiles | **eligible** (pure code). library_max comes from our library search |
| V66AG analog channel: `analog_ranker3.txt` LightGBM + `analog_core`, copied from a public notebook *output* | AN2, AN2 challenger, parallax, lock_unconfirmed | **unknown / at risk**: weights without visible training code (same pattern as the rulings #745072, #753662) |
| `ahmedberatozer/casmi26-v3-models` (FPNet A+B, `derive.py`), `-v2-pool`, `-v4b-models` (chem.py) | analog logits, overlay pool, our VT rebuild | RISKY (training code published, not bit-exact) |
| `ahmedberatozer/casmi26-iceberg` / `-glacier` | ICE+GL, AN2c, parallax, meta-ranker | MSG checkpoints allowed; wrapper shims unlicensed → RISKY (same status as in our e2a) |
| `dmitriigluzdov/casmi26-pubchem-popularity-prior` | formula-consensus overlay | eligible (ships build scripts, #754574) |
| `dmitriigluzdov/casmi26-fold-safe-fpnet` | analog fold0 logits | eligible (Apache-2.0 + training scripts) |
| `dmitriigluzdov/casmi26-natural-product-knowledge-table` | base pipeline, meta-ranker | unknown (generation code requested, #753900) |
| `dmitriigluzdov/casmi26-attributed-v4g-reproduction-assets` | base pipeline | **ineligible / at risk** (byte copies of prvsiyan/megayak) |
| `ishankarnick/casmi26-vt0`, `-vtlp`, `-vtpid`, scorer-x1full, `bgunshui` scorer-v2 | VT lists (parallax, lock) | **ineligible** (no build code); our rebuild `homeshwarrao/casmi26-vt-own` + prior replaces vt0/vtlp |
| `taeyangg4` extlib-gnps-full / fr3to25-clean | base pipeline (ExtLib, FR 3-25) | at risk (fr3to25 builder not public); our own ext-lib exists |
| `dmitriigluzdov/casmi26-identity-disjoint-validation-folds` | meta-ranker | unknown (not in our docs) |
| `hukumjailer/casmi26-dreams-gine-fold*`, `-timstof-glacier-fold0*` (kernel outputs) | meta-ranker | unknown, probably eligible if those kernels are public with code (DreaMS is allowed) |

## 3. Portable post-processing for OUR pipeline (kaggle_pkg/exp356_e2a)

Our e2a already has the scaffolding:
- e2a cell 28 builds the same weak set: `strat = {...}`, cell 28 line 115 of `casmi26-exp356-e2a.ipynb`.
- The VT runs on `notrestpos` only: `VT_RULE`, cell 28 line 7.
- Our outer ICE+GL already **locks rank 1**: cell 30 line 62 reranks `_top25[1:]`. So the v214 lock is in place, and STRAT's
  "undo post-VT stages" alone would change only weak ranks 2-25 (≈0.001). The ports below go after the stages that *can* still
  move a weak rank 1.

| # | mechanism | acts on | inputs | expected gain / risk |
|---|---|---|---|---|
| P1 | **Weak-group rank-1 freeze** (STRAT, rank-1 form): a new last cell. For weak molecules (rebuild `_weak_group` from the same 4 files), restore rank 1 to the leader in `submission_pre_aprior.csv` (cell 22 line 223 = after ExtLib, P5 tail and FR 3-25, before APRIOR); keep the final ranks 2-25 with that item removed. Arm B: restore the whole `submission_pre_aprior` list (full STRAT) | rank-1 moves by APRIOR (cell 22, protects only lib ≥ 0.90 or ExtLib-changed: lines 12-13), UNIQ (cell 23), NPX/NPF/E180X (cells 24-26). NLC is already rank-1 neutral (`NLC_RANK1=False`, cell 27 line 23) | our own files only: **eligible** | 0 to +0.004 (one molecule), sign unknown: these stages were kept on whole-board scores. Low implementation risk (atomic write, fall back to the existing file). Log `rank1_changed` in the weak group first; if it is ~0, skip the probe |
| P2 | **Rank-1 lock with a two-expert exception in the Engine-2 fusion** (v214 + AN2-challenger logic): in the frozen cell 45 fused `rerank_multi` (line 43), let GLACIER change rank 1 only when the new leader is **Engine 2's own top candidate** (E2 and GLACIER agree). Otherwise keep the RRF leader. Optionally apply the same gate only in the weak group | `fsm` after `fuse2` (frozen cell 45 lines 13-25, `ALPHA, KRR = 0.6, 3.0` line 1); the `ENG[mid]['smiles']` leader | our Engine 2 (eligible) + GLACIER (RISKY shims, already in e2a) | −0.01 to +0.004. GL0 showed the GL re-order of the main list is worth +0.018, rank-1 moves included, so a blanket lock is dangerous. Needs frozen-code re-pin (as `build_e2.py` does). Medium risk |
| P3 | **Agreement-gated VT take-over** (davutkursun `lock_unconfirmed`, parallax consensus): a VT structure may take rank 1 only if an independent channel also proposes it (our Engine 2 top 5 or our class-3 analog generator, `scripts/class3/generate.py`). Otherwise the VT merge reruns with `c1` off | `VT_RULE['c1']=1.5` (cell 28 line 7) / `vt_core.merge` per molecule (non-weak only) | VT: our rebuild (eligible); E2 (eligible) | ±0.004, a hedge. Public c1=never scored the same as the default |
| P4 | Isotope M+1/M demotion of ranks 3-25 | final lists | `test.parquet` only: eligible | ≈0 (same-formula errors dominate; precursor isotopes are often outside the MS2 isolation window). Not worth a submission |

**Negative lessons we should keep:**
- (a) Inserting a generated or analog candidate at rank 2 **without a promotion path** cost 0.006 (banany338 V16). Filling weak
  ranks 2-9 with documented NPs cost 0.003-0.004. This applies to our class-3 generator: do not use fixed rank-2 slots. Insert
  only below confident hits and let a scorer (GLACIER/FragFormer) decide promotion.
- (b) Our FFX (FragFormer reorder of ranks 2-25, `exp356_e2ax`) has nothing to gain in the weak group (ranks 2-25 ≈ 0.001 there).
  Its value must come from non-weak lists. Measure it on library-matched holdout molecules.

## 4. Mixture-of-experts notes
- **STRAT is a 2-expert router.** Expert A is the "early list", expert B the "late rerankers". The router is a hand-set
  3-condition gate (library_max < 0.825, ExtLib untouched, all-positive) that needs no training. The public gains (+0.003) come
  from *where* a stage acts, not from new evidence.
- **Our natural router features** are already computed per query:
  - `library_max`;
  - ExtLib changed the leader (yes/no);
  - polarity;
  - the class-3 detector v2 probability (`scripts/class3/detector_v2.py`, 17 shift-audited features, fire_frac 0.30);
  - the Engine-1 vs Engine-2 leader agreement.
- **Route-able experts in our stack:**
  - (i) Engine 1 main list vs Engine 2 blend. Per-query `ALPHA` in `fuse2` (frozen cell 45 line 1). Our E2 is −0.049 vs the
    original on class 1 and +0.014 on class 2 (engine2_rebuild §3), so give a lower ALPHA when library_max ≥ 0.825 and keep
    0.6 or higher otherwise.
  - (ii) Within Engine 2, pv vs the no-FP ranker: `blend_scores(s_pv, s_ours, w_pv=0.88)` at `scripts/engine2/e2_engine.py:687`
    (signature line 671). On the holdout the two are within 0.004 on class 2 and pv wins class 1 by 0.07. Routing w_pv per class
    has ≤0.005 headroom, so it is not a priority.
  - (iii) FragFormer (FFX) only for non-weak lists.
  - (iv) Library / PubChem / de novo. The class-3 detector decides whether generated candidates may enter ranks 2-5. Promotion
    to rank 1 needs two-channel agreement plus a forward-model margin (the parallax gates: min(ice, gl) ≥ 0.25 and a margin
    ≥ 0.045 for consensus / 0.085 for a single channel).
- **Validation before any probe:** P1 and P2 can be simulated offline only if a run dumps the per-stage snapshots for the
  hidden-test-like holdout. The visible test is all library matches, so in a commit run STRAT-type gates change 0 lists.
  Expect LB-only evidence at one-molecule resolution (SE ≈ 0.016).
