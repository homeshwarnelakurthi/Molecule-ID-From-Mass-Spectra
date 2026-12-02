# Public notebooks 0.485-0.500: what changed after 0.482 (snapshot 2026-11-10)

This updates `public_notebooks_analysis.md`, which covered the public lineage up to 0.482. Sources are in `research/raw/notebooks_1110/`. I only read the notebooks; none of their code was run.

## Lineage since 0.482

- **0.478 → 0.484 → 0.487 (alexchilton's board table).**
  - Özer's "From Peaks to Structures" scored 0.478 when rerun verbatim (its page shows 0.482).
  - Lowering the external-library cosine threshold `TAU` from 0.85 to 0.80 gave **0.484**.
  - guhongbin's v589 code, unchanged, with popwenman's second scorer v80 attached, gave **0.487**.
- **heliosli.** busyaprime's m1 (0.477) plus the RR3 FREEZE isomer reranker gives **0.486**. Adding a joint isomer ranker and two de novo generators gives **0.488**. A "0.489 version" is mentioned in the code.

## Is the 0.500 real? No

- **Not the engine author.** `ozertuu` is Ertuğrul Özer, a different person from Ahmed Berat Özer, who wrote the `casmi` engine. His other notebook titles include "25.227+ I'M BETTER!".
- **No evidence behind the number.** It appears only in the title. The page gives no submission ID, and its sections 4-6 are copied word for word from busyaprime m1 (which says 0.477).
- **Score order puts it lower.** `kaggle kernels list --sort-by scoreDescending` places it below heliosli 0.488 and alexchilton 0.487, which means its displayed score is at most 0.487.
- **What it actually changes**, compared with his own 0.485 (which is alexchilton's 0.487 code with `TAU` 0.85):
  1. `V8='BOTH'` turns on romanrozen's RR8 isomer LightGBM at `RR8_ALPHA` 0.25, and the leader is now frozen (`frozen[smiles[0]]=True`). alexchilton measured BOTH at alpha 1.0 as **0.460/0.461, i.e. −0.020**.
  2. A library-leader swap: if the runner-up has a spectral-library source and the leader does not, both are at base and neural rank ≤3, and lib_max ≥0.78, they swap.
  3. An NP swap: when lib_max <0.80, an NP runner-up with a better neural rank replaces a non-NP leader if its final score is more than 0.048 higher.
  4. `TAU` 0.80.
  5. Any second scorer bundle is accepted. Two blank dataset refs plus the popwenman v80 kernel are attached.
- **"Physical isomer"** is just the RR8 reranker on the existing MetFrag-lite enumeration. None of these changes has a measured gain.

## Blank (private) inputs in the heliosli notebooks, inferred from the code

| What the code looks for | What it is |
|---|---|
| `rr3_config.json`, `rr_deploy.py`, `rr_v3.py`, `px_deploy.py`, `pxv2_30000.pt` | RR3/PX: a GNN + transformer reranker over peaks matched to 1-2-cut fragments |
| `rt_best.pt`, `npdb_np.parquet`, `rt_adducts.json` (`heliosli/casmi26-rt-np`) | RT contrastive retrieval model and its NP table |
| `joint_scn.txt`, `deep_ranker.txt` (`heliosli/casmi26-joint-ranker`) | LightGBM joint ranker |
| `heliosli/casmi26-denovo-v3` | FPNet-conditioned SMILES decoder |
| `frigid_runner.py`, `DLM.ckpt`, `wheels313`, `safes` (datamol safe-gpt) | FRIGID diffusion-LM generator; it runs on a second T4 |

All of these return 403, so they are private.

## New techniques

| Technique | How it works | Claimed LB gain | Prize-eligible? | Fits our pipeline? |
|---|---|---|---|---|
| **External-library rank-1 overlay** | Libraries: takumuhata extlib (GNPS+MassBank+MoNA, CC0) plus MassBank harmonized, minus `is_casmi_subset`. Match test spectra within ±(10 ppm + 0.002 Da), same polarity. Score is a greedy sqrt-intensity cosine at 0.015 Da with ≥4 matched peaks. If cosine ≥0.80, the reference structure goes to rank 1, inserted if it is missing from the list. Skipped when the pipeline's own lib_max ≥0.90. | **+0.006** (0.478→0.484). 0.75, K=3 and LIB_TAU 0.95: no change. | **Yes.** Host allows newer GNPS, MassBank and MoNA (#745228), the code is trivial, and NC records need a check. | **Yes, directly.** Our library is train-only. |
| Second neural scorer | Z-average of two independently trained spectrum↔candidate scorers | **+0.003** (0.484→0.487) | Yes (v80 kernel is public) | Yes: a second PeakFormer seed or architecture |
| RR3 FREEZE isomer reranker | Within the leader's formula group, re-sort by z(−log pos) + α·z(PX score). Training-set structures (which score about 0.34 SD low) keep their slots. Only runs when lib_max <0.9. | **+0.009** (0.477→0.486) | No (private, no code) | The idea fits: add an `in_train` feature and correct for its bias |
| cvjoint: exhaustive isomer ranker | Candidates: **every PubChem structure of the rank-1 formula** (mass ±5e-5) plus the NP table. RT model: a CLIP-style spectrum transformer (Fourier m/z and neutral loss, CE, adduct embedding, **timsTOF flag**) against an MLP on log1p Morgan-count r2-2048, τ 0.05. LightGBM inputs: FPNet f·z, RT, doc and NP bits, plus gaps and ranks. Shortlist is the top 120 by channel ∪ the top 120 by RT. PX re-scores the top 20. Swap if margin ≥2.66 (91% right in-domain); insert at rank 2 if margin ≥0.58. | ≈+0.001 (part of +0.002) | No (FPNet, private) | **Yes**, with our candidates and PeakFormer |
| RR8 feature set (public code) | MetFrag-lite pieces from 0-2 cuts, dh −2..+3, at two tolerances (5 and 12 mDa). Features: explained intensity (linear and sqrt) for k≤1 and k≤2, top-3/5/10 coverage, high- and low-mass coverage, H-shift share, mass error, k2-only share. Plus 13 neutral losses (H2O, CO2, HCOOH, NH3, CH3, CH3OH, C2H2O, hexose, dHex, pentose, GlcA, SO3, CO) as **agree/clash against the candidate's SMARTS group**. Each feature appears raw and centred within the formula group. | As an overlay: **−0.020**. With frozen leader and α 0.25: unmeasured. | Features yes; the embedded model has no training code | **Yes, as stage-2 features**, not as an overlay |
| De novo generation (decoder v3, FRIGID) | Formula of rank 1 plus FP z gives 256 samples. Verifier (conditional logit on within-molecule z) weights: cnt 0.31, ll 1.60, f·z 1.13, fr_w 0.80, fr1h1 −0.24, fr2h2 −0.27. Fragment credit by cut depth and H shift: (1,0) 1.0, (1,1) 0.8, (2,0) 0.7, (2,1) 0.5, (1,2) 0.4, (2,2) 0.25. Top-1 on the panel: 14%. Insert at rank 2-3 if p ≥0.47 and pool ≥3. FRIGID goes to rank 2 if sim ≥0.7 and ≤30 heavy atoms. | Small (within +0.002) | No | The verifier recipe fits our class-3 tier |

## Isomer takeaways

- **What works on the board:**
  - re-ranking only inside the leader's formula group;
  - lists with lib_max ≥0.9 left alone;
  - training structures frozen;
  - the reranker kept weak against the existing order (α ≤1 on z).
- **What loses:** every learned isomer model that was bolted on afterwards and allowed to move rank 1 (NX −0.058, RR8 −0.020).
- **Our case:** we already have a LambdaRank, so these signals belong inside it as features, not as overlays.

## Top 3 for us (by expected gain)

1. **Add external reference spectra to our library search, plus a rank-1 hit rule.** Sources: extlib and MassBank harmonized; scigantic's GNPS CC0 and MassBank 2026.03 are optional. Deduplicate against train. Use cosine ≥0.80, ≥4 peaks, ±10 ppm and our own-hit guard. Inject the reference structure even when it is not in our candidate list.
   - Expected **+0.005 to +0.015**. Our base has more class-1-like misses than the 0.48 base.
   - CPU only, about half a day of work, and eligible.
2. **Exhaustive same-formula isomer stage inside our ranker.**
   - Enumerate all PubChem and COCONUT/LOTUS isomers of the top formulas.
   - Add the RR8 feature block, centred per formula group, with the H-shift-penalised credit and neutral-loss agree/clash.
   - Add an `is_train_structure` feature to correct the train-structure bias.
   - Optionally add an RT-style contrastive score with a timsTOF flag.
   - Validate on our scaffold-disjoint holdout. Expected **+0.005 to +0.010**, aimed at our main class-2 failure mode.
3. **Second, independently trained PeakFormer or contrastive scorer, z-averaged.** Expected **+0.002 to +0.004**, at the cost of a single Kaggle GPU run.
