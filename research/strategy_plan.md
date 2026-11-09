# Strategy plan: reaching top-5 in Enveda CASMI 2026

Date: 2026-11-07. Five weeks left: team-merger deadline 2026-12-07, final submissions 2026-12-14 23:59 UTC.
Public LB on 2026-11-07: #1 0.537, #5 0.504, about #20 0.488, best public notebook 0.482 (one lineage that hundreds of teams have forked).
Every decision below is made with the holdout in [validation_design.md](validation_design.md) (`data/holdout`, `scripts/validation/score.py`), not on the 125-molecule public LB.

## Guiding principles

1. **Most of the score is retrieval, so candidate coverage comes first.** About 72% of test molecules (classes 2 and 3) have no public spectrum. For class 2, the score is capped by whether the answer is in the candidate pool at all. For class 3 it is capped by how near our generated or analog candidates get. Each phase records coverage@pool, coverage@25 and rank-1 per class before any ranking work starts.
2. **Every gain is a paired holdout delta whose 95% CI excludes 0 on the class-weighted score.** The class-2 split (e180 plus np_ex) and the timsTOF-only subset must not get worse. A change that helps only class 1 on library NPs is presumed to be overfitting the "popularity trap".
3. **The private LB weights class 3 more heavily than our 0.28/0.20/0.52 prior and is noisier at the molecule level.** The final pick therefore keeps one submission whose score is robust when the class-3 share rises to 0.6.
4. **We would rather be different and robust than one rank above a crowd of forks.** Hundreds of teams sit at 0.472–0.482 with nearly the same files, so they will move together on private. A real gain of about 0.03 moves us past the whole block. A lucky +0.005 does not.

## Phase 0 (days 1–2, 11-07 → 11-08): infrastructure
- Build the holdout (done: `scripts/validation/build_holdout.py`). Add a pipeline runner that accepts `--exclude-rows data/holdout/train_exclude_rows.npy` and `--candidate-exclude data/holdout/candidate_exclude.csv` and writes a holdout submission in the same format as the Kaggle one.
- Install `rdkit==2026.3.3` in a separate venv (`.venv-metric`) so scores match exactly. Until then, read `score.py` numbers as having about ±0.003 version noise.
- Cache the expensive steps: the candidate pool per precursor-mass window, fingerprints, and model embeddings. Store them as parquet keyed by (formula, mass window) so that ranker experiments take minutes.

## Phase 1 (week 1, 11-07 → 11-14): honest baseline retrieval
- Reproduce the public 0.48 lineage (Gluzdov assets + FPNet + neural scorer + RRF fusion) **with all of its trainable parts retrained on train minus `train_exclude_rows`**. The public `fpnet_full1` was trained on all of train and cannot be validated. Score it on the holdout. This is our reference, "B0".
- Separate baseline channels, each scored standalone on the holdout:
  - (a) Spectral library search (entropy and modified cosine, adduct-aware, cross-instrument). Report class 1 separately.
  - (b) Analog propagation: mass-shift-aware library hits project onto candidates by MCS/Tanimoto.
  - (c) Fingerprint prediction (MIST-style or DreaMS embedding → Morgan/FP4096) plus a candidate Tanimoto score.
  - (d) Formula ranking: SIRIUS-like isotope-free fragmentation trees, or a MIST-CF-style formula model. This is the gate for every candidate tier.
- Diagnose with a per-molecule failure ledger: no candidate in the pool / in the pool but ranked >25 / ranked 2–25 / ranked 1. Report it per class and per source.
- Exit criterion: a B0 holdout number per class with CIs, plus one LB probe to anchor calibration.

## Phase 2 (week 2, 11-14 → 11-21): candidate generation by tiers
Candidate pool per molecule = union of these tiers, deduplicated by metric IK14 (always tautomer-canonical and stereo-stripped):
- **T0** train structures (275k).
- **T1** COCONUT (~700k NPs) + LOTUS + ChEBI + LIPID MAPS + NPAtlas.
- **T2** PubChem, all of it, restricted to the formula and mass window (±5 ppm at −1.5 ppm timsTOF bias, falling back to ±10/30 ppm). Keep each entry's patent/PMID/SID counts for priors, but **never use the popularity prior as the main ranker**. Class-2 answers are the unpopular ones.
- **T3** analog expansion: biotransformation/reaction rules on top-k library and analog hits (glycosylation ±162/146/132/176, methylation ±14, hydroxylation ±16, acylation, sulfation, prenylation, dehydration). This reaches class 3 without de novo generation.
- **T4** (Phase 4) de novo / generative candidates.

Experiments (holdout, paired):
- Recall vs pool size, per tier and per class. Use T2 with the holdout's `candidate_exclude` filter to measure the honest class-2 coverage, which is what the 0.464 → 0.409 public ablation showed matters.
- Mixing policy between tiers: learned (Phase 3) versus fixed insertion. Bull's warning in thread 748524 applies: fixed-rank PubChem insertion was +0.01 locally and −0.007 on LB. Our holdout counters this through e180 class 2, where PubChem-only answers are present but un-popular.
- Write the dated pool artifacts as Kaggle datasets: per-formula PubChem/COCONUT shards, about 10–20 GB compressed. The 9 h offline limit means everything must be precomputed.

GPU this week: about 10 h (embedding PubChem/COCONUT candidates with the fingerprint/contrastive encoder for fast scoring).

## Phase 3 (week 3, 11-21 → 11-28): learned scorers and a ranker
- **Contrastive spectrum↔structure encoder.** DreaMS or a transformer spectrum encoder against a GNN or fingerprint molecule encoder, trained on train minus holdout. Add timsTOF-specific fine-tuning on enveda-180 (183k structures, the same instrument as test) and use the CE-merged spectra. Train on Kaggle GPU (about 12 h). Hard-negative mining from same-formula candidates is the single most important trick.
- **Forward models:** ICEBERG/GLACIER (MassSpecGym checkpoints) and CFM-ID 4 predicted spectra for the top-50, plus MetFrag-lite explained intensity. **Evaluate only on the MSG-clean subset** (the `msg_clean_proxy` column in `solution_meta.csv`, or `in_msg` once the MSG list is in `data/external/massspecgym_ik14.txt`).
- **LightGBM LambdaRank** over the union pool. Features: channel scores and ranks; ppm error with the timsTOF −1.5 ppm prior; formula-model probability; explained-intensity / fragment-tree score; analog-hit Tanimoto/MCS and mass shift; tier flags; NP-likeness; *capped* popularity (log PMID, log patents) interacting with tier; adduct, CE and number of spectra.
  - Training queries come from a **separate simulated pool**: train minus holdout, re-simulated with the same class-1/2/3 removal rules and k-fold by structure. Never train on holdout molecules.
  - Class-conditioned training mixture tuned toward the 0.28/0.20/0.52 prior, but checked at a class-3 share of 0.6.
  - 3–5 seeds per configuration (Bull measured seed noise of 0.02 on class 2).
- Target by 11-28: holdout weighted ≥ B0 + 0.05, with class 2 (e180) and timsTOF-only both improved.

## Phase 4 (week 4, 11-28 → 12-05): class 3, about half the private score
- **Analog-first** (cheap, already in T3): rank reaction-rule expansions of top library and analog hits with the Phase 3 ranker. Score on class-3 molecules of the holdout under both strict (Tc ≥ 0.7 removed) and lenient (answer only removed) candidate filters. Real class 3 lies between the two.
- **De novo generation** (GPU about 10 h): the host's tutorial transformer (peaks → BPE-SMILES) or a MassSpecGym de novo baseline. Fine-tune with formula constraints (formula from Phase 1 (d)) and NP-scaffold conditioning. Generate about 200 per molecule, filter by formula and mass, re-rank with the contrastive scorer and the forward model.
- **Scaffold-decorate:** take top analog scaffolds (Murcko) and enumerate substituents to match the formula. This is usually stronger than free de novo on NPs.
- **Slot policy:** reserve slots k..25 for T3/T4 only when the ranker's top-1 confidence is low. Learn the policy on the holdout dev split; check it on lockbox. Misplaced insertions cost class 1/2 molecules directly.
- Expect small absolute gains (class-3 MRR from about 0.05 to 0.10–0.15). Because class 3 is about 52–60% of private, though, +0.05 there is worth +0.03 overall.

## Phase 5 (week 5, 12-05 → 12-14): ensembling, robustness, final selection
- 12-07: merger deadline. Decide by 12-05 whether merging with a team that has an orthogonal channel (for example, a strong de novo) is worth more than going solo.
- **Ensembling:** rank-level fusion of 2–4 rankers or seeds plus channel diversity, weights fit on the holdout dev split, verified on lockbox. Keep at most about 5 tunable knobs in total.
- Runtime hardening: a full dry run on Kaggle with a 1,500-spectrum synthetic test (`data/holdout/test.parquet` copied in) must finish in under 6.5 h. Keep the 2.5 h margin for slow I/O.
- **Final pick (two submissions):**
  1. **LB-safe:** the best class-weighted holdout score under shares (0.28, 0.20, 0.52) whose public LB is also within about 0.01 of our best LB, so it is not a public outlier. This should be a public-lineage-compatible ranker with our retrained components.
  2. **Private-robust:** the maximum over candidates of the *minimum* weighted holdout score across a share grid (class 3 ∈ [0.45, 0.65], class 1 ∈ [0.15, 0.30]). Prefer the one with the higher class-2 (e180) and class-3 score even if it is 0.005–0.01 lower on public LB.
  - If both choices coincide, use the second slot for the variant with the most different T3/T4 slot policy. Because public and private share no molecules, diversity in the slot policy is a real hedge.
  - Never pick on public LB alone. Our noise simulation gives an SD of 0.041 on 125 molecules and an SD of 0.0495 for the public–private gap, versus a paired holdout SD of about 0.003–0.005.

## GPU budget (about 30 h/week, about 150 h total)
| Week | Use | Hours |
|---|---|---|
| 1 | Retrain FPNet/neural scorer on train minus holdout; DreaMS embeddings of the holdout | 15 |
| 2 | Candidate embeddings (COCONUT, PubChem formula shards); contrastive warm start | 20 |
| 3 | Contrastive encoder ×3 seeds; ICEBERG on top-50 for holdout (MSG-clean) | 30 |
| 4 | De novo fine-tune + generation; forward-model re-scoring | 30 |
| 5 | Final inference dry runs (2–3 × 6 h), seeds for the ensemble | 25 |
| Buffer | Re-runs, failed notebooks | 30 |
The LightGBM ranker, candidate DB building and holdout scoring are all CPU (local, 15.7 GB RAM: stream by row group and process per formula shard).

## Submission budget (5/day, about 175 left)
- At most 2/day for calibration probes: submissions that differ in **one** factor only, used to refit class shares (`score.py --calibrate`).
- Do not hill-climb on public. A probe is informative only when holdout predicts |Δ| ≥ 0.02. Smaller changes are below the public SD of 0.014–0.02 per paired comparison.

## Risks and mitigations
| Risk | Likelihood | Mitigation |
|---|---|---|
| Holdout ≠ test class mix (private more class-3-heavy) | high | Share-grid robustness check, class-weighted reporting, LB-fitted shares with ranges |
| Popularity/PubChem priors overrated by library NPs | high (seen in forum) | e180 class-2 subset as a veto; cap prior features; tier-interaction features |
| MassSpecGym memorization inflates forward-model gains | med | Evaluate on `msg_clean_proxy`; load the MSG list when available |
| RDKit version mismatch flips matches | low-med | `.venv-metric` with 2026.03.3; candidates written in canonical tautomer form |
| 9 h runtime / offline DB size limits | med | Formula-sharded DB, precomputed embeddings, dry runs from week 3 |
| Cross-instrument class 1 (timsTOF vs Orbitrap/QTOF) | med | class-1 simulation hides the whole instrument family; train cross-instrument similarity |
| Seed noise in learned rankers | high | 3–5 seeds, averaged rank fusion |
| Winner's curse from many LB probes | high | Probes only for calibration, final pick from holdout plus robustness |
| Overfitting the holdout itself (many experiments) | med | 30% lockbox touched only at milestones (end of weeks 2, 3 and 5) |
| Leakage via e180 analog series (near-duplicate drug-like structures) | med | class-3 neighbour removal; report np_ex and public sources separately |

## Corrections after the forum + EDA + notebook reviews (2026-11-09)
These override anything above that conflicts.
- **SIRIUS / CSI:FingerID software is NOT allowed** (host, thread 751373). "SIRIUS-like" fragmentation-tree scoring is fine only if we implement it ourselves.
- **Reproducibility rule:** every weight/intermediate in a prize-eligible submission needs its original training/generation code and permitted data, including assets other competitors trained on train.parquet. Ruled ineligible as published: `prvsiyan/casmi26-ranker-features`, `ahmedberatozer/casmi26-fpnet-full1`. High-risk: all of Özer's engine-1 (FPNet A/B, fe_A/B/D, LightGBM rankers), heliosli's reranker. Lower-risk: sanpier spectrum-model kit, fold-safe FPNet, ICEBERG/GLACIER, DreaMS, raw candidate banks. → "B0" must be **our own retrained** reproduction, never the frozen public bundle, for a final submission.
- **NIST-trained weights are banned:** original MIST / MIST-CF / ICEBERG NIST20 checkpoints, MassFormer, MSNovelist, 3DMolMS release. Use MassSpecGym/NPLIB1-trained or self-trained versions. MolForge is CC BY-NC-SA (allowed as data since 10-17 but check winner-licence compatibility).
- **Isomer ranking is the main lever for classes 1–2:** ~98% of wrong winners share the true formula (threads 742055, 743254). Prioritize: fragment-explanation features (1–2 bond cuts) in a LambdaRank ranker (+0.03–0.04 LB reported), forward-model (GLACIER/ICEBERG) similarity on more molecules (+0.008 steps), a rank-1 confidence model. Never let a neural score alone move rank 1 (−0.024 at w=0.5, −0.113 at w=1.0).
- **Mass calibration:** enveda-180 and enveda-np-examples positive-mode precursors are +0.68 mDa high (≈ one electron + bias); host fixed it only in the hidden test. Subtract 0.000548 Da before using enveda data as references or to fit the timsTOF mass prior; re-fit the "−1.5 ppm" centre after correction.
- **Keys:** recompute IK14 with the metric canonicalizer (shipped `inchikey14` wrong for ~4.4%); dedupe candidate lists by that key.
- **Literature reality check:** realistic de novo top-1 on novel molecules is a few % (FRIGID ~9%, DiffMS 2.3% on MassSpecGym; MIST+MolForge 28% claim falls to 3–11% after the "MassSpecGym in the Wild" audit). Class-3 work should be analog/biotransformation candidate generation + insertion that never displaces a confident rank-1.
