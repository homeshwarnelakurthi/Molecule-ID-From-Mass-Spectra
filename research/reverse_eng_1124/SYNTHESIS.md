# Reverse engineering of the 0.487–0.509 public notebooks (2026-11-24)

Detail: [virtual_np_tier.md](virtual_np_tier.md), [analog_ranker_and_titan.md](analog_ranker_and_titan.md), [datasets_and_gap.md](datasets_and_gap.md).
Our diagnostics: v16a (first-stage leader at rank 1) 0.298, v16b (blend) 0.321, v12 0.366 — stage 2's own rank-1 pick is the best we have.

## What they are
All four notebooks run one stack:
1. **Base:** the frozen 0.465 pipeline, fused with two neural scorers (Saner Turhaner's Apache-2.0 spectrum model v1 and popwenman's v80 retrain of it), each z-scored within the molecule and averaged 50/50. Leader-safe fusion: weight 0.25 at rank 1, 0.75 at ranks 2–25. This base accounts for about **0.10 of our 0.14 gap**.
2. **Small layers, measured on the LB by their authors** (each is 1–2 molecules, inside LB noise on its own):

| Layer | LB change |
|---|---|
| External-library overlay with a rank-2 hedge | +0.007 to +0.013 |
| Natural-product-likeness classifier (NPX) plus enveda-180 demotion | about +0.005 |
| Test-set network | +0.004 to +0.005 |
| Virtual natural-product tier (47.7M one-step derivatives) | +0.004 to +0.008 |
| Adduct prior (APRIOR), ranks 2–25 only | +0.003 |
| Generated tail (P5) plus fragment re-ranker (FR 3-25) | about +0.003 |
| Uniqueness rule (UNIQ), timsTOF mass prior | 0 |

3. **Rank-1 rule:** every secondary prior that was allowed to move rank 1 lost 0.018 to 0.118. Titan "keep1off" (adduct prior unlocked) scored 0.487 against 0.505.

## Prize eligibility
- **Forking is not eligible.** Every notebook needs `attributed-v4g-reproduction-assets`, which holds prvsiyan's ranker features; the host ruled those ineligible (#745072).
- **No public build code:** the GNPS external-library rebuild, extlib2, the virtual-tier data (vt0) and its learned prior (vtlp).
- **Reusable as is (Apache-2.0):** the scorer kit, its v1 weights and the v80 training recipe.

## What we should do, ranked
1. **The scorer kit is the main unknown in our gap.**
   - Cross-evaluate scorer v1 (and a v80-style retrain) on our holdout, the same way ablation A cross-evaluated the public FPNet. If it adds to our scores, feed it to stage 2 as a feature and as a z-score fusion.
   - Their kit is a small peak transformer trained with a retrieval loss over 16 hard negatives (same formula, then nearest mass) plus an auxiliary fingerprint loss. Our own retrieval-loss attempt (ablation B) failed through BCE collapse, so their recipe is worth testing directly rather than inferring from ours.
   - Expected gain: the largest of any item, if anything is going to close the 0.10.
2. **External-library overlay with the rank-2 hedge,** built from our own NIST-free library (`ext_lib.py` exists). Public LB +0.007 to +0.013; our holdout gain was inflated by leakage. Low effort.
3. **NPX plus enveda-180 demotion,** built from `train.parquet` and COCONUT/LOTUS. About +0.005. Low effort.
4. **Adduct prior on ranks 2–25 only.** +0.003. Low effort.
5. **Virtual tier and fragment re-ranker last.** High effort, about +0.005, and the data has no public build code.

Rule for every layer: ranks 2–25 only, unless it is our main model or exact spectral evidence.
