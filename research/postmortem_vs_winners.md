# CASMI 2026 post-mortem: our pipeline vs the winning solutions

Final: **Homii_N, private 3,451 of 7,276 teams.** Best private score across all 39 of our submissions: **0.371**
(E2ENS). Mean private across our submissions: 0.325. Winner: 0.509. Prize line (5th): 0.463.

Sources: the 1st, 2nd, 4th, 11th, 23rd and 33rd place write-ups on the competition's write-up pages (December 14-16 2026).

---

## 1. The shake-up, and that we were on the wrong side of it

| Team | Public | Private | Public rank -> private rank |
|---|---|---|---|
| MarvinTMB (1st) | not stated, "below the top notebooks" | **0.509** | 2,452 -> 1 |
| Ignis in Specu (2nd) | 0.551 (pick) / 0.569 (dropped) | **0.486** / 0.427 | 6 -> 2 |
| Jensen's mole(cule)s (4th) | 0.526 | **0.465** | ~2,443 -> 4 |
| ShunkiKyoya (11th) | 0.427 | **0.448** | 4,528 -> 11 |
| N / Kozinkin (23rd) | 0.486 | 0.433 (0.442 unpicked) | - |
| **Homii_N (us)** | **0.514** (fork) / 0.472 (eligible) | **0.361-0.371** | 2,784 -> 3,451 |

The 1st place write-up states: "public notebooks start showing up at about #500 at 0.377 and below (0.132 below my
score)". The 2nd place write-up is more precise: **"every fusion with the original public stack scored 0.36-0.45 on the
private LB, whatever its public score"**, and their own e2e runs all landed 0.46-0.49.

Our numbers sit exactly inside that first band. E2A was public 0.472 / private 0.361. The fork was public 0.514 /
private ~0.36. **We were not unlucky: we were measuring the wrong thing all along.** The entire last month of
LB probes (A035, A090, E2R, PC10R, PCF10R, E2PC, E2PR, E2C3, E2W120, E2PW) moved the public score between 0.430 and
0.472 while the private score of every single one stayed in 0.348-0.371 — a band of 0.023 that is pure noise.

## 2. What the winners did that we did not

### 2.1 They generated structures; we retrieved them

- **2nd place:** retrained GLACIER on ~1.4M real spectra with MAGMA fragment labels, used it to **simulate 29M spectra
  for 6M structures**, then trained a spectrum encoder + **Qwen3.5-0.8B to emit SMILES directly** (formula first, then
  SMILES; 871-token vocabulary). "It generates structures; it does not look them up. A correct answer does not have to
  be in PubChem or COCONUT."
- **4th place:** beam search over peaks with width 128 (plus two width-64 decoders), adding up to 8 new structures per
  query, selected by decoder rank + fingerprint + agreement with FIORA-v2 predicted spectra.
- **23rd place:** three generators (fragment swap, synthon extension, synthon pairing) scored by a dedicated ranker
  (fc8), inserted at ranks 2-5. On 244 held-out lists where the answer was absent from the catalog, this raised
  **Recall@25 from 23.77% to 55.74%**.
- **1st place** explicitly rejected the cheap version of this: "I had begun just going with what agents recommended,
  doing 1-3 step edits of existing mols, but decided to investigate deeply, and determined that editing would not find
  many NPs in the competition dataset."

**Us:** our only class-3 capability was E2C3, a 1-3 step analog-edit generator inserting <=3 rows after rank 3. That is
exactly the approach 1st place tested and discarded as insufficient. Holdout said +0.010, LB said 0.464 (-0.008), and we
parked it. We never built a de novo decoder. Class 3 is 52% of the metric.

### 2.2 The bottleneck was list membership, not list order

33rd place split their local gain and found **about 75% of it came from candidates entering or leaving the list**, only
25% from reordering shared hits. 23rd place's stage ablation tells the same story: merged list 0.6560 -> formula-group
reranking 0.7929 -> trained reranker 0.8588 -> all rules 0.8638. The two hand rules were worth 0.005 of 0.864.

**Us:** essentially all of our work after 2026-12-05 was reordering — fusion weights (ALPHA 0.35/0.6/0.9/1.2), rank-1
floors, PubChem insertion depth, re-trained rankers. We were optimising the last 5% of the problem.

### 2.3 The winner deleted the heuristics we were adding

1st place lists what he refused to use:

> no library-cosine shields / no rank-1 locks or swap margins / no ppm-based reordering / no rules based on
> training-set membership / no NP-likeness overrides / no popularity term at ranking time

Our stack had **every one of these**: the APRIOR/UNIQ library shields, our E2PC1 and E2VL rank-1 locks, the PubChem
popularity prior tier, the NP-likeness panel, and `0.15 * (ln(1+SID) + ln(1+PMID))`-style popularity features inherited
from the fork. 11th place reasoned his way to the same conclusion a priori: he suspected the hosts "knew how effective
heuristics like publication counts could be" and would design the private set to defeat them. He was right.

Note that 4th place *did* keep library protection (cosine >= 0.95 with a 0.03 lead) and still placed 4th, so these rules
are not automatically fatal — but they were a small, risky part of a solution whose core was sound.

### 2.4 Validation: they built one they trusted, then ignored the public LB

- **4th place:** 4,499 development molecules, grouped by structure (498,699 spectra / 256,710 structures), with the
  three classes **each weighted 1/3 and the weights fixed before any model selection**, because class 2 was 84.4% of
  the panel. They state plainly: "we used balanced CV to compare models rather than predict the leaderboard". They also
  replayed Stage 1's actual output lists for 635 molecules, misses included, and excluded 755 holdout keys from adapter
  training.
- **11th place:** "To set a performance target, I looked beyond the public leaderboard and studied the state of the art
  in the field. I estimated that a score equivalent to about 0.40 on the public leaderboard could put me in contention
  for a gold medal."
- **23rd place:** one fixed 5-fold split, grouped by the scorer's structure key, held constant for the whole
  competition; new data only ever added to the training side.
- **1st place:** "I don't treat eval as truth: I'd much prefer an idea that makes sense but scores less than one that is
  incoherent and scores better." He also names his own eval problem: "accidental data sharing between eval and
  training" made it unpredictive for natural products.

**Us:** we had a holdout, but it was Engine-2-alone, class 1+2 only, with no class 3 answers in its pools. It predicted
+0.077 for the PubChem extension (LB: -0.042) and +0.043 class 1 for the e2p rows (LB: -0.025). After it failed twice we
did not rebuild it — we switched to **buying information with submissions**, which is how we spent the last 10 days
measuring a 125-molecule noise floor. We also never fixed the deeper problem: the end-to-end replay was declared
infeasible on 2026-12-09 because train structures leak into the pools. 4th place solved that exact problem with a
coordinator holding the answer key and excluding catalog membership from the features.

### 2.5 Scale of the modelling

| | Ours | 2nd place | 4th place |
|---|---|---|---|
| Own trained models | fpnet2 + Engine-2 rankers (HistGBM) + FragFormer | GLACIER + FPNet + 4 spectrum->SMILES models | 7 families x 5 checkpoints = 35 scorers + 4 Transformers x 5 LoRA adapters |
| Simulated spectra | none | 29M (6M structures) | 1.5M (FIORA-v2, 250k structures) |
| Ranker | RRF of two lists, one scalar weight (ALPHA) | listwise + rank term | 36 LightGBM + 12 XGBoost + 4 ListNet, then 3 gated rankers |
| Features | fork's, inherited | - | 106 per candidate |

## 3. The eligibility question, settled

This one we got right, and it cost us nothing. 2nd place dropped their best public score (0.569) three days before the
deadline for the same two reasons we identified: public-stack components "had no training or generation code that we
could find, and one external library contained NIST-derived rows". Our compliance audit reached the same conclusion
independently in early December, and our 2026-12-11 finding that E2A itself restores three code-less tiers was correct.

The lesson is not that we were wrong to care. It is that we spent weeks rebuilding an eligible copy of a stack that was
worth 0.36 privately. **Eligibility work on a weak core is wasted work.**

## 4. What to do differently next time

1. **Build the trustworthy evaluation first, and make it structural.** Group by the scorer's own key, fix the split on
   day one, weight the classes as the metric does (or equally if the mix is unknown), fix those weights before selecting
   anything, and replay the pipeline's real output lists including misses. Budget a week for this before any modelling.
2. **Never spend a submission to resolve a difference smaller than the LB's noise.** Here the public set was ~125
   molecules: one rank-1 change was worth ~0.008, so nothing below ~0.03 was real. Compute that number on day one and
   write it down.
3. **Find the bottleneck by counting, not by scoring.** "How often is the answer absent from the list?" is a cheap
   question with a decisive answer, and both 23rd and 33rd place got their biggest gains from it. We never measured it.
4. **Attack the highest-weight class with a method suited to it.** 52% of this metric was molecules absent from every
   database. Retrieval cannot win there at all; only generation can. Pick that fight in week one, not week six.
5. **Do not fork a public stack.** Everyone has it, it is tuned to the public metric, and in this competition every
   fusion with it landed in 0.36-0.45 regardless of public score. Build a small honest pipeline and grow it.
6. **Be suspicious of any rule that reads metadata instead of physics** (popularity, publication counts, database
   membership, NP-likeness). The hosts can and did design against them.
7. **Pick finals by the trusted evaluation, not the public score.** Four teams in the top 40 published a better
   unselected submission than the one they picked. 2nd place gave up 0.018 of public score and gained 0.059 of private.

## 5. What we keep

A complete pipeline with open build code, an Engine-2 rebuild with our own candidate pool and rankers, a VT tier
builder, an ext-library build, a compliance audit that matched the 2nd place team's independent conclusion, and a dated
record in `research/` of every probe and its outcome. The engineering was sound; the targeting was not.

---

# Addendum: the 1st place architecture and the public/private scatter (2026-12-16)

Source: the architecture diagram and public-vs-private scatter supplied by the user. These add mechanism, which the
write-up did not. Corrections to the body above are marked.

## A. The scatter: we were inside the pile-up, not near it

| Fact | Number |
|---|---|
| Teams stacked in public 0.529-0.536 | 2,158 |
| Teams on one *exact* public point 0.532 -> private 0.370 | 797 |
| Teams with public >= 0.50 that crashed to <= 0.40 private | 97.6% |
| Public #1 (0.595) | -0.209 -> private 0.386, rank #253 |
| MarvinTMB | public 0.529 (#2,453) -> private 0.509 (#1), drop of only **0.020** |

Correction to section 1 above: MarvinTMB's public score was **0.529**, not "below the top notebooks" in absolute terms
— he was 2,453rd *because 2,158 teams were tied around him*. The public board was not a ranking, it was a pile-up of
near-identical forks. Our fork at 0.514 / ~0.36 sat on the same wall as the 797.

The diagonal "no overfitting" line on the scatter is the key object: the winner is the only point near the top that is
also near the diagonal. Everything at public >= 0.50 is far below it.

## B. The architecture, and the six mechanisms we did not have

Stage 1 (catalogue): mass + analog search at +-10 ppm with spectral neighbours, ~10k mass-matched isomers narrowed to
~100 by inverse transformers (per-scan m/z + fragment attention), then a LightGBM base ranking.
In parallel, a **de novo SMILES writer**. Then a **fragmentation-physics ensemble** of three orthogonal families
(7 models, weights 0.40 / 0.40 / 0.20), and a **29-parameter, two-arm decision layer**.

### 1. An explicit absence probability, p_absent
The IsoFormer family **predicts the probability that the correct answer is absent from the catalogue**, and Arm 2 of
the decision layer is a 6-feature "absence gate" pi(q) that decides per query how to interleave the database list with
the de novo list.

**Ours:** a single global constant, `ALPHA = 0.6`, fusing two lists for every molecule alike. We spent our last five
submissions sweeping that one scalar (0.35 / 0.6 / 0.9 / 1.2) — i.e. we were hand-tuning a global constant where the
winner had a learned per-query gate, on precisely the question the 52%-weight class turns on. This is the single
sharpest architectural contrast in the whole comparison.

### 2. Negative evidence: missing peaks are penalised
The forward DAG models "penalise predicted peaks that are missing" from the measurement.

**Ours:** every scorer we used rewarded explained peaks. A candidate that should have fragmented loudly and did not was
never punished for it. For separating same-formula isomers, absent-but-expected peaks carry much of the information.

### 3. De novo sampling at scale, with the prior divided out
512 unguided SMILES samples per query, ranked post-hoc by **PMI: log p(m|s) - log p(m)**.

**Ours:** <=3 analog edits inserted after rank 3. Note what PMI does: subtracting log p(m) removes the model's own
frequency/popularity bias. That is the *principled* form of "no popularity term at ranking time" — not a rule that
forbids popularity, but a score that cancels it. We instead added popularity as a feature (the PubChem prior tier).

### 4. Reordering is confined to formula buckets
Arm 1 "reorders only inside each formula bucket" and "preserves Stage-1 cross-formula slots".

**Ours:** RRF fusion reordered globally, so evidence that only discriminates isomers was allowed to move candidates
across formulas. 23rd place independently did the same thing as the winner (GLACIER within formula groups,
"candidates could move only among the positions their group already occupied") and got 0.6560 -> 0.7929 from it.

### 5. Three *orthogonal* families, not an ensemble of similar models
Forward fragmentation (DAG), axial comparative (isomers side by side, per peak), tree cross-attention (peak to
substructure). Plus latent-CE sweeps for unknown collision energies and zero-CE TTA. One family explicitly includes a
**strictly RAG-free** member (0.08) alongside a paired-RAG member (0.12) — i.e. a model that cannot lean on retrieval.

**Ours:** fpnet2 plus HistGBM rankers plus a FragFormer, all consuming broadly similar fingerprint/peak-overlap views,
fused by rank. His footnote 2 names our failure mode exactly: "lossy solutions such as LightGBM ranker that only saw
scalar features".

### 6. The decision layer is 29 parameters
Two arms, 29 parameters, both learned.

**Ours:** a growing pile of hand-written rules (APRIOR, UNIQ, NPX, NPF, E180X, NLC, H1-style shields, rank-1 floors,
PC floors, STRAT) layered over a scalar fusion weight. Every one was accepted on public-LB or a broken holdout.

## C. What this changes about the diagnosis

The body of this document said our error was targeting (chasing public LB, forking the stack, ignoring class 3). That
stands. The diagram adds that it was also **architectural, in a way that follows from the targeting**: because we never
had an honest measurement of "is the answer even in my list?", we never built the component that acts on it
(p_absent -> absence gate -> de novo interleaving). We substituted a global constant and then tuned it on noise.

Still not available: per-molecule ground truth. The answer key was not released (competition files are only
train.parquet, test.parquet, sample_submission.csv). Late submission remains open and returns a private score, so
component ablations against the real test set are still measurable if wanted.
