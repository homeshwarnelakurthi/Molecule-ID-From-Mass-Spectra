# What is new in the public notebooks since 0.482 (snapshot 2026-11-10)

Sources: `research/raw/notebooks_1110/*` (read only, nothing executed), `kaggle datasets metadata/files` for the two
library datasets, and `research/raw/notebooks/popwenman_casmi26-scorer-train-v80.txt`. Baseline knowledge is in
`public_notebooks_analysis.md`.

**Lineage.** popwenman Gold Apex V22 + mass prior (0.481) → ozertuu "From Peaks to Structures" adds the ExtLib rank-1
overlay at TAU 0.85 and POP_W/SPEC_W 0.12. That scored 0.482 on his page and 0.478 when alexchilton reran it, single
scorer. Then TAU 0.80 (0.484), then the v80 scorer kernel attached (0.487). Facts from the dumps:
- guhongbin v589 is byte-identical to alexchilton 0.487.
- guhongbin v591 "massbank-only" has the same code with the takumuhata dataset detached. No score is shown, so the two
  libraries' shares are not isolated.
- zz3t3rn41 v42 and ozertuu's "0.500" notebook add small rank-1 rules on top of this.
- heliosli 0.488 is a separate branch with de novo generation.

## The two external libraries

| | samartalwar MassBank harmonized | takumuhata casmi26-extlib |
|---|---|---|
| Content | 139,744 MassBank spectra (98k positive, 41k negative), 20,204 InChIKeys, Morgan/MACCS FP, per-record licence/authors. 648 CASMI-2012/2016 records are flagged `is_casmi_subset` (the overlay drops them) | "GNPS+MassBank+MoNA merged", about 200k spectra: `ext_meta`, `ext_mz.npy`/`ext_in.npy` (fixed-width peak arrays, 103 MB each), `ext_mass`, `ext_fp_keys`, `coconut_index` |
| Licence | Dataset CC BY-NC-SA. Upstream is mixed CC0 to CC BY-NC-SA; ND records are excluded. The build pipeline is documented | Labelled CC0, but there is **no description and no build code**. That relabels mixed upstream licences |
| Banned-data risk | Low. MassBank contains no NIST or METLIN spectra | **Unclear.** GNPS has the `GNPS-NIST14-MATCHES` library, whose labels come from NIST14 matches. Its inclusion cannot be ruled out without the metadata. It also fails the "construction must be shown" bar (#753662) |

**How the libraries are used.** Only one post-hoc rank-1 overlay uses them (`_apex_extlib_overlay`). They are not a
candidate source for the ranker and do not feed reranking features.
1. For each test spectrum, look up references of the same polarity within 10 ppm + 0.002 Da of the precursor.
   - MassBank precursors are rebuilt as exact mass ± H, so in practice only [M+H]+ and [M−H]− references can match.
2. Compute a greedy one-to-one sqrt-intensity cosine at 0.015 Da tolerance.
3. Take the best reference with at least 4 matched peaks and cosine ≥ 0.80.
4. If the pipeline's own train-library match is below 0.90, the reference's SMILES goes to rank 1. It is moved up if it
   is already in the list; otherwise it is inserted and the list is truncated to 25.
   - Bug: there is no InChIKey14 deduplication on insert.

## Table of new techniques

| Technique | Mechanism | Claimed public-LB gain | Prize-eligible? | Transfers to us? |
|---|---|---|---|---|
| ExtLib rank-1 overlay | As above | TAU 0.85→0.80: **+0.006** (0.478→0.484). TAU 0.75, K 3 and LIB_TAU 0.95 were flat. At 0.85 it was about flat. October MassBank overlays (cosine 0.50 / margin 0.10) gave +0.002-0.003 | MassBank part **yes** (open, documented, NC allowed since 10-17). takumuhata **unclear/risky** (no build code, possible NIST14-derived labels) | **High.** Our library search covers train only. Add MassBank/MoNA/GNPS as references *and* as candidate structures |
| v80 second scorer | sanpier kit (Apache-2.0) run verbatim with epochs 16→80, `train.parquet` only (`external_paths=[]`), about 2-3 h on a T4. Combined as 0.5·z(public v1) + 0.5·z(v80) on ranks 2-25 | **+0.003** (0.484→0.487). This is confounded: the LOTUS backfill was detached in the same run | **Yes** (public training script, competition data only) | **Medium.** A contrastive spectrum↔candidate score as a LambdaRank feature |
| POP_W, SPEC_W 0.10→0.12 | Doc-prior weights on ranks 2-25 | 0 (0.478 either way) | yes | already covered by our ranker features |
| MSI-1 library promotion (ozertuu 0.500, zz3t3rn41 v42) | If the leader has no deposited spectrum (`spec_map` 0) and rank 2 (v42: rank 2 or 3) has one, with base and neural ranks both ≤3, they swap | "0.484 proven", not isolated | yes | Yes, as a feature: "structure has public spectra" |
| NP promotion at rank 1 | Runner is NP and the leader is not, neural prefers the runner, evidence margin ≥0.048, lib_max <0.80 | Not isolated. A similar zz3t3rn41 v35 rule reran at 0.477/0.474 | yes | Feature only; it is a hand gate |
| LOTUS InChIKey14 → `np_map` | is_np covers about 150k LOTUS structures | not isolated | yes (CC0/CC BY) | We already have LOTUS |
| Mass rule on ranks 2-4 (v42) | Leader >4.5 ppm off (was 5.0) and a candidate at ranks 2-4 within 2.8 ppm of −1.5 ppm (was ranks 2-3, 3.0 ppm) → swap | "+0.001 in v40" | yes | Feature: \|ppm+1.5\| |
| RR8 isomer reranker at α 0.25 (ozertuu "0.500") | LightGBM same-formula reranker; α 1.0 had cost −0.020 | 0.500 in the title only. ozertuu's titles do not survive reruns (his 0.482 page reran at 0.478) | yes | — |
| heliosli 0.488: FRIGID + E1 | Fold-safe FPNet fingerprint → formula-constrained de novo generation on a second T4. First structure inserted at **rank 2** when FP-similarity ≥0.7 and ≤30 heavy atoms; rank 1 never changes | Page 0.488 (0.486 version before). Per-part split unknown | Unclear: FRIGID checkpoint provenance, private heliosli datasets | **High conceptually** for our class-3 tier |
| heliosli PGN decoder v3 + verifier | 256 samples. A conditional logit over count, LL, FPNet cfp·z and MetFrag-lite, fitted on the 234-NP panel (top-1 14%). Pick goes to rank 2/3 if p ≥0.47 | in the 0.488 | Unclear (private `casmi26-denovo-v3`) | Yes: gate and slot rule |
| heliosli cvjoint | LightGBM joint ranker over all PubChem isomers of the rank-1 formula. Features: fold-safe FPNet, doc, RT model, NP. Swaps rank 1 at margin ≥2.66 (in-domain, 91% right on disagreements), rank 2 at ≥0.58 | in the 0.488 | Unclear (private RT model and ranker) | Medium: we already have LambdaRank |

Caveats:
- Rerun noise is about ±0.002-0.006.
- 0.487 vs 0.481 is about 1-2 molecules among the roughly 130 public ones.
- None of the rank-1 rules above was tested by an isolated submission.

## Top 3 recommendations for our pipeline (0.342), ranked by expected gain

1. **Our own documented external reference library: MassBank (samartalwar's build, or our own from MassBank-data), plus
   MoNA and GNPS public dumps.** Expected **+0.01-0.03** for us, more than the +0.006 the public pipelines got, because
   our base has no out-of-train spectral evidence.
   - Exclude `GNPS-NIST14-MATCHES`, any NIST- or METLIN-tagged record, and `is_casmi_subset`.
   - Keep the per-record licence. Publish the build script.
   - Use it in three places:
     - as extra references in our cosine/modified-cosine search, with ext_lib features;
     - as a candidate source: reference structures inside the mass window join the candidate set;
     - in a hard rank-1 rule: cosine ≥0.80, ≥4 matched peaks, train lib_max <0.9, same adduct, InChIKey14 dedup.
   - Do not use takumuhata's file as-is.
2. **Train the sanpier-kit contrastive scorer (v80 recipe, Apache, about 2-3 h T4 on Kaggle).** Feed z(score) and its
   rank as LambdaRank / stage-2 features, or z-ensemble it with our FP likelihood. Expected **+0.005-0.015**. It is
   eligible by construction.
3. **Class-3 insertion discipline, following heliosli.** Generated candidates may only take ranks 2-3 (never rank 1),
   and only when FP-similarity ≥0.7 to our predicted fingerprint, ≤30 heavy atoms, and the train/ext library match is
   weak. Add a small verifier: a logit over FP likelihood, MetFrag-lite explained intensity and sample count, fitted on
   the NP panel. Expected **+0.002-0.008**, mostly on the class-3-heavy private split.

A cheap fourth step: add "has public spectra / PubChem deposit", is_np(LOTUS) and |ppm+1.5| as ranker features rather
than hand gates (about +0.002).
