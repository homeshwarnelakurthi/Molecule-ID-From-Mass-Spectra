# Enveda CASMI 2026 — Research Master Document

Last updated 2026-11-09. Competition: https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra
Final deadline **2026-12-14** (team merge / entry **2026-12-07**). Public LB top: 0.537; best public notebook ≈ 0.482.

## Reports (read in this order)
| # | File | What it covers |
|---|---|---|
| 0 | [00_competition_overview.md](00_competition_overview.md) | All Kaggle tabs: overview, metric, data, rules, code, models, leaderboard |
| 1 | [discussion_synthesis.md](discussion_synthesis.md) | All 149 forum threads: host rulings (quoted), leaks, data fixes, insights, 15 takeaways |
| 2 | [public_notebooks_analysis.md](public_notebooks_analysis.md) | Reverse-engineered 0.48 public pipeline, constants, ablations, eligibility risks |
| 3 | [literature_survey.md](literature_survey.md) | SOTA retrieval / de novo / forward models / formula tools, NIST-risk & licences |
| 4 | [eda_report.md](eda_report.md) | Data analysis: libraries, domain shift, electron offset, label noise, preprocessing |
| 5 | [validation_design.md](validation_design.md) | Local holdout protocol + noise model |
| 6 | [strategy_plan.md](strategy_plan.md) | 5-week plan to top-5 (+ corrections section at the end) |

Raw material: `raw/discussion/` (149 threads), `raw/notebooks/` (~50 notebooks), `raw/datasets_meta/`, `raw/metric/`. Code: [scripts/](../scripts) — `casmi_metric.py` (official metric), `validation/` (holdout builder, scorer, noise sim), `eda/`, `kaggle_scrape.py`. Holdout: `data/holdout/` (1,750 pseudo-molecules, 5,610 spectra; class 1/2/3 = 371/846/533).

## The 12 things that matter most
1. **Metric:** MRR@25 on stereo-stripped, tautomer-canonical InChIKey14 (RDKit 2026.03.3). Rank 1 is worth as much as ranks 2–25 combined → protect the leader; dedupe by metric key.
2. **Test:** ~400 NP-like molecules on Bruker timsTOF, 1–16 spectra each, 10 adducts. Visible `test.parquet` is enveda-180 copies — useless for validation.
3. **Classes** (shares hidden): community estimate ≈ 28% library-known / 20% PubChem-COCONUT-known / 52% novel; private (69%) may be more novel-heavy.
4. **LB is noise-dominated:** ~125 public molecules, 1 molecule ≈ 0.004–0.008, public-score SD ≈ 0.04, public–private gap SD ≈ 0.05. Decide on the holdout, not the LB.
5. **Public 0.48 = one forked lineage** tuned on the LB with no CV; much of it is **not prize-eligible** (no training code for FPNet/engine-1/ranker-features).
6. **Host rules:** external public data incl. CC-BY-NC OK; **NIST and anything trained on it banned**; METLIN, SIRIUS/CSI:FingerID not allowed; PubChem, COCONUT, LOTUS, NPAtlas, ChEBI, LIPID MAPS, HMDB, MassSpecGym, GLACIER/ICEBERG, DreaMS, CFM-ID 4, FRIGID, DiffMS OK. Winners must deliver full training + inference code (MIT).
7. **Candidate coverage first:** PubChem-only candidates are worth ~0.05 on LB (0.464→0.409 without them) — but blind PubChem expansion without good ranking hurts.
8. **Isomer ranking is the main lever:** ~98% of wrong winners have the true formula. Fragment-explanation features in a LambdaRank ranker and forward-model (GLACIER/ICEBERG) similarity are the proven levers.
9. **Popularity-prior trap:** PubChem popularity is huge on library NPs (+0.50 CV) but small on real class-2 (+0.075 LB). Validate on non-public-spectra structures (enveda-180 holdout split).
10. **Data fixes:** subtract 0.000548 Da from enveda positive-mode m/z (electron offset fixed only in hidden test); repair pluskal formate adduct mislabels; dedupe 47k duplicate spectra; recompute IK14.
11. **De novo is weak everywhere** (single-digit % top-1 after audits). Class-3 gains come from analog/biotransformation candidates inserted below confident leaders.
12. **Compute:** no local GPU; Kaggle ≈ 30 GPU-h/week, 9 h per submission (public pipeline ≈ 2h40m). 5 subs/day, choose 2 finals: one LB-safe, one holdout/private-robust.

## Recommended build order (from strategy_plan + literature + notebook review)
1. Eligible baseline: library search (entropy/cosine, adduct-aware) + candidate pool (train + COCONUT/LOTUS/NPAtlas/ChEBI/LIPID MAPS + mass-filtered PubChem) with metric-key dedup → score on holdout.
2. Self-trained spectrum→fingerprint / contrastive scorer (DreaMS or MassSpecGym-pretrained, fine-tuned on train incl. timsTOF), with training code.
3. LightGBM LambdaRank ranker over: library sim, FP sim, fragment explanation (1–2 bond cuts), forward-model sim (GLACIER/ICEBERG), mass error (corrected prior), NP/database membership, popularity (weak), adduct consistency.
4. Rank-1 confidence gate + leader-safe fusion.
5. Class-3: analog propagation / biotransformation candidates, frozen-score insertion.
6. Ensembling, runtime hardening, two-submission selection.
