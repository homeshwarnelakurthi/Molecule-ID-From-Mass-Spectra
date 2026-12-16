# Molecule Identification from Mass Spectra — Enveda CASMI 2026

This repository holds the code, experiments and research record of team **homi** for the Kaggle competition
[Enveda CASMI 2026 – Molecule ID From Mass Spectra](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra).

**The task:** given the tandem mass spectra (MS/MS) of an unknown natural product, return a ranked list of up to 25 candidate structures (SMILES).

**Scoring:** mean reciprocal rank at 25 (MRR@25), computed on the stereo-free, tautomer-canonical first block of the InChIKey (14 characters). Molecules fall into three classes, which are weighted as follows:

| Class | Meaning | Weight |
|---|---|---|
| 1 | Structure has a reference spectrum in a public library | 0.28 |
| 2 | Structure is in PubChem but has no reference spectrum | 0.20 |
| 3 | Novel structure, not in any database | 0.52 |

The hidden test set is natural products measured on a Bruker timsTOF instrument.

---

## 1. Status — final

The competition closed on 2026-12-14. **Final result: private MRR@25 0.371 (best of our 39 submissions), rank 3,451 of
7,276 teams.** The winner scored 0.509; the prize line (5th) was 0.463.

| Item | Public LB | Private LB |
|---|---|---|
| Best own pipeline (`v12`) | 0.366 | 0.337 |
| Best prize-eligible submission (`E2A`) | 0.472 | 0.361 |
| Best private score we achieved (`E2ENS`) | 0.459 | **0.371** |
| Shared public stack, run unmodified (diagnostic only, not prize-eligible) | 0.514 | ~0.36 |

The public leaderboard scored only about 125 molecules, so one molecule moved to rank 1 was worth roughly 0.008 and the
standard error of a score was about 0.035. It turned out to be almost pure noise at our score level: across our last
ten submissions the public score moved between 0.430 and 0.472 while every private score stayed inside 0.348–0.371.
The leaderboard collapsed accordingly — 97.6% of teams above 0.50 public fell to 0.40 or below in private, and 797
teams shared one identical public point (0.532 → 0.370).

**Read this first: [`research/postmortem_vs_winners.md`](research/postmortem_vs_winners.md)** — a comparison of this
work with the 1st, 2nd, 4th, 11th, 23rd and 33rd place solutions, what we got wrong, and why.

## 2. Repository layout

```
.
├── scripts/                 Source code
│   ├── baseline/            Main pipeline (v1–v16): candidates, fingerprint models, rankers, stage 2, generation tiers
│   ├── class3/              Novel-structure (class 3) analog generation, gating and simulations
│   ├── engine2/             Eligible rebuild of the second ranking engine of the public stack
│   ├── vt/                  Eligible rebuild of the virtual natural-product tier (one-step derivatives + prior)
│   ├── data/                Candidate-database and external-spectral-library builders (COCONUT, LOTUS, PubChem, ...)
│   ├── validation/          Holdout construction, scorer and leaderboard-noise simulation
│   ├── analysis/            Read-only studies (headroom, same-formula swap replay)
│   ├── recall_diag/, features/, eda/   Diagnostics, feature studies and exploratory analysis
│   └── casmi_metric.py      Local copy of the official metric
├── kaggle_pkg/              Kaggle kernels and dataset manifests (all private on Kaggle)
│   ├── kernel/              Shipped kernel for our own pipeline (v12 configuration)
│   ├── artifacts/           Code mirror and training kernels packaged as the `casmi26-baseline-artifacts` dataset
│   ├── exp356_clean/        Prize-eligible variant of the shared public stack (see §4)
│   ├── exp356_e2/, exp356_vt/, exp356_p1/   Variants used to locate and recover the eligibility cost
│   ├── engine2_*/, vt_*/    Kaggle jobs that generate the eligible Engine 2 rows and virtual-tier data
│   ├── ablation_a|b|c/      Controlled ablations (public FPNet, retrieval loss, spectrum-scorer kit)
│   └── fwd_models/          Wrapper and manifest for the ICEBERG / GLACIER forward models (MassSpecGym checkpoints)
├── research/                Written research record (see research/README.md for the reading order)
│   ├── reverse_eng_1124/    Reverse engineering of the public 0.49–0.51 notebooks and the eligibility audit
│   └── *.md                 Competition overview, data analysis, validation design, ablations, rulings
└── reports/                 Strategy reports
```

The following are **not** in the repository, by design:
- **Competition data:** licensed CC BY-NC, not redistributable.
- **Everything derived from the competition data:** model weights and candidate tables.
- **Third-party notebooks and vendored third-party code:** used for analysis only.

The `.gitignore` file lists each of these groups.

## 3. Our pipeline (`scripts/baseline`, shipped as `v12`)

1. **Candidate generation:**
   - library structures from `train.parquet`;
   - COCONUT and LOTUS natural products;
   - a mass-windowed PubChem tier;
   - de-duplication on the metric key.
2. **Spectrum → fingerprint models:** PeakFormer networks (`fp_model2.py`, `fpnet2*.pt`), trained only on the training split.
3. **First-stage ranker:** LightGBM LambdaRank over library similarity, fingerprint likelihood, mass error and database membership (`ranker.py`).
4. **Stage 2:** a second LambdaRank model on the top 300 candidates (`stage2.py`). It adds:
   - fragment-explanation features (`frag.py`);
   - analog-propagation features (`analog.py`);
   - ICEBERG and GLACIER forward-model similarity on the top 60 (`fwd_features.py`);
   - a PubChem popularity prior (`build_pubchem_pop.py`).
5. **Class-3 generation tier:** one-step biotransformation analogs of confident library neighbours, inserted below the leader under a gate (`gen_tier2.py`).

## 4. The shared public stack and its eligible variant

Since late November the strongest public notebooks (LB 0.487–0.514) have all run the same stack, a frozen 0.465 pipeline plus a series of overlays. Its layers, constants and measured contributions are documented in
[`research/reverse_eng_1124/SYNTHESIS.md`](research/reverse_eng_1124/SYNTHESIS.md).

**Prize rule:** every model and data asset must have open build code and be built from permitted data. Several assets of the public stack fail this rule. The audit is in
[`research/reverse_eng_1124/exp356_eligibility.md`](research/reverse_eng_1124/exp356_eligibility.md).

**How `kaggle_pkg/exp356_clean` deals with them:** it removes or replaces every such asset, and each edit is marked `# CLEAN:` in the notebook.
- **Engine 2:** its ranker rows have no build code.
- **Virtual tier, FR 3-25 re-ranker, scorer-v2 and x1full:** no build code.
- **External libraries:** replaced by our own NIST-free build.

**What it costs:** removing these assets costs about 0.096 on the public LB (0.514 → 0.418). That cost is currently being located and recovered with eligible rebuilds:
- [`scripts/engine2`](scripts/engine2) and [`research/engine2_rebuild.md`](research/engine2_rebuild.md);
- [`scripts/vt`](scripts/vt) and `research/vt_rebuild.md`.

## 5. Experimental method

- **Holdout:** 1,750 pseudo-test molecules with structure-disjoint training (`scripts/validation`, [`research/validation_design.md`](research/validation_design.md)).
- **Statistics:** each change is evaluated with a paired, class-stratified bootstrap. A change is accepted only when:
  - the 95% confidence interval is above zero;
  - there is no loss on the 250 natural-product examples, which are closest to the test set;
  - for rules that were tuned, it holds on a separate lockbox.
- **Rank-1 policy:** a secondary signal may reorder ranks 2–25 but may not replace rank 1. Three independent experiments support this (§6).
- **Leaderboard probes:** used only for questions the holdout cannot answer, such as behaviour on the hidden timsTOF data or class-3 effects. Each probe records its predicted score in the submission message before the result is known.

## 6. Results

### Leaderboard submissions (public LB)

| Submission | Change | Public LB |
|---|---|---|
| v10 | + ICEBERG / GLACIER stage-2 features | 0.356 |
| v11 | + PubChem popularity prior | 0.366 |
| v12 | + gated class-3 generation tier | **0.366** (own best) |
| v13a | + class-3 detector | 0.356 |
| v15 | + exact library-duplicate promotion | 0.366 |
| v16a | first-stage leader forced to rank 1 (diagnostic) | 0.298 |
| v16b | blended rank-1 choice (diagnostic) | 0.321 |
| exp356-clean v5 | eligible variant of the shared public stack | **0.418** (eligible best) |
| exp356 as-is | shared public stack, unmodified (diagnostic, not eligible) | 0.514 |
| exp356-p1, exp356-e2 | bisection of the eligibility cost | pending |

### Holdout ablations (negative results are kept on purpose)

| Experiment | Effect on weighted MRR | Record |
|---|---|---|
| Public fold-safe FPNet in place of ours | −0.054 alone, no fusion gain | `research/ablation_lineage_fpnet_crosseval.md` |
| Retrieval-loss fingerprint training | −0.137 | `research/ablation_retrieval_loss.md` |
| Spectrum-structure scorer kit, retrained fold-safe | −0.003 with the public fusion recipe | `research/ablation_scorer_kit_crosseval.md` |
| Same-formula rank-1 swap by forward-model agreement | −0.0068 [−0.011, −0.003] | `scripts/analysis/same_formula_swap.py` |
| Forward-model re-ordering of generated class-3 candidates | +0.001, CI includes 0 | `kaggle_pkg/class3_fwd_verify` |

## 7. Compliance

- **Banned data:** no NIST, METLIN or SIRIUS / CSI:FingerID / CANOPUS-derived data is used. External spectral libraries are rebuilt from MassBank and GNPS, with NIST-labelled rows removed.
- **Permitted sources** (following the host's rulings): `train.parquet`, the natural-product examples, COCONUT, LOTUS, NPAtlas, PubChem, ChEBI, LIPID MAPS, PubChemLite, MassSpecGym ICEBERG / GLACIER checkpoints and DreaMS.
- **Where the rulings are recorded:** [`research/discussion_synthesis.md`](research/discussion_synthesis.md) and [`research/compliance_audit.md`](research/compliance_audit.md).
- **Kaggle visibility:** all kernels and datasets on Kaggle are private until the competition ends.

## 8. Reproducing

- **Kaggle-side:** heavy computation runs as Kaggle kernels. Each folder under `kaggle_pkg/` contains a `kernel-metadata.json` and can be pushed with `kaggle kernels push -p <folder>`.
- **Local:** local work only builds code and packages. See [`scripts/reproduce_all.md`](scripts/reproduce_all.md) for the end-to-end order:
  1. data builders;
  2. fingerprint-model training;
  3. ranker training;
  4. stage 2;
  5. the submission kernel.

The Python environment is listed in `requirements.txt`.

---

## 9. Licence and attribution

Our own code and writing is MIT (see `LICENSE`). Third-party code we adapted, the Kaggle assets our notebooks
consumed, and the upstream structure/spectral databases are all listed in [`NOTICE`](NOTICE), with their licences.

Not included here: the competition data (CC BY-NC, no redistribution) and the 28 built notebooks that embed a
third-party pipeline as `FROZEN_B64`. The scripts that build those notebooks are included.
