# Enveda CASMI 2026 — Competition Overview (all tabs)

Captured 2026-11-07 from https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra
Status: you have **joined** the competition (Kaggle CLI authenticated, `~/.kaggle/kaggle.json`).

## 1. Overview tab
- **Task:** predict the 2D structure (SMILES) of small molecules (natural products / NP-like) from LC-MS/MS spectra. Up to **25 ranked candidates per molecule**; predictions are **per molecule**, aggregating 1–16 spectra (median 3).
- **Host:** Enveda (Boulder, CO). Featured code competition. **$50,000**: 16k / 12k / 9k / 7k / 6k.
- **Stats (today):** 12,935 entrants, 5,456 participants, **4,905 teams**, ~107k submissions.
- **Timeline:** start 2026-09-14 · **entry & team-merger deadline 2026-12-07** · **final submission 2026-12-14 23:59 UTC**.
- **Metric: MRR@25.** Score per molecule = 1/rank of first correct guess (0 if none in top 25). Correctness = InChIKey first block (IK14) match after `RemoveStereochemistry` → RDKit **2026.03.3** `TautomerEnumerator().Canonicalize` → `MolToInchiKey[:14]`. Stereo and tautomers are free. Official code copied to [scripts/casmi_metric.py](../scripts/casmi_metric.py).
  - Solution rows may list several accepted SMILES (comma-separated) — still only the first hit counts.
  - Duplicate IK14s in your list waste slots → **always dedupe candidates by the metric key**.
  - Rejected if: missing columns, nulls, duplicate molecule_id, >25 guesses.
- **Code requirements:** Notebook submission, CPU or GPU **≤ 9 h**, **internet off**, output `submission.csv`. Public external data & pretrained models allowed.
- Acknowledges CASMI founders (Schymanski, Neumann). Citation authors include David Healey, Tobias Kind et al.

## 2. Data tab
| File | Content |
|---|---|
| `train.parquet` (3.03 GB) | ~2.54M spectra, **275,810 unique IK14**, labels (`normalized_smiles`, `inchikey14`, `molecular_formula`), 18 cols |
| `test.parquet` (4.8 MB) | **Visible file = placeholder made of training (enveda-180) spectra**; replaced by hidden test on rerun. Hidden ≈ **1,500 spectra / ~400 molecules**, all **Bruker timsTOF**, monoisotopic mass 157–1,159 Da (median 348) |
| `sample_submission.csv` | `molecule_id,smiles` (semicolon-joined) |

**Novelty classes (shares hidden):** 1 = in public spectral libraries · 2 = known structure (PubChem / COCONUT) but no public spectra · 3 = novel, not in PubChem (de novo needed).

**Test cleaning:** dropped spectra with precursor inconsistent with structure+adduct, base peak < 1,000 counts; removed peaks > precursor + 2 Da. **10 test adducts:** [M+H]+, [M+NH4]+, [M-H2O+H]+, [M-2H2O+H]+, [M+Na]+, [M+K]+, [M-H]-, [M-H2O-H]-, [M+CH2O2-H]-, [M+Cl]-.

**Training libraries:**
| ingest_lib | spectra | structures | notes |
|---|---:|---:|---|
| enveda-180 | 1,153,785 | 182,941 | same timsTOF as test, but synthetic drug-like chemistry |
| pluskal_ms2 (MSnLib) | 527,581 | 46,821 | Orbitrap, NCE |
| riken | 347,171 | 15,892 | plant specialised metabolites |
| gnps | 220,849 | 45,750 | largest NP collection, heterogeneous |
| massbank | 101,727 | 9,180 | |
| mona | 92,416 | 11,681 | |
| spectraverse | 50,933 | 9,631 | |
| msdial | 40,765 | 9,127 | |
| drug_plus | 2,545 | 2,539 | no CE metadata |
| **enveda-np-examples** | 1,151 | **250** | **closest to test**: NPs on the same instruments/pipeline |
| masaryk | 652 | 416 | |

Collision energy: use `collision_energy_ev` (NCE converted with NCE×precursor_mz/500). Host-suggested resources: MIST-CF, SIRIUS, matchms, GNPS suspect annotations, MassIVE, **GeMS/DreaMS**, FragHub. Data license CC BY-NC 4.0.

## 3. Rules tab (key points)
- Max team size **5**; **5 submissions/day**; **2 final submissions**.
- Winner licence **MIT/open source**; winners must deliver training + inference code and full reproducible write-up.
- External data must be public, free, equally accessible. **Update 2026-10-17 (host): CC-BY-NC open data is allowed. NIST is NOT allowed, nor anything derived/trained on it.** METLIN also not allowed.
- Host-confirmed OK (thread 748270): train.parquet & models trained on it, MassSpecGym + models (GLACIER/ICEBERG), DreaMS, ChEBI, LIPID MAPS, CFM-ID 4, newer GNPS/MassBank/MoNA, GNPS-NIST14-MATCHES, Enveda-180 Zenodo, PubChem (and subsets), COCONUT.

## 4. Code tab
~1,000 public notebooks. Downloaded the 19 most important to [raw/notebooks](raw/notebooks). The top of the board is essentially **one lineage**:
Gluzdov "Data Behind Spectra to Structures" (0.465) → sanpier PubChem+Neural025 (0.466) → romanrozen leader-safe consensus (0.468) → alexchilton w_mid 0.75 / Tamrazov fragment check (0.472) → busyaprime merge (0.477) → midx dedup (0.479) → bgunshui neural ensemble (0.480) → Gold Apex V22 + mass prior (**0.481–0.482**). 103 of the 112 notebooks ≥ 0.46 attach `dmitriigluzdov/casmi26-attributed-v4g-reproduction-assets`.
Host tutorial (`inversion/casmi-denovo-tutorial-notebook`): transformer encoder over (m/z sinusoidal, intensity) peaks + BPE-SMILES decoder, sampling 25 candidates — a de novo starting point, weak alone.

**Public pipeline in brief:** candidates from train structures + COCONUT + PubChem tier (±10 ppm, fallback 30 ppm) + ChEBI/LIPID MAPS/PubChemLite → spectral-library match + FPNet fingerprint prediction (10,226 bits) + neural spectrum→structure scorer → ICEBERG/GLACIER forward-model and MetFrag-lite fragment checks for same-formula isomers → reciprocal-rank fusion `1/(3+b) + w/(3+n)` (w_top 0.25 on rank 1, w_mid 0.75 on ranks 2–25) → PubChem documentation prior `ln(1+SID)+ln(1+PMID)`, NP-membership bonus, timsTOF mass prior (true mass ≈ −1.5 ppm, 93% within ±3 ppm) → IK14 dedup → LOTUS backfill.
Key ablation: **removing PubChem-only candidates 0.464 → 0.409** (class-2 answers live outside train+COCONUT).

## 5. Models tab
Only 3 community models: "ModelBuddy" (0.089), an MS/MS→4096-bit Morgan fingerprint projector, and DreaMS (default).

## 6. Leaderboard (2026-11-07)
1. Shehab Alshehabi 0.537 · 2. Oleksandr Parfionov 0.528 · 3. Savko 0.525 · 4. democat 0.512 · 5. pikachu 0.504 · … ~20th ≈ 0.488. Best public notebook ≈ 0.482.
Public LB ≈ 31% of test ≈ **125 molecules → one molecule ≈ 0.004–0.008**. Heavy noise; shake-up risk on private (69%), possibly more class-3-heavy (speculation, thread 755039).

## 7. Discussion highlights (see discussion_synthesis.md for full)
- Community class-share estimate ≈ **28% / 20% / 52%** (class 1/2/3) from LB fitting (748524).
- **Popularity-prior trap:** answer is #1 by PubChem popularity for 67% of enveda-np-examples but ~0% of no-public-spectra molecules; locally +0.50 MRR, on LB only +0.075 (748068).
- In-silico fragmentation ranker features lifted a class-2-like split 0.50 → 0.63; analog features → 0.66; on LB +0.03–0.04 (748524).
- Public notebook gains were never CV-validated (748068). Class-3 improvements rarely transfer to LB (751300).

## 8. Local environment
- Data in [data/](../data). Project venv `.venv` (pandas 3.1, pyarrow 26, rdkit 2026.09 — **metric pins 2026.03.3**, install that version for exact scoring).
- Machine: 15.7 GB RAM, **no NVIDIA GPU** → train on Kaggle (≈30 GPU h/week) or cloud.
