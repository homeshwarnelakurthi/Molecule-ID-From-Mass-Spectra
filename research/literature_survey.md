# Literature & Resources Survey: Enveda CASMI 2026

Compiled 2026-11-07, five weeks before the final deadline of 2026-12-14. The competition context is in [00_competition_overview.md](00_competition_overview.md).

**Legend**
- **SR**: self-reported by the authors.
- **IV**: independently re-evaluated, mostly by *MassSpecGym in the Wild* (Liu et al., arXiv [2606.19624](https://arxiv.org/abs/2606.19624), ICML 2026; weights at [harrylau/msms-models](https://huggingface.co/harrylau/msms-models)).
- **NIST-free?**
  - ✅: the public weights were trained only on public data.
  - ⚠️: unclear, or a NIST-free variant has to be chosen or retrained.
  - ❌: the default weights were trained on NIST20/17 (banned by the host rule of 2026-10-17).
- **Kaggle-feasible?**: runs offline on a T4/P100 within 9 h for about 400 molecules / 1,500 spectra. Heavy pre-computation can be done offline and uploaded as a Kaggle Dataset.

> **Most important meta-finding.** MassSpecGym in the Wild audited 26 papers that report MassSpecGym results and found evaluation problems in **at least 17–18 of them**. The problems were data leakage, shortcut learning (SMILES-canonicalization artifacts in candidate sets, PubChem ranking bias) and implementation bugs. One example is the MIST attention-mask bug, where padding leaks into the softmax so the score depends on batch size. Treat any headline number from 2025–26 that this paper did not re-run with heavy suspicion.

---

## A. Spectrum → structure retrieval (classes 1 and 2)

### Corrected leaderboard: MassSpecGym retrieval, formula-known bonus track, Hit@1 (IV, Wild Table 3)
| Method | Hit@1 | Note |
|---|---|---|
| MIST 4M-aug (MSG train + leakage-free GLACIER synthetic spectra) | **40.31%** | best data-safe model |
| GLACIER forward-model retrieval (cosine to simulated spectra) | 39.47% | collision energy imputed |
| ICEBERG forward-model retrieval | 36.18% | |
| FLARE (Hassoun lab, 2026) | 22.66% | |
| MVP | 13.96% | |
| Nearest-neighbour spectral lookup | 13.13% | |
| JESTR | 11.82% | |
| MIST, no augmentation | 9.57% | |
| DreaMS + ChemBERTa alignment | 82.41% reported → **6.70%** after the fix | canonicalization shortcut |
| Chemformer two-stage | 63.89% → 7.60% | same shortcut |
| ChemBERTa SMILES-only classifier | 99.66% → 8.20% | does not use the spectrum at all |
| **PubChem default order (spectrum-blind)** | **49.98%** | **candidate-ranking prior bias** |
| Random | 3.06% | |

Two take-aways:
1. **Synthetic augmentation from a forward model (GLACIER) lifts MIST from 9.6% to 40.3%.** This is the biggest single verified gain in the field.
2. **Spectrum-blind priors are very strong.** Ordering candidates by PubChem popularity scores 50% Hit@1. Every CASMI since 2016 has confirmed this (section E).

Formula effect on MIST retrieval with mass-based candidates (IV, Wild Table 2):

| Formula used | Hit@1 |
|---|---|
| Ground-truth formula | 52.8% |
| Data-safe MIST-CF top-1 formula | 32.1% |
| No formula filter (original MassSpecGym MIST) | 14.6% |

Formula annotation is therefore worth roughly 2× in retrieval.

### Method comparison
| Method | Year | Key metric | Code / weights | License | NIST-free? | Kaggle-feasible? |
|---|---|---|---|---|---|---|
| **CSI:FingerID / SIRIUS 6** | 2015–25 | CASMI 2016 top-1 ≈34% (SR, contest); CASMI 2022: 57/222 structures correct (IV, organizer table) | [boecker-lab/sirius](https://github.com/boecker-lab/sirius). Fingerprint prediction runs as a web service and needs an account | GUI AGPL; models closed | ❌ the internal training data includes licensed NIST | ❌ no offline CSI web service; SIRIUS fragmentation trees (formula only) can run locally |
| **MIST** (Goldman et al., Nat. Mach. Intell. 2023) | 2023 | MSG mass-candidates 14.6% (SR) → 9.57% formula-known no-aug; **40.3% with 4M-aug** (IV) | [samgoldman97/mist](https://github.com/samgoldman97/mist), [coleygroup/MIST](https://github.com/coleygroup/MIST); MSG-trained ckpt Zenodo 11580401; **4M-aug ckpt in harrylau/msms-models** | MIT code | Original paper ckpt ❌ (NIST20). MSG / 4M-aug ckpts ✅ (MSG excludes NIST; 4M-aug uses GLACIER trained on the MSG split) | ✅ small model, ms per spectrum. Subformula assignment is CPU work. **Use the v1.5 bug-fixed encoder** |
| **MIST-CF** (formula) | 2023 | see D | coleygroup | MIT | ❌ original; ✅ data-safe v1.5 release | ✅ |
| **JESTR** (Kalia et al., Bioinformatics 2025) | 2025 | 11.8% (IV) | [HassounLab/JESTR](https://github.com/HassounLab/JESTR) | MIT-like | ✅ when trained on MSG/NPLIB1 | ✅ but weak |
| **FLARE** (Chen et al., bioRxiv 2026) | 2026 | 22.7% (IV) | HassounLab | ? | ✅ | ✅ |
| **SpecBridge** (Wang et al., arXiv [2601.17204](https://arxiv.org/abs/2601.17204)) | 2026 | MSG Recall@1 84.7% (SR, via aggregator) | [HassounLab/SpecBridge](https://github.com/HassounLab/SpecBridge) | ? | ✅ (DreaMS + ChemBERTa) | ✅. **Same DreaMS→ChemBERTa design that the Wild paper caught at 82%→6.7%. Assume the number is inflated until re-run with uniform canonicalization** |
| **DreaMS** (Bushuiev et al., Nat. Biotechnol. 2025) + **GeMS** (~700M MassIVE spectra) | 2024–25 | Self-supervised spectrum encoder; strong for spectral similarity and analog search (SR). As a structure aligner, 6.7% (IV) | [pluskal-lab/DreaMS](https://github.com/pluskal-lab/DreaMS), [Zenodo 10997887](https://zenodo.org/records/10997887), [HF roman-bushuiev/DreaMS](https://huggingface.co/roman-bushuiev/DreaMS) | **CC BY 4.0** weights | SSL ckpt ✅ (GeMS/MassIVE). The fine-tuned embedding ckpt ⚠️: check its fine-tuning set (MoNA vs NIST). Host explicitly allows DreaMS | ✅ ~2.6 GB, a 116M-param transformer, fast on a T4. Good as a **feature extractor / pretraining init** for timsTOF fine-tuning |
| **MS2DeepScore 2** (Huber/de Jonge, 2021–24) | 2024 | Predicts Tanimoto from spectrum pairs; RMSE ≈0.15 (SR) | [matchms/ms2deepscore](https://github.com/matchms/ms2deepscore), Zenodo | Apache 2.0 | ✅ trained on GNPS/MassBank/MoNA | ✅ CPU. Useful for **analog search** and the class-1 library match |
| **Spec2Vec** (Huber et al. 2021) | 2021 | Better than cosine for analogs (SR) | [iomega/spec2vec](https://github.com/iomega/spec2vec) | Apache 2.0 | ✅ GNPS | ✅ |
| **MSAlign / CLERMS / CMSSP / ESP** (contrastive spectrum↔molecule, 2023–25) | 2023–25 | ESP: Hit@1 ≈+10–20% relative over MIST on MSG (SR). Mostly un-audited | various GitHub repos | various | ⚠️ mostly NIST20 or MSG; retrain needed | ✅ |
| **Plain spectral library search** (cosine / modified cosine / entropy similarity, matchms / MSEntropy) | – | Class 1: top-1 is often 50–80% when the compound is in the library on a comparable instrument | matchms, [YuanyueLi/MSEntropy](https://github.com/YuanyueLi/MSEntropy) | Apache/MIT | ✅ (use train.parquet + GNPS/MassBank/MoNA/MSnLib) | ✅ trivial |

**Interpretation for us.** Class 1 is a **library-matching problem**: use spectral entropy or cosine against train.parquet plus newer public libraries, with adduct-aware precursor filtering. Class 2 is a **fingerprint/embedding retrieval problem over a mass-filtered NP database**. The verified best recipe is MIST (bug-fixed) trained with **synthetic forward-model augmentation**, followed by reranking with forward-model cosine and priors.

---

## B. De novo generation (class 3)

### Corrected de novo leaderboard: MSG bonus track, formula given (IV, Wild Table 5)
| Model | Top-1 | Top-10 | Status |
|---|---|---|---|
| MIST + MolForge, paper claim (NeurIPS 2025, arXiv [2508.04180](https://arxiv.org/abs/2508.04180)) | **28% / 36% (SR)** | | **inflated** |
| MIST(vDiffMS) + MolForge, batch 24 (padding bug) | 31.75% | 40.55% | inflated (bug) |
| MIST(vDiffMS) + MolForge, batch 1 | 10.73% | 14.48% | bug removed, but the encoder still leaks |
| **MIST + MolForge, corrected (MIST 4M-aug, data-safe)** | **3.29%** | **5.65%** | **IV** |
| FRIGID (diffusion LM, arXiv [2604.16648](https://arxiv.org/abs/2604.16648)), as published | 18.29% | 22.00% | test-informed augmentation |
| **FRIGID, corrected (MIST 4M-aug)** | **9.05%** | **12.23%** | **IV, best verified de novo**. 4.97% / 6.80% under full-InChIKey matching |
| DiffMS (Bohde et al., ICML 2025) | 2.30% | 4.25% | IV, matches SR |
| FOAM (DiffMS + PubChem) | 1.50% | 10.28% | |
| MSAnchor | 2.68% | 4.67% | |
| MADGEN (ICLR 2025) | 1.31% | 1.54% | IV. The SR ~40% figure needs an oracle scaffold |
| MS-BART | 1.26% | 1.28% | |
| Test-time-tuned LM (Mismetti et al., arXiv [2510.23746](https://arxiv.org/abs/2510.23746), ICLR 2026) | 3.16% MSG / 12.88% NPLIB1 (SR v2) | | v1 abstract numbers differ |
| MSNovelist (Stravs et al., Nat. Methods 2022) | ≈0–1% on MSG; ~25–45% on easy CASMI subsets with formula (SR) | | old baseline; CSI fingerprints (NIST) ❌ |
| Spec2Mol, MassGenie, MS2Mol | ≈0% on MSG (MSG paper, IV) | | MassGenie trained on huge synthetic data (SR high, unreproduced) |
| FlowMS (flow matching, 2025–26) | SR ~DiffMS-level | | un-audited |

**Corrected 28% claim.** The "One Small Step" pipeline idea (MIST fingerprint → MolForge fingerprint-to-SMILES decoder, both thresholded) is sound and simple. The 28% headline came from **two problems**:
1. The MIST batching/padding bug, which accounts for 31.75% → 10.73%.
2. A leaky encoder and decoder-pretraining overlap with test molecules, which brings 10.73% down to 3.29% with a data-safe encoder.

**Realistic de novo exact-match top-1 on MSG-like data is about 3–9% even with the formula given.** On our hidden class-3 NPs, which are timsTOF spectra with harder NP scaffolds, expect **1–5% top-25 hits**. The bigger win from generation is often producing **near-misses that become hits after tautomer/stereo-insensitive IK14 matching**, plus generating **candidates for class 2** that are missing from the DB.

**MolForge license:** CC BY-NC-SA 4.0. Competition winners must release under MIT/open source, so check whether an NC-SA dependency is acceptable for prize eligibility. The host allows CC-BY-NC data.

### Other generation ideas
- **Analog / biotransformation enumeration** (BioTransformer, rule-based glycosylation, methylation, hydroxylation, acylation on COCONUT neighbours; "MS2Query"-style analog search followed by structure edits). NP class-3 molecules are frequently +/− sugar, methyl, OH, acyl variants of known NPs. A delta-mass-guided edit of the top analog is cheap and often hits. *There is no benchmark number for this on MSG; this is our hypothesis from CASMI practice.*
- **Fragment-/formula-constrained generation**: enumerate isomers that satisfy the formula and the fragment substructures (e.g. SIRIUS fragmentation tree → required substructures). Combinatorially hard beyond ~C20.
- **LLM approaches** (GPT-class structure elucidation agents, 2025–26): SR numbers only, no MSG-verified results, and not runnable offline at 9 h scale. Skip.
- **Test-time scaling**: sampling many candidates (DiffMS/FRIGID with 100–1000 samples) and then **reranking with a forward model** (FOAM, FRIGID refinement with ICEBERG) increases top-10 more than top-1 (FOAM: 1.5% top-1 → 10.3% top-10). Our metric is MRR@25, so wide sampling plus a good reranker is the right shape.

---

## C. Forward spectrum prediction (reranking and synthetic data)

| Method | Year | Key metric | Code / weights | License | NIST-free? | Kaggle-feasible? |
|---|---|---|---|---|---|---|
| **GLACIER** (Wang, Wang, Coley; arXiv [2606.29161](https://arxiv.org/abs/2606.29161), NeurIPS 2026) | 2026 | Retrieval top-1 69.7% / 70.0% on MSG (SR, its own protocol). 39.5% formula-known Hit@1 (IV). ~8× faster than ICEBERG | [coleygroup/ms-pred](https://github.com/coleygroup/ms-pred); MSG-split ckpt in harrylau/msms-models | ms-pred MIT; paper CC BY-NC-ND | ✅ MSG-split ckpt. ❌ any NIST20 ckpt | ✅ GPU, roughly tens of ms per molecule. Reranking ~400 × 256 candidates takes minutes. **Also usable offline to generate synthetic training spectra** |
| **ICEBERG** (Goldman et al., Nat. Mach. Intell. 2024) | 2023–24 | 36.2% Hit@1 (IV) | ms-pred; NPLIB1 ckpt and MSG ckpt; Wild data-safe v1.5 | MIT | NPLIB1/MSG ckpt ✅; NIST20 ckpt ❌ | ✅ slower two-stage, ~0.1–0.5 s per molecule on GPU |
| **MARASON** (Wang et al., ICML 2025, arXiv [2502.17874](https://arxiv.org/abs/2502.17874)) | 2025 | Top-1 ID 27–28% vs 19% for ICEBERG (SR, NIST20) | ms-pred | MIT | ❌ retrieves reference spectra **from NIST**. Must be rebuilt with a public/train.parquet reference set | ⚠️ |
| **SCARF** (Goldman et al., 2023) | 2023 | Formula-level prediction (SR) | ms-pred | MIT | NPLIB1 ckpt ✅ | ✅ fast |
| **CFM-ID 4.0** (Wang et al., Anal. Chem. 2021) | 2021 | Better than CFM-ID 3 on NIST20 holdout (SR); weaker than ICEBERG/FIORA in later comparisons (IV-ish) | [cfmid docker](https://hub.docker.com/r/wishartlab/cfmid), [PMC9252813](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC9252813/) | LGPL; trained params free for non-commercial use | ⚠️ the training set likely includes NIST17 MS/MS, **but the host explicitly listed CFM-ID 4 as allowed** | ⚠️ **slow** (seconds to minutes per molecule on CPU, docker). Pre-compute offline for the candidate DB; precomputed HMDB/COCONUT spectra exist |
| **FIORA** (Nowatzky et al., Nat. Commun. 2025) | 2025 | Beats ICEBERG and CFM-ID on spectral similarity (SR). Also predicts RT/CCS | [BAMeScience/fiora](https://github.com/BAMeScience/fiora) | MIT | ⚠️ the README retrain script uses **MSnLib**. Check what v1.0 weights used (the paper lists NIST + MSnLib + MoNA; verify). Retrain on MSnLib/train.parquet to be safe | ✅ GNN, fast. HCD-oriented |
| **NEIMS** (Wei et al. 2019) | 2019 | EI spectra only | google | Apache | ❌ NIST EI | ❌ irrelevant (EI) |
| **3DMolMS** (Hong et al. 2023) | 2023 | Cosine ~0.6–0.7 (SR) | [JosieHong/3DMolMS](https://github.com/JosieHong/3DMolMS) | MIT | ❌ released weights use NIST20 + MoNA + Agilent. Retrain on public data | ✅ |
| **GRAFF-MS** (Murphy et al. 2023) | 2023 | Formula-level graph model (SR) | limited | – | ❌ NIST20 | – |
| **MassFormer** (Young et al. 2024) | 2024 | (SR) | [Roestlab/massformer](https://github.com/Roestlab/massformer) | BSD | ❌ NIST | retrain only |

**Use for us:**
1. **Rerank** the top-N retrieval candidates by the cosine between the observed timsTOF spectrum and the GLACIER/ICEBERG-simulated spectrum. This is verified complementary to MIST (similar standalone Hit@1).
2. **Synthesize spectra** for COCONUT/PubChem NP candidates **offline** to augment encoder training. This was the 9.6% → 40.3% trick. Augmenting with test-set structures counts as leakage only for benchmarks. **For the competition, simulating spectra for every candidate in our DB is legitimate**, since we never see test labels. Retrain the forward model on train.parquet, including timsTOF enveda-180, so that it learns timsTOF fragmentation.

---

## D. Formula annotation

| Tool | Year | Accuracy | Offline in Kaggle? | NIST-free? | License |
|---|---|---|---|---|---|
| **SIRIUS 6** (isotope + fragmentation tree, ZODIAC) | 2009–25 | ~70–90% top-1 formula on CASMI-like data (SR). CASMI 2022 formula category: SIRIUS-based teams best | ✅ formula/fragtree module runs locally (Java, CLI). No web service needed for formula. Needs JDK ~1 GB; ~0.5–5 s per spectrum, much slower for >800 Da without element limits | ✅ combinatorial scoring; no ML for formula | AGPL (CLI) / free academic |
| **MIST-CF** (Goldman et al., JCIM 2023) | 2023 | MSG: data-safe top-1 formula gives MIST 32.1% vs 52.8% with the true formula (IV) | ✅ Python/GPU | ❌ original (NIST20); ✅ **data-safe v1.5** plus a fast-filter model | MIT |
| **BUDDY / msbuddy** (Xing et al., Nat. Methods 2023) | 2023 | Top-1 ≈ SIRIUS-level on GNPS/NIST tests (SR) | ✅ `pip install msbuddy` (bundles DB + ML model). No adduct annotation | ⚠️ the ML ranker was trained with NIST20-derived data (verify). Safest: use only its candidate-generation/bottom-up step plus our own scorer | Apache-2.0 |
| **Own formula model** on train.parquet (275k IK14 with formulas, timsTOF + Orbitrap) | – | – | ✅ | ✅ | ours |

**Practical point.** Test spectra come with adducts from 10 known types but no isotope pattern (MS2 only, presumably). The precursor m/z with a 10 ppm window gives many formula options above ~500 Da. A learned formula/candidate scorer over **DB-derived formulas** (only formulas that exist in COCONUT/PubChem for classes 1–2) is much cheaper and more accurate than de novo formula assignment. Free formula assignment is only needed for class 3.

---

## E. Past CASMI contests: lessons

| Contest | Format | Winning approach / lessons |
|---|---|---|
| 2012 / 2013 ([PMC3901266](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC3901266/)) | ~16–20 challenges, LC-MS/MS and GC-MS | Expert manual elucidation plus MetFrag/MAGMa/MOLGEN. **Restricting the candidate DB (e.g. to NP or biologically relevant subsets) plus a reference-count prior** won |
| 2014 | 42+ challenges | MetFrag + CFM-ID + retention time. The data fusion of in-silico fragmentation, RT and references scored best |
| **2016** ([Schymanski et al., J. Cheminform. 2017](https://pmc.ncbi.nlm.nih.gov/articles/PMC5368104/)) | 208 + 18 challenges, Orbitrap, candidate lists provided | **CSI:FingerID** best automated (~34% top-1 Cat 2). **MetFrag + metadata (PubChem references/patents)** reached ~65%. Lesson: **metadata priors roughly doubled accuracy**; combining CSI with MetFrag and priors gave the best results |
| 2017 | 243 challenges, NP-rich | CSI:FingerID + ZODIAC; again **priors + ensemble**. Pure in-silico fragmentation (MetFrag/CFM) was weaker without priors |
| **2022** ([results](https://fiehnlab.ucdavis.edu/casmi/casmi-2022-results)) | ~500 raw LC-MS/MS features (Orbitrap, positive and negative), structures from many classes. Categories: adduct, formula, class, 2D structure | **Dührkop (SIRIUS team): 57/222 attempted = 26%** of structures correct. Nikolic_KUCA: 21/55 attempted (38%, small subset). Most other groups were near 0% (e.g. Hong: 3/249). Lessons: raw-data handling (precursor and adduct) was a large error source; formula and class were reachable, exact 2D structure was hard; **most "unknowns" were not in spectral libraries, so in-silico tools plus big DBs were mandatory** |

**General lessons we should copy:**
1. **Priors win.** Use PubChem reference/patent counts or presence in COCONUT/LOTUS/NP sources, and NP-likeness. In CASMI 2016, adding metadata roughly doubled top-1. The current Kaggle leaders' "mass prior" and "PubChem" features are this lesson rediscovered.
2. **Get adduct and precursor mass right first.** CASMI 2022's biggest failure mode.
3. **Ensemble orthogonal evidence** (library match, fingerprint retrieval, forward-model cosine, priors) with a learned ranker.
4. **Shrink the candidate space intelligently** (biologically plausible DB) but do not drop recall.

---

## F. Candidate databases

| DB | Size | License | Notes / mass subsetting |
|---|---|---|---|
| **PubChem** | ~120M compounds | Public domain | Too big to ship whole. Pre-filter offline by monoisotopic mass (157–1,159 Da), allowed elements (CHNOPS + halogens), neutral, single component. Then index by `round(mass, 3)`. ~30–40M in range; store IK14 + SMILES + mass + #refs ≈ 3–5 GB parquet. A **Kaggle Dataset can hold this** (limit ~100 GB per dataset in 2026; check) |
| **PubChemLite** (Schymanski/LCSB, Zenodo) | ~370–500k (exposomics, annotation-rich) | CC BY 4.0 | Ships per-compound annotation counts (PubMed, patents, bioactivity), i.e. **free priors**. Biased to environment/pharma, not NPs |
| **COCONUT 2.0** (Chandrasekhar et al., NAR 2025) | ~695k unique NP structures (2.0); >400k with stereo collapsed to 2D | CC0 | **The core class-2 candidate set.** Ships source organisms, which gives an NP prior |
| **LOTUS** (Rutz et al., eLife 2022) | ~276k structures / 750k structure–organism pairs | CC0 (Wikidata) | Overlaps COCONUT; has taxonomy |
| **NPAtlas** | ~36k microbial NPs | CC BY 4.0 | Small, high quality |
| **ChEBI** | ~200k entities (~60k fully annotated) | CC BY 4.0 | Host-allowed |
| **LIPID MAPS LMSD** | ~49k lipids | CC BY 4.0 (host-allowed) | Important for lipid adducts ([M+NH4]+, [M+Na]+) |
| **HMDB 5** | ~220k metabolites | Free for non-commercial use; redistribution/commercial needs permission | Probably OK as public free data, but ask the host. Precomputed CFM-ID spectra exist (CFM-ID ❓) |
| **MassSpecGym candidates** ([pluskal-lab/MassSpecGym](https://github.com/pluskal-lab/MassSpecGym), HF) | ~1M-molecule pool (PubChem + biomolecule DBs, 4M decoder-pretrain set; v1.5 adds 2.5M / 50M analog-excluded sets); ≤256 candidates per query by mass (10 ppm) or formula | MIT / CC BY | Ready-made "biomolecule-like" pool. Good prior set; v1.5 decoder pretraining sets for MolForge-style decoders |
| **Spectral libraries**: GNPS, MassBank (2025.x), MoNA, MSnLib (Pluskal, ~2M spectra), GNPS-NIST14-MATCHES | – | CC0 / CC BY | Class-1 lookups beyond train.parquet. Take care to dedupe vs NIST-derived records (exclude MoNA records whose source is NIST) |

**Recommended candidate pool:**
1. COCONUT 2.0 ∪ LOTUS ∪ NPAtlas ∪ ChEBI ∪ LIPID MAPS ∪ train.parquet structures, which gives about 1M IK14.
2. Plus a PubChem mass-window slice restricted to "biological-looking" compounds (e.g. any taxonomy/NP/literature annotation, or NP-likeness > threshold), adding up to ~5–10M.

Attach a prior feature per candidate: membership flags, #sources, PubChem citation count, NP-likeness score.

---

## G. timsTOF specifics and domain shift

- **Ion mobility / CCS** is not in the test file, so it cannot be used. CCS predictors such as FIORA-CCS or AllCCS are irrelevant at inference.
- **Collision energy.** Bruker timsTOF reports CE in eV, often a **ramp** (e.g. 20–50 eV stepped across the mobility ramp), so the spectrum is effectively a CE-averaged spectrum. Orbitrap (MSnLib, MassBank-Orbitrap) uses NCE. The host conversion is eV ≈ NCE × (precursor m/z / 500) × charge factor (z=1 → 1). Cross-platform studies show that Q-TOF CE 20–50 eV best matches Orbitrap NCE 30–60, and HCD needs a few eV less than Q-TOF CID for similar spectra ([Révész et al., JMS 2020](https://pubmed.ncbi.nlm.nih.gov/33277714/); [Metabolites 2018, PMC6359582](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC6359582/)). Proteomics work finds timsTOF vs Orbitrap spectra "considerably dissimilar" for intensities ([Nat. Commun. 2024](https://www.nature.com/articles/s41467-024-48322-0.pdf)). Practical recipe:
  - **Merge all test spectra per molecule** (1–16 spectra, multiple adducts and CEs) into a consensus.
  - Use **intensity-robust similarity**: sqrt or log intensity, binary peaks, entropy similarity.
  - Condition models on instrument type and CE, and **fine-tune on enveda-180 (1.15M timsTOF spectra) and enveda-np-examples (250 NPs, the closest to test)**.
- **Domain shift.** Orbitrap HCD gives more low-mass fragments and different intensity ratios. timsTOF (Q-TOF CID) at low CE keeps more precursor. Models trained mostly on Orbitrap (MSG ≈ mixed, MSnLib Orbitrap) lose accuracy. Mitigate with instrument tokens, the enveda-180 fine-tune, and validation **only on timsTOF NP-like spectra** (enveda-np-examples, plus timsTOF records in GNPS/MassBank).
- **Adducts.** There are 10 adduct types, including in-source water losses ([M-H2O+H]+, [M-2H2O+H]+) and [M+CH2O2-H]-. Forward models (ICEBERG/GLACIER) support limited adducts, mostly [M+H]+ and [M+Na]+. For other adducts, rely on the encoder and library-matching paths.

---

## What to build: ranked by expected MRR gain per effort

The current public leaderboard is about 0.48. With ~5 weeks left, priority goes to things that compound on the existing public lineage (retrieval + PubChem + priors) and that are verified in the literature.

| # | Item | Expected gain (hidden test) | Effort | Evidence |
|---|---|---|---|---|
| 1 | **Candidate pool + prior audit**: COCONUT/LOTUS/NPAtlas/ChEBI/LIPID MAPS/train structures + filtered PubChem slice; per-candidate prior features (source flags, citation count, NP-likeness); IK14 dedupe after the metric's tautomer canonicalization | High (+0.02–0.05). Recall is the ceiling for classes 1–2; priors were worth ~2× in CASMI 2016 and spectrum-blind PubChem order gives 50% Hit@1 on MSG | Low–Med | IV (Wild Table 3; CASMI 2016) |
| 2 | **Class-1 spectral library matching** with consensus spectra (entropy + modified cosine; adduct-aware) against train.parquet + latest GNPS/MassBank/MoNA/MSnLib, placed at rank 1 when the score is high | High for class-1 share | Low | standard, IV across many studies |
| 3 | **Learned reranker (LightGBM / LambdaRank)** over the top ~500 candidates, with features from MIST/DreaMS/own-encoder fingerprint similarity, forward-model cosine, priors, formula score, mass error, and adduct consistency. Train on held-out train.parquet NP-like molecules, with **timsTOF / enveda-np-examples as validation** | Med–High (+0.02–0.04) | Med | CASMI lesson; Wild shows forward-model and fingerprint scores are each ~40% Hit@1 and complementary |
| 4 | **Bug-fixed MIST (MassSpecGym v1.5) fine-tuned on train.parquet**, with an instrument/CE token, then **GLACIER-synthetic augmentation** on our candidate DB | Med–High | Med–High (GPU-days offline) | IV: 9.6% → 40.3% Hit@1 from augmentation |
| 5 | **GLACIER/ICEBERG forward-model reranking** of the top ~50–100 per molecule (MSG-split ckpts, ideally fine-tuned on enveda-180 timsTOF). Pre-compute spectra for the whole pool offline if needed | Med (+0.01–0.03) | Med | IV 36–39% standalone; FOAM/FRIGID refinement |
| 6 | **Formula step**: DB-formula scoring for classes 1–2; data-safe MIST-CF / SIRIUS for class 3 | Med (enables 4 and 7) | Low–Med | IV: 32% vs 14.6% retrieval with formula |
| 7 | **Class-3 de novo**: analog + biotransformation edits of top retrieved NPs (mass-delta guided), plus FRIGID/MIST+MolForge sampling (corrected checkpoints), all reranked by items 3 and 5. Fill the slots below confident retrieval hits | Low–Med (class 3 is maybe 10–30% of test; realistic hit rate 2–9% → MRR +0.003–0.02) | High | IV: corrected FRIGID 9% top-1, MIST+MolForge 3.3%. The 28% claim is **not** real |
| 8 | DreaMS SSL init for the timsTOF encoder; MS2DeepScore analog search as a feature | Low–Med | Med | SR |
| 9 | LLM agents, MADGEN, MS-BART, Spec2Mol, CFM-ID-only reranking | ≈0 | High | IV ≈1% or too slow |

**Things to avoid:**
- Any weights trained on NIST: original MIST/MIST-CF/ICEBERG NIST20 ckpts, MassFormer, 3DMolMS release, MARASON with its NIST reference set, MSNovelist (CSI fingerprints), and CSI:FingerID.
- The MIST padding bug: always run batch-size-invariant inference, or use the v1.5 fix.
- Candidate SMILES canonicalization inconsistencies: canonicalize everything with RDKit 2026.03.3 + the metric's TautomerEnumerator before deduping.
- Trusting un-audited headline numbers (SpecBridge 84.7%, MIST+MolForge 28%, MADGEN with oracle scaffold).

**Licensing check.** MolForge (CC BY-NC-SA) and GLACIER paper text (CC BY-NC-ND; code is MIT) are fine to *use* under the host's CC-BY-NC rule. Winners must release the solution under MIT/OSS, so prefer MIT/Apache components in the final pipeline, or confirm with the host.

### Key links
- MassSpecGym v1.5: https://github.com/pluskal-lab/MassSpecGym · Wild paper: https://arxiv.org/abs/2606.19624 · weights: https://huggingface.co/harrylau/msms-models
- ms-pred (ICEBERG / GLACIER / SCARF / MARASON): https://github.com/coleygroup/ms-pred · MIST: https://github.com/samgoldman97/mist
- DreaMS: https://github.com/pluskal-lab/DreaMS · weights https://zenodo.org/records/10997887
- FRIGID: https://arxiv.org/abs/2604.16648 · One Small Step: https://arxiv.org/abs/2508.04180 · TTT-LM: https://arxiv.org/abs/2510.23746
- FIORA: https://github.com/BAMeScience/fiora · msbuddy: https://msbuddy.readthedocs.io · SIRIUS: https://github.com/boecker-lab/sirius
- MS2DeepScore: https://github.com/matchms/ms2deepscore · matchms / MSEntropy
- CASMI 2022 results: https://fiehnlab.ucdavis.edu/casmi/casmi-2022-results · CFM-ID 4: https://www.ncbi.nlm.nih.gov/pmc/articles/PMC9252813/

*Caveats: some numbers (MSNovelist on CASMI subsets, ESP, FlowMS, CFM-ID 4 and FIORA training composition, BUDDY ranker training data, DB sizes) are from memory or secondary sources and should be spot-checked before relying on them. Items marked ⚠️ need a license/training-data check before use in a final submission.*
