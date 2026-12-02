# Isomer discrimination, forward-spectrum predictors and timsTOF signals for Enveda CASMI 2026

Scope note: about 17 tool calls of web research. Kaggle pages are JS-rendered and could not be read (fetch returned only the title). Anything about the Kaggle data schema comes from community GitHub READMEs and is flagged as such. Nothing was benchmarked locally.

## Q1. Forward-spectrum predictors and fragmentation methods: accuracy, speed, GPU, licence, provenance, and which are not yet used publicly

### Takeaway
ICEBERG and GLACIER (MassSpecGym checkpoints, MIT) are the strongest openly licensed forward models with a confirmed retrieval benchmark, and we already use them. FIORA (MIT, trained on MSnLib, claims to beat ICEBERG and CFM-ID, predicts RT and CCS too) is the most credible candidate for a "different-errors" second forward model that public notebooks apparently do not use, but I found no independent isomer-ranking number for it. CFM-ID 4, MAGMa and MS-FINDER have unverified licences here and are older or weaker; DreaMS/MIST-style embedding models help the fingerprint side, not isomer separation.

### Cited Findings
- GLACIER (Wang, Wang, Coley, arXiv 2606.29161, June 2026) casts MS/MS prediction as object detection on molecular graphs, single-stage transformer. Self-reported MassSpecGym retrieval Top-1 is 70.0% (with contrastive finetuning) and 69.7% (without) vs previous SOTA 64.0%; NIST'20 52.5% / 38.5% vs 33.2%; about 8x faster inference than the prior two-stage model (ICEBERG). The "prior SOTA" baseline is not named in the page I read. — [arXiv 2606.29161](https://arxiv.org/abs/2606.29161)
- ms-pred repo (ICEBERG, GLACIER, MARASON) is MIT licensed. ICEBERG 2.1 weights for MassSpecGym (msg_all, msg_simulation) are provided; a GLACIER MassSpecGym checkpoint is on Dropbox. The repo states ICEBERG gets 57.8% cosine and 46% top-1 retrieval from formula candidates on MassSpecGym. NIST'20/23 weights require proof of licence (banned for us). Training needs 2 GPUs of 24 GB (A5000); inference works on an 8 GB GPU or CPU; ICEBERG 2.1 is about 3x faster than earlier versions; the PubChem demo runs under 2 minutes. — [coleygroup/ms-pred](https://github.com/coleygroup/ms-pred)
- ICEBERG original paper: on NPLIB1, cosine 0.63 vs 0.57 for the previous SOTA; top-1 retrieval 29% vs 20% on a hard natural-product set; the authors state CFM-ID is far less accurate than black-box neural networks. NPLIB1 is GNPS-derived. — [arXiv 2304.13136](https://arxiv.org/html/2304.13136v2)
- FIORA (Nowatzky et al., Nat Commun 2025, doi 10.1038/s41467-025-57422-4): GNN predicting bond cleavage and fragment intensities from the local neighbourhood of each bond; authors report it surpasses ICEBERG and CFM-ID in prediction quality and also predicts RT and CCS. A news summary reports median similarity above 0.8 and gains of 10-49% over competitors on some sets (secondary source, metric name unclear). Evaluated on NIST 2017, MS-DIAL library, CASMI 2016/2022. — [FU Berlin record](https://refubium.fu-berlin.de/handle/fub188/47306), [DOAJ record](https://library.kab.ac.ug/Record/doaj-art-7c9eb1fa04064e9fa9b2dbf18ac4c636/Description), [news summary](https://news.aibase.com/news/16241)
- FIORA code: MIT licence (per aggregator), repo labels itself an early prototype. Input CSV has a CE column; GPU optional (`--dev cuda:0`), default predictions take seconds. Training example uses MSnLib v7 (Zenodo) HCD spectra for [M+H]+, [M-H]-, [M]+, [M]-. No benchmark numbers on the README. — [BAMeScience/fiora](https://github.com/BAMeScience/fiora), [ecosyste.ms](https://awesome.ecosyste.ms/projects/github.com%2Fbamescience%2Ffiora)
- FIORA's reported benchmark data include NIST 2017 (so the published weights/paper numbers may involve NIST-derived training; check the model weights' training set before use). — [FU Berlin record](https://refubium.fu-berlin.de/handle/fub188/47306)
- 3DMolMS (Hong et al., Bioinformatics 2023, not Nat Commun): 3D conformer input; average cosine 0.687 (positive) and 0.475 (negative); fine-tuning to other instruments with a small set; repo mentions use for RT and CCS. No CE-as-target info found. Code at JosieHong/3DMolMS. — [PMC10281859](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC10281859/), [GitHub](https://github.com/JosieHong/3DMolMS)
- FlexMS 2026 benchmark argues model comparisons are confounded by collision energy, ionisation mode, preprocessing and splits; says ICEBERG and SCARF were mainly trained on commercial NIST20 and cannot be distributed; MassFormer uses a pretrained Graphormer and was slow (nearly an hour on a small set). — [arXiv 2602.22822 via search snippet](https://arxiv.org/pdf/2602.22822) (full PDF too large to fetch; not verified in full)
- CFM-ID 4.0: Wang et al., Anal Chem 2021, rule-based predictor extended to more classes, "significantly more accurate" than prior CFM-ID versions; web server paper reports about 22% better spectral prediction and about 35% better identification vs earlier versions on CASMI 2016. Docker image at wishartlab/cfmid. Licence not confirmed in my searches. — [PubMed 34403256](https://pubmed.ncbi.nlm.nih.gov/34403256/), [PNNL entry](https://www.pnnl.gov/publications/cfm-id-40-web-server-accurate-ms-based-metabolite-identification)
- MAGMa is Apache 2.0 per its Docker Hub page (rule-based substructure annotation, also the basis of ICEBERG's training labels); MS-FINDER licence not found. — [nlesc/magma](https://hub.docker.com/r/nlesc/magma), [FlexMS snippet](https://www.alphaxiv.org/abs/2602.22822.md)
- DreaMS: transformer on MassIVE-GNPS spectra, 1024-d embeddings; 2026 preprints (SpecBridge, MSAlign) align it to ChemBERTa-like molecule embeddings for retrieval, SpecBridge claiming about 20-25% relative top-1 gain over neural baselines on MassSpecGym/Spectraverse/MSnLib. An LSM-MS2 preprint claims better isomer differentiation than DreaMS (unverified, preprint). — [SpecBridge](https://arxiv.org/html/2601.17204v1), [LSM-MS2](https://arxiv.org/html/2510.26715v1), [DreaMS docs](https://dreams-docs.readthedocs.io/en/latest/tutorials/compute_embeddings.html)
- A 2025 bioRxiv paper (Neural Spectral Prediction for Structure Elucidation) covers ICEBERG-style models with CE and polarity inputs, Orbitrap HCD focused. — [bioRxiv 2025.05.28.656653](https://www.biorxiv.org/content/10.1101/2025.05.28.656653.full.pdf)

### Inferences
- Because ICEBERG and GLACIER share a fragment-detection family and training set (MassSpecGym), their errors are probably correlated; adding FIORA (edge-level GNN, different training data MSnLib, different inductive bias) is the most plausible way to get decorrelated isomer evidence. Needs a local test: FIORA vs ICEBERG/GLACIER on a held-out train.parquet isomer panel.
- FIORA is trained on HCD MSnLib; the competition test is timsTOF (collision-induced, qTOF-like). Domain shift is likely for all models; the test panels will tell.
- MassSpecGym is open, so the MassSpecGym-trained checkpoints are prize-safe; check FIORA's shipped weights (its paper used NIST for evaluation, and the README trains on MSnLib) before relying on them; a safe route is retraining FIORA on MSnLib plus train.parquet on Kaggle.
- DreaMS/MIST-type spectrum encoders add a fingerprint-style signal, not a per-candidate fragment-explanation signal, so they probably help less for same-formula separation than for formula-level ranking.

### Gaps
- No independent isomer-only ranking benchmark (top-k/MRR among same-formula candidates) for FIORA, 3DMolMS, MassFormer, CFM-ID 4 was found.
- I could not confirm which forward models the public Kaggle notebooks use beyond the brief's statement (ICEBERG+GLACIER). "FIORA unused" is an inference, not a verified fact.
- CFM-ID 4 and MS-FINDER licences not confirmed. MIST and MIST-CF specifics were not found (search returned nothing).
- FlexMS full tables and the FIORA paper's numbers were not read in full.

## Q2. Collision-energy handling

### Takeaway
ICEBERG 2.x and FIORA take collision energy as an input, but MassSpecGym checkpoints see missing CE for many entries (imputed). I found no published evidence that matching each test CE spectrum to a CE-matched prediction beats pooling; this is an open experiment, cheap to run on train.parquet.

### Cited Findings
- ICEBERG 2.0+ uses collision energy as input; not every MassSpecGym entry has one. The `msg_all` strategy keeps observed CEs and imputes missing ones with a model trained on known-CE spectra; `msg_known_ce` uses only observed ones; NIST is the only set where all spectra have CE annotations. — [ms-pred](https://github.com/coleygroup/ms-pred)
- FIORA's input CSV has a CE column. — [BAMeScience/fiora](https://github.com/BAMeScience/fiora)
- ICEBERG-style models in the 2025 bioRxiv paper account for collision energies and polarities. — [bioRxiv 2025.05.28.656653](https://www.biorxiv.org/content/10.1101/2025.05.28.656653.full.pdf)
- FlexMS warns that CE differences confound model comparisons. — [arXiv 2602.22822 snippet](https://www.alphaxiv.org/abs/2602.22822.md)
- GLACIER's paper abstract as fetched says nothing about CE conditioning. — [arXiv 2606.29161](https://arxiv.org/abs/2606.29161)

### Inferences
- Energy-resolved matching is plausible (low-CE spectra keep precursor-adjacent fragments, high-CE ones deeper), but timsTOF CE values (possibly stepped or ramped, or in eV vs normalised units) may not map to the Orbitrap NCE scale used in training; calibrate by scanning a CE offset on train.parquet.
- A safe design: score per spectrum against predictions at that spectrum's CE (and perhaps at +/- a shift), take the max or mean across the grid, then aggregate across spectra per molecule with linear intensity.

### Gaps
- No paper found comparing pooled vs per-CE matching for retrieval.
- Not known whether test.parquet keeps a CE column or what units/scale it uses (see Q3).

## Q3. Ion mobility / CCS

### Takeaway
Enveda-180 is explicitly an MS/MS plus ion-mobility library from Bruker .d files, so CCS likely exists in the training data, but I could not verify any CCS/mobility column in train.parquet/test.parquet. Predicted CCS errors (about 1.2-2.7% median) are comparable to or larger than typical same-formula isomer CCS differences, so CCS is a weak, soft feature at best; ask the notebook/data page to confirm the column first.

### Cited Findings
- Enveda-180: "large open multimodal MS/MS + ion mobility spectral library", raw Bruker .d, 14 Enamine REAL batches, adduct list includes [M+H]+, [M+Na]+, [M+NH4]+, [M+K]+, [M-H]-, [M+Cl]-, [M+FA-H]-, [2M+H]+ etc.; README gives no CCS units, CE, RT or counts. — [enveda/enveda-180 README](https://raw.githubusercontent.com/enveda/enveda-180/main/README.md)
- Community READMEs (not official) say train has 2,539,608 spectra; the visible test is a 1,213-spectrum placeholder (all in enveda-180 training) replaced by hidden natural-product-like spectra on rerun; hidden set about 400 molecules; source labels `enveda-180`, `enveda-np-examples`. They list no CCS, mobility, CE, adduct, RT columns. — [mxm-1x README](https://raw.githubusercontent.com/mxm-1x/Enveda-CASMI-2026/main/README.md)
- Enveda announcement: hidden set of about 400 molecules, about 2,500 spectra, unpublished. — [BusinessWire](https://secure.businesswire.com/news/home/20260915334355/en/Enveda-Is-Launching-the-Next-AlphaFold-Contest.-This-Time-to-Solve-the-Structures-of-90-of-Biological-Molecules-That-No-One-Can-Identify.) (via search summary)
- Enveda TIMS-Bench Zenodo release (CC BY 4.0) includes `reframe_ms2s_with_ccs.parquet`, suggesting MS2 with CCS exists in Enveda-adjacent public data; columns not documented. — [Zenodo 20816379](https://zenodo.org/records/20816379)
- SigmaCCS (trained on CCSbase data): R2 0.9945, median relative error about 1.18%; DeepCCS 0.9794 / about 2.40%. — [Commun Chem 2023](https://link.springer.com/10.1038/s42004-023-00939-w)
- CCSbase: R2 0.994, median relative error 1.29% on its test set (JCheminf follow-up). — [JCheminf s13321-024-00899-w](https://jcheminf.biomedcentral.com/counter/pdf/10.1186/s13321-024-00899-w.pdf)
- A 2.67% median error / R2 0.976 figure appears in the SigmaCCS comparison but the model it belongs to (possibly AllCCS) is unclear. — [Nature PDF](https://www.nature.com/articles/s42004-023-00939-w.pdf)
- dmCCS: 0.8-2.2% median relative error; 3D descriptors help separate protomers, conformers and positional isomers where 2D ones cannot. — [PMC9165597](https://pmc.ncbi.nlm.nih.gov/articles/PMC9165597)
- FIORA and 3DMolMS both state they can predict CCS. — [FU Berlin record](https://refubium.fu-berlin.de/handle/fub188/47306), [3DMolMS PyPI](https://pypi.org/project/molnetpack/)
- Enveda has a public `enveda/ccs-prediction` repo. — [GitHub](https://www.github.com/enveda/ccs-prediction) (search hit only, not opened)

### Inferences
- Even at 1% error, CCS windows around 150-250 A^2 are about 1.5-2.5 A^2 wide; many same-formula natural-product isomers differ by less than that, so CCS is best as a soft penalty (z-scored residual within the formula group), not a filter. Expect most value for distinguishing gross shape classes (compact vs extended, e.g. glycoside position, ring vs chain).
- If train.parquet carries CCS, the cheapest transferable approach is training our own small CCS regressor on Enveda-180 CCS (in-domain, same instrument, open) rather than using AllCCS/DeepCCS trained on other instrument classes; in-domain would likely have smaller error. Verify first that CCS is in train.parquet.
- The test parquet may lack the mobility column, since the placeholder README shows none; treat CCS as available only if the real schema says so.

### Gaps
- Could not read the Kaggle data page; no confirmation of mobility/CCS/CE/RT/adduct columns in either parquet.
- AllCCS licence/training data and per-adduct accuracy were not retrieved; SigmaCCS/CCSbase licence and whether their training data derive from banned sources not checked.
- No source quantifying CCS differences between same-formula isomers in natural products.

## Q4. Retention time, ionisation mode, adducts, in-source fragments

### Takeaway
Little published evidence was found; the adduct list in Enveda-180 suggests adduct type is available in training metadata and can be a cheap, free feature, but any gain for isomer separation is unproven.

### Cited Findings
- Enveda-180 supports many adducts incl. [M+Na]+, [M+NH4]+, [M+K]+, [M-H2O+H]+, [M+Cl]-, [M+FA-H]-. — [enveda-180 README](https://raw.githubusercontent.com/enveda/enveda-180/main/README.md)
- README notes no retention time fields. — [enveda-180 README](https://raw.githubusercontent.com/enveda/enveda-180/main/README.md)
- FIORA predicts RT as well as spectra. — [FU Berlin record](https://refubium.fu-berlin.de/handle/fub188/47306)

### Inferences
- Adduct sets determine the neutral mass and thus the candidate formula group; wrong adduct assumptions are a formula-level error, not an isomer one, so handle adduct inference before isomer reranking (e.g. detect [M+Na]+/[M+NH4]+ via mass differences among co-eluting spectra if the test has them).
- Sodiated precursors fragment differently (fewer informative fragments), so forward models trained on [M+H]+/[M-H]- should be down-weighted or skipped for them.
- In-source fragment/neutral-loss pairs (e.g. loss of 162.053 hexose) are class-level evidence and already captured by fingerprint models; low incremental value for same-formula isomers.

### Gaps
- No studies found on RT prediction accuracy for isomer separation in natural-product LC-MS, and RT may not be in the data.

## Q5. Stacking/ensembling forward models and fusion with the fingerprint model

### Takeaway
I found no rigorous published study of multi-forward-model stacking for isomer ranking; the only direct evidence is the brief's: z-scored ICEBERG+GLACIER within same-formula groups works, a learned isomer reranker hurt the LB when it moved rank 1.

### Cited Findings
- FOAM (2026) uses ICEBERG as the simulator in a candidate optimisation loop, ranking by spectral similarity combined with structural complexity (Pareto). — [arXiv 2602.07709](https://arxiv.org/html/2602.07709v1) (via search summary)
- GLACIER claims gains with contrastive finetuning (70.0 vs 69.7 Top-1), i.e. fine-tuning adds little on top of the forward model. — [arXiv 2606.29161](https://arxiv.org/abs/2606.29161)
- SpecBridge and MSAlign fuse DreaMS spectrum embeddings with molecule embeddings for retrieval. — [SpecBridge](https://arxiv.org/html/2601.17204v1)

### Inferences
- Use within-formula-group rank or z-score normalisation per candidate set (scores from different models have different scales and a model like GLACIER may saturate); blend with a small weight (e.g. grid on held-out spectra grouped by molecule) and leave the fingerprint model to pick the formula/class.
- Safe rule: only let the forward-model blend reorder candidates within the same formula group and only above a margin of confidence; cap how far rank 1 may move. Evaluate on a molecule-grouped holdout with scaffold/Tanimoto split to avoid leakage, since train.parquet shares molecules (the visible test spectra are all in train).
- Calibration pitfall: candidates in a same-formula group often differ in forward-model "predictability" (large flexible molecules get lower cosine for every model); length/complexity normalisation (rank-based, per-group) reduces bias.

### Gaps
- No quantitative stacking gains found in the literature, and the public-notebook claims (including the reranker that hurt) are from the brief, not independently verified.

## Suggested priority (inferential, for the team)
1. Check the real data schema (adduct, CE, CCS, RT columns) from the Kaggle data tab or `train.parquet.columns` on Kaggle.
2. Add FIORA as a third forward score (retrain on MSnLib plus train.parquet if shipped weights depend on NIST), test on a held-out same-formula panel.
3. CE-aware matching experiment (per-CE prediction, CE offset sweep) using ICEBERG 2.1 CE input.
4. If CCS is in train.parquet, train an in-domain CCS regressor; use as a soft within-group z-score only.
5. Keep reranking conservative (within formula group, bounded rank movement).
