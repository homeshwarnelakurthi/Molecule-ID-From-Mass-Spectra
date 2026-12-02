# YouTube review: MS/MS → structure (for Enveda CASMI 2026)

Compiled 2026-11-09. How it was gathered:
- The YouTube search page (the user's starting URL plus about 30 targeted queries) was scraped by parsing `ytInitialData` with a local script.
- Metadata (title, channel, upload date, length, description, chapters) came from `yt-dlp --write-info-json`.
- **No transcripts could be read.** YouTube's timedtext endpoint returned HTTP 429 / "IpBlocked" from this machine for every video, and the web-fetch/search quota ran out partway through.
- Content therefore comes from descriptions and chapters, the linked papers (arXiv abstracts fetched through the arXiv API) and the linked GitHub READMEs (licence and training-data checks).
- "Description only" means nothing beyond the description, chapters and linked material was seen. Nothing in this file is claimed about the spoken content of any talk.

## Video table

| # | Title | URL | Who / channel, date, length | Rel. (1–5) | What's in it (source of info) |
|---|---|---|---|---|---|
| 1 | Deep Learning Approaches for Structure Elucidation Using Tandem Mass Spectrometry (same talk also on the HHEAR channel: E6CFQirUJMI) | https://www.youtube.com/watch?v=MUfXf2sELk0 | Runzhong Wang (Coley lab, MIT), NIEHS; 2026-02-05; 57:11 | 5 | *Description only + linked papers.* Domain knowledge built into DL for (a) forward fragmentation prediction (ICEBERG), (b) retrieval and (c) de novo generation of unknowns (DiffMS, which he co-authored). The papers say ICEBERG ranks candidates by the similarity of simulated vs. observed spectra, and DiffMS is a formula-constrained graph diffusion decoder pretrained on fingerprint→structure pairs. |
| 2 | Interpreting 200 million mass spectra of small molecules using DreaMS neural network | https://www.youtube.com/watch?v=3XpF1ssB-Zc | Roman Bushuiev (IOCB Prague), Univ. of Life Sciences Poznań; 2026-02-18; 34:05 | 5 | *Description + repo.* Self-supervised transformer trained on GNPS/MassIVE spectra (GeMS). Covers the DreaMS Atlas (a 200M-spectrum molecular network), fine-tuning for "virtually any" spectrum-interpretation task, and a case study finding new fluorinated plant metabolites. Code and weights are MIT (Zenodo 10997887, HF `roman-bushuiev/DreaMS`). |
| 3 | MassSpecGym: A benchmark for the discovery and identification of molecules | https://www.youtube.com/watch?v=G8ZnVRm0ogc | MassSpecGym authors interviewed by PolarisHQ at NeurIPS 2024; 2025-01-15; 3:49 | 4 | *Description only (the description pastes the wrong abstract, ∇2DFT).* Paper: about 231k public MS/MS spectra (MoNA/MassBank/GNPS + in-house, **no NIST**). Three tasks: de novo generation, retrieval (with mass- and formula-matched candidate sets) and simulation. Uses an MCES-based generalization split. MIT licence. |
| 4 | Kaggle Competition – Enveda CASMI 2026 Mass Spectrometry Explained for ML Engineers | https://www.youtube.com/watch?v=1Db7j-S1jeQ | SARAVANAN S; 2026-10-20; 13:33 | 2 | *Description + chapters.* Beginner primer covering SMILES/InChIKey, ECFP, Tanimoto/MCES, ppm, adducts, collision energy, timsTOF vs Orbitrap, and cosine library search. Announces Parts 2–7 (MassSpecGym paper, CASMI 2026, EDA/preprocessing/models/pipelines), but none were found on YouTube yet. Nothing beyond our current baseline. |
| 5 | CSI:FingerID behind the scenes | https://www.youtube.com/watch?v=oEQoB2aaV2E | Sebastian Böcker, Boecker Lab; 2020-12-21; 2:01:47 | 4 | *Description + chapters.* Searching structure DBs, FingerID → CSI:FingerID (fragmentation-tree kernels), thoughts on linear SVMs, evaluation setup, "what is a good spectrum?". Conceptual only: the software and its predictions are **banned** for us. |
| 6 | SIRIUS and ZODIAC behind the scenes | https://www.youtube.com/watch?v=EpDKLzG0qVc | Böcker; 2020-11-27; 1:18:32 | 4 | *Chapters.* Isotope-pattern analysis, molecular-formula generator, fragmentation trees, maximum a posteriori estimation, common-loss table, ILP. A blueprint for our own formula-ranking step (we may reimplement the ideas but not use SIRIUS). |
| 7 | COSMIC behind the scenes | https://www.youtube.com/watch?v=akMkDK5O2rk | Böcker; 2021-11-16; 1:40:04 | 3 | *Chapters.* Confidence and FDR for database-search hits, score calibration, library search vs. in-silico hits, spectral-quality influence, error analysis. Relevant to deciding when a library hit should outrank a DB/ML candidate. |
| 8 | CANOPUS behind the scenes | https://www.youtube.com/watch?v=kgTS5hGiPXg | Böcker; 2021-07-19; 1:07:57 | 3 | *Chapters.* Compound-class prediction from predicted fingerprints (direct prediction vs. kNN baselines, class vs. subclass issue). Idea: a class-consistency feature for ranking. |
| 9 | 2022-W12: Revisiting CASMI: Compound Identification for 500 New Unknowns Using Raw LC-MS/MS Data | https://www.youtube.com/watch?v=tWe1CQ1CFJo | Arpana Vaniya & Oliver Fiehn (UC Davis), Metabolomics Society; uploaded 2026-09-01; 1:55:41 | 4 | *Description only.* CASMI 2022: 500 unknowns not in public libraries (metabolites plus exposome chemicals), scored on adduct, formula, class and structure, with six teams showcasing their approaches. This is the closest precedent for our class 2/3 split. |
| 10 | NTMSS2023 Day4 S3 – MS2DeepScore and MS2Query | https://www.youtube.com/watch?v=vTShg6VrsWI | van der Hooft/de Jonge group, Functional Metabolomics Lab; 2023-08-24; 1:04:58 | 4 | *Description only (session recording).* MS2DeepScore (Siamese spectrum→structural-similarity embedding) and MS2Query (analog search with a random-forest reranker). Both Apache-2.0. Default MS2DeepScore training data is a public GNPS/MassBank/MoNA set (Zenodo 13934470); **verify there is no NIST** before use. |
| 11 | AI-driven de novo structural candidate generation for mass spectra annotation | https://www.youtube.com/watch?v=NVF_bJLgXZ0 | Margaret Martin, ISCB CompMS @ ISMB 2024; 2025-02-17; 9:43 | 3 | *Title only* (no description). Topic is exactly our class-3 problem, but the content could not be accessed. |
| 12 | Monday webinar – Chemometrics and molecular fingerprints to enhance LC-MS/MS spectral match | https://www.youtube.com/watch?v=8NmZVlsryEo | Chemometrics & ML in Copenhagen; 2023-01-09; 1:00:10 | 3 | *Description only.* Predicting molecular fingerprints from LC-MS/MS to match against fingerprint DBs larger than spectral libraries. Same idea as our FP model. |
| 13 | Machine Learning Powered Metabolite Identification in R | https://www.youtube.com/watch?v=sBp_DfejY20 | Ahmad Manivarnosfaderani, useR! 2025; 2025-10-17; 21:17 | 2 | *Description.* 166 random forests, one per MACCS bit, trained on 2,973 in-house spectra, then DB lookup. Weaker than what we already have. |
| 14 | 2025-W8: Next-Level Substructure Discovery in Mass Spectra using MS2LDA | https://www.youtube.com/watch?v=yqfReHfDByY | Torres Ortega, Dietrich, van der Hooft; Metabolomics Society; 2026-05-20; 1:16:55 | 2 | *Description.* MS2LDA 2 Mass2Motifs (fragment/loss co-occurrence → substructures), with matchms/MassQL integration. Possible substructure features. |
| 15 | CMFI Mass Spec Seminar #18 – Machine Learning for Mass Spectrometry | https://www.youtube.com/watch?v=4CufnU8XsGA | Wout Bittremieux; 2023-01-20; 58:16 | 2 | *Chapters + slides link.* ML basics, bias/variance, seq2seq/NMT for de novo peptide sequencing. Mostly general background. |
| 16 | Why Enveda Teaches AI to Read Nature's Chemistry | https://www.youtube.com/watch?v=QIvvGn2OWns | José Trevejo (Enveda CMO), Power to the Patients; 2026-09-09; 42:35 | 2 | *Description.* Enveda's framing: plants with about 10k compounds, "mass spectra as a language", knowledge graphs. Confirms the test set is natural-product-heavy; no technical detail. |
| 17 | Hosein Mohimani – Identification of small molecules by mass spectrometry (CGSI 2026); also CGSI 2025 "Discovering novel natural product drugs…" (MPIZUlLgw_w) | https://www.youtube.com/watch?v=8-i8rxskm7U | Hosein Mohimani (CMU); 2026, 30:10 | 3? | **Listed in search, but yt-dlp reports "video not available"**, so nothing was seen. Mohimani's group works on natural-product dereplication and variable-modification search (e.g., Dereplicator+, VarQuest), which matches our class-3 analog problem. |

Not found on YouTube: dedicated talks for MIST, DiffMS, MSNovelist, Spec2Mol, ICEBERG (other than via #1), or any Kaggle CASMI 2026 solution walkthrough (Parts 2–7 of #4 have not been published).

## Linked papers and code checked (for the takeaways)

| Item | Key claim (abstract/README) | Licence | NIST? |
|---|---|---|---|
| MassSpecGym (arXiv 2410.23326), v1.5 (arXiv 2606.19624) | Benchmark. The v1.5 audit found evaluation problems (leakage, shortcut learning, metric bugs) in 17 of 26 papers. | MIT | No (MoNA/MassBank/GNPS + in-house) |
| coleygroup/MIST (new release) | Spectrum→fingerprint transformer on peak subformulae. Checkpoints `msg-{noaug,aug}` and `canopus-{noaug,aug}`; `aug` adds GLACIER-simulated spectra of 2–4M PubChem molecules. | MIT | Trained on MSG/NPLIB1 only. Check the GLACIER generator used for `aug` is the MSG-trained one. |
| DiffMS (arXiv 2502.09571, coleygroup/DiffMS) | Formula-constrained graph diffusion. Decoder pretrained on fingerprint–structure pairs; performance scales with pretraining size. | MIT | Fine-tuned on MSG/NPLIB1 |
| MS-GPT (arXiv 2607.23607, VIKI623/MS-GPT) | Fingerprint+formula-conditioned molecule LM. Samples over a band of fingerprint thresholds and ranks by generation frequency × posterior similarity. **NPLIB1 Top-1/Top-10 17.1%/27.6%, MSG 10.2%/13.2%.** Ships MIST-CF formula checkpoints. | Apache-2.0 | Uses the official MIST MSG/NPLIB1 checkpoints. Avoid the `frigid_legacy` encoders (FRIGID notes test-set information was used). |
| FRIGID (arXiv 2604.16648, coleygroup/FRIGID) | Diffusion LM over SAFE strings, plus ICEBERG-guided remask/refine. NPLIB1 Top-1 13.3% → 14.2% after 10 refinement rounds. | Apache-2.0 | As MIST |
| ICEBERG (ms-pred) | Forward spectrum simulation for candidate ranking. | Repo licence not detected by the GitHub API (**check**) | **Default/NIST'20/'23 weights are banned.** Use only the "MassSpecGym-trained weights" (Dropbox link in the README). |
| DreaMS (Nat. Biotech.; pluskal-lab/DreaMS) | Self-supervised spectrum encoder; MSAlign (arXiv 2605.19752) aligns frozen DreaMS with a frozen molecule encoder and gets SOTA retrieval. | MIT | Pretraining is GNPS-only (GeMS). **Check each fine-tuned head's training data**; use the SSL backbone if unsure. |
| MARLIN (arXiv 2607.04774) | De novo without a known formula (fingerprint + precursor mass shell). NPLIB1 Top-1 16.9%. | Not checked | Not checked |
| Test-time tuning (arXiv 2510.23746) | Formula-conditioned transformer pretrained on simulated data with test-time adaptation to OOD spectra. MSG Top-1 3.2%, NPLIB1 12.9%. | Not checked | Not checked |
| "What are we optimizing for?" (arXiv 2602.16507) | Shows a trade-off: losses that improve fingerprint accuracy can worsen retrieval, and vice versa. | – | – |
| GLMR (arXiv 2511.06259) | Contrastive pre-retrieval, then a generative model conditioned on the top candidates, then re-ranking. Over 40% Top-1 gain on MSG. | Not checked | Not checked |

## Actionable takeaways for our pipeline (ranked by expected impact)

1. **Replace the spectrum→Morgan model with a MIST-style subformula-aware encoder and use it as the main ranker feature** (sources: #1 Wang talk; MIST/DiffMS/MS-GPT READMEs). MIST works on peak formulae and neutral losses, which is what separates same-formula isomers better than binned-peak models. Plan:
   - Start from the `msg-aug`/`canopus-aug` checkpoints (MIT, NIST-free).
   - Fine-tune on our timsTOF training spectra; the NPLIB1/CANOPUS data is natural-product-like.
   - Feed cosine/Tanimoto(predicted FP, candidate FP) into LightGBM.
   - It needs the precursor formula and subformula annotation of peaks: use MIST-CF or our own formula step (#3).
   - Reproducibility: the training code is public. Ship the weights as a Kaggle dataset.
   - *Eligibility:* OK if we use MSG/CANOPUS checkpoints only. Document the source of the GLACIER `aug` generator.

2. **Re-rank same-formula isomers by forward simulation (ICEBERG MSG weights)** (sources: #1; FRIGID's ICEBERG-guided refinement; CSI:FingerID talk #5 for the general "simulate and compare" framing). Plan:
   - For the top ~50–200 candidates per query, simulate spectra and add cosine/entropy similarity to the query as features. Cost is about 400 × 200 = 80k simulations, which should fit in the 9 h GPU budget (run a timing check first).
   - *Eligibility:* **must use the MassSpecGym-trained ICEBERG weights, never the NIST ones.** Confirm the ms-pred licence before shipping.

3. **Build our own formula-and-adduct ranking step, SIRIUS-style (isotope pattern + fragmentation-tree/subformula explained intensity + common-loss priors)** (sources: #6 SIRIUS/ZODIAC talk; MIST-CF in the MS-GPT release). Plan:
   - Restrict and score candidates by top-k formula probability instead of a flat ±10 ppm window.
   - Add adduct hypotheses ([M+Na]+, [M+NH4]+, [M+H−H2O]+) so that class-2 molecules are not missed because of the wrong adduct.
   - This also feeds #1 and #4, which are formula-conditioned.
   - *Eligibility:* reimplementing the ideas is fine. Using SIRIUS output is **not allowed**.

4. **Add a class-3 de novo generator whose output is merged into the candidate pool and scored by the same ranker** (sources: MS-GPT, FRIGID, DiffMS, MARLIN; #11 Martin talk on the same topic). Details:
   - MS-GPT has the best published numbers: NPLIB1 Top-10 27.6% given the formula. Apache-2.0, sampling cost is tunable, and checkpoints are available.
   - DiffMS (MIT) and FRIGID (Apache) are alternatives.
   - Generated SMILES are scored by #1 and #2 like any DB candidate, and the generation-frequency count becomes a feature.
   - Expected gain is limited to class 3 and depends on the formula being right (#3). MARLIN is an option when the formula is uncertain.
   - *Eligibility:* use the official MIST checkpoints, not `frigid_legacy`. The molecule-LM pretraining corpora (PubChem/ZINC-type) are fine.

5. **Use DreaMS embeddings for library and analog search, and for contrastive spectrum↔molecule retrieval in class 2** (sources: #2 DreaMS talk; MSAlign paper). Two uses:
   - (a) Use DreaMS cosine next to modified cosine in the library stage. It is more robust across instruments, which matters because our queries are timsTOF.
   - (b) MSAlign-style: train a small projection that aligns frozen DreaMS spectrum embeddings with a frozen molecule encoder on train + MassSpecGym, then score every COCONUT/LOTUS/PubChem mass-matched candidate. This directly targets the class-2 "known molecule, no spectrum" case.
   - *Eligibility:* the SSL backbone is GNPS-only (MIT). Do not use fine-tuned heads without checking their data.

6. **Analog seeding for class 3 from nearest library neighbours** (sources: #10 MS2Query/MS2DeepScore; #17 Mohimani on modification-tolerant natural-product search; #2 DreaMS Atlas networking). Plan:
   - Take the top analog hits (MS2DeepScore/DreaMS).
   - Generate structures by applying the precursor mass delta as common natural-product modifications (±OH, ±CH2/OMe, ±hexose/deoxyhexose, ±acetyl, ±H2O, prenyl), at candidate positions, using RDKit edits.
   - Score the results with #1 and #2. This is cheaper and more natural-product-aware than pure de novo generation.
   - *Eligibility:* MS2DeepScore and MS2Query are Apache-2.0. Verify the default model's training set (Zenodo 13934470) contains no NIST, or retrain on our allowed data.

7. **Make the validation split mirror the hidden classes, and audit for leakage** (sources: #3 MassSpecGym; MassSpecGym v1.5 "in the Wild" audit; #9 CASMI 2022 design). Plan:
   - Hold out by InChIKey14, with an MCES/scaffold-disjoint fold for "class 3" and a fold whose structures sit in COCONUT/PubChem with spectra removed for "class 2".
   - Check for shortcut features: precursor m/z alone predicting the candidate rank, and candidate-set construction that leaks the answer.
   - The audit found evaluation issues in 17 of 26 papers, so treat published Top-k numbers as optimistic.

8. **Use retrieval-oriented training losses and calibrated mixing of sources** (sources: "What are we optimizing for?"; #7 COSMIC). Plan:
   - Train the FP/embedding model with a listwise/contrastive loss against mass/formula-matched decoys, not just per-bit BCE, because the metric is MRR over a candidate list.
   - Calibrate the library-hit score (COSMIC-style) so a weak library match does not push the correct DB candidate down to rank 2+.

9. **Prior and class-consistency features** (sources: #8 CANOPUS; #14 MS2LDA; #16 Enveda context). Add these to LightGBM:
   - Predicted compound class (NPClassifier pathway/superclass predicted from the spectrum or FP) vs. candidate class.
   - Membership in COCONUT/LOTUS and plant taxonomy counts.
   - PubChem reference/patent counts as a "known natural product" prior.
   - Cheap to add, and helps break ties among isomers.

10. **Address domain shift by weighting the timsTOF data** (source: test-time-tuning paper 2510.23746). External training data (MSG/NPLIB1) is mostly Orbitrap/QTOF. Fine-tune last on the competition's timsTOF training spectra, and consider unsupervised test-time adaptation on the test spectra (no labels, so allowed). Check that this stays within the 9 h limit.

### Eligibility summary
- **Banned:** SIRIUS/CSI:FingerID/CANOPUS/COSMIC software and outputs; ICEBERG/GLACIER weights trained on NIST'20/'23; anything else trained on NIST.
- **Usable with checks:**
  - MassSpecGym data: MIT, no NIST.
  - MIST MSG/CANOPUS checkpoints and MIST-CF: MIT.
  - DiffMS: MIT. MS-GPT and FRIGID: Apache-2.0.
  - DreaMS SSL weights: MIT.
  - MS2DeepScore and MS2Query: Apache-2.0; verify the training set.
  - ICEBERG MSG weights: verify the licence.
- **All of these need offline weights uploaded as Kaggle datasets, plus public training code** to meet the reproducibility rule.
