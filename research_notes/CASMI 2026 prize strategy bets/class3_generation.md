# Class-3 (novel structure) generation and retrieval-augmented strategies for CASMI 2026

Research was cut short by tool limits: ChemRxiv/BusinessWire returned 403, and two arXiv PDFs were unreadable (one was read via arXiv HTML). Many items below are therefore Gaps.

## 1. Published results, weights and licences of spectrum-to-structure generators

### Takeaway
Honest (leakage-corrected) de novo top-1/top-10 on MassSpecGym is single digits (about 2-9% / 4-12%). On the natural-product benchmark NPLIB1 it is about 8-14% top-1 and 15-25% top-10. FRIGID (Apache-2.0 code, public Zenodo weights) is the strongest verifiable open option. Most 2025 headline numbers (28-34% top-1) are flagged as inflated or unverified. No Enveda MS2Mol weights were found.

### Cited Findings
- MassSpecGym audit (Liu, Bushuiev, Coley et al., 2026): at least 18 of 26 papers had evaluation problems (leakage, shortcut learning, bugs). Corrected de novo top-1/top-10: DiffMS 2.30/4.25%, MADGEN 1.31/1.54%, MIST+MolForge 3.29/5.65%, FRIGID 9.05/12.23%. FRIGID's arXiv-v2 18.29% used test-informed synthetic augmentation and is excluded. A MIST+MolForge number of 31.75% was a batch-padding bug (10.73% at batch size 1). — [arXiv 2606.19624 HTML](https://arxiv.org/html/2606.19624)
- FRIGID (ICML 2026; Bohde ... Coley): masked diffusion LM on SAFE strings, conditioned on a MIST-predicted fingerprint and the known formula. Pretrained on up to 230M unlabeled structures. Inference-time refinement remasks fragments flagged by an ICEBERG forward model. Code is Apache-2.0. — [GitHub coleygroup/FRIGID](https://github.com/coleygroup/FRIGID); [arXiv 2604.16648](https://arxiv.org/abs/2604.16648)
- FRIGID revised results (known formula): NPLIB1 base 13.31% top-1 / 20.15% top-10; with 10 ICEBERG rounds 14.16% / 25.27%. MassSpecGym base 8.21% / 9.82%, 10 rounds 9.05% / 12.23%. Cost on NPLIB1: 6.58 s per spectrum (base), 41.3 s (10 rounds), versus 131.2 s for DiffMS. — [GitHub coleygroup/FRIGID](https://github.com/coleygroup/FRIGID)
- FRIGID weights: DLM.ckpt and ICEBERG checkpoints on Zenodo record 23543494; MIST encoders on Zenodo 23303289 (canopus/msg, aug/noaug variants). The MIST encoders were trained on NPLIB1 (CANOPUS-derived data) or MassSpecGym, augmented with GLACIER-simulated spectra for 2M/4M PubChem molecules. Token-length models are not shipped and must be trained. — [GitHub coleygroup/FRIGID](https://github.com/coleygroup/FRIGID)
- Provenance warning: the `canopus` variants rely on NPLIB1 (CANOPUS/SIRIUS-derived) data, which is banned here. Only the `msg` (MassSpecGym) variants look compliant. Pretraining on the unlabeled SAFE corpus uses no spectra. — [GitHub coleygroup/FRIGID](https://github.com/coleygroup/FRIGID)
- DiffMS/MIST+MolForge: MolForge decoder trained on about 2M compounds (DSSTox, HMDB, COCONUT, MOSES); pretrained MIST from DiffMS on Zenodo 15122968; code at knu-lcbc/MolForge. Self-reported uncorrected top-1 on MassSpecGym 28.27%, which the audit says is not valid. Removing formula annotations drops fingerprint Tanimoto from 0.731 to 0.627. — [arXiv 2508.04180v3](https://arxiv.org/html/2508.04180v3)
- NPLIB1 self-reported table: Spec2Mol 0/0%, MIST+Neuraldecipher 2.32/6.11, MIST+MSNovelist 5.40/11.04, MADGEN 2.10/2.39, DiffMS 8.34/15.44, MS-BART 7.45/10.99, MSAnchor 8.51/16.90, MBGen 12.20/22.29, DualLGD 34.37/44.96. DualLGD claims 23.89/33.08% on MassSpecGym with public code (du-lab-data-science/DualLGD). It reuses DiffMS-initialised MIST and is not audited; given the audit's pattern, treat these with suspicion. — [arXiv 2605.07048](https://arxiv.org/html/2605.07048)
- MSNovelist (Nature Methods 2022): depends on SIRIUS/CSI:FingerID fingerprints and formulas, which are banned. On 3,863 GNPS spectra the true structure was retrieved in the top 128 for 45% and ranked first for 25%. — [PMC9262714 search listing](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC9262714/)
- Spec2Mol scores 0% top-10 on MassSpecGym and NPLIB1 in the benchmark tables. MassGenie is described as a ~400M-parameter transformer trained on simulated spectra; no benchmark numbers were found. — [arXiv 2605.07048](https://arxiv.org/html/2605.07048); a search listing only for MassGenie
- MS2Mol (Butler, Healey et al., Enveda; ChemRxiv 2023, several revisions): generative seq2seq transformer. EnvedaDark = experimental spectra of 226 natural products not in major databases. Abstract (v4) reports 21% predicted within a "close-match" threshold and 62% within "meaningful similarity". An earlier version reports that a confidence scorer lifts these to 98% and 63% for the top 10% most confident predictions. — [ChemRxiv MS2Mol](https://chemrxiv.org/engage/chemrxiv/article-details/6492507524989702c2b082fc) (via search snippet; page itself returned 403)

### Inferences
- Realistic exact-match (InChIKey14) hit rates for any open generator on novel natural products are about 10-15% top-1 and 20-25% top-10 under known-formula conditions at best. The "close-match" criterion of MS2Mol is looser than exact InChIKey14 matching, so its 21% is not comparable.
- Of the generators, only FRIGID is clearly open, Apache-2.0, ships weights, and uses ICEBERG (which the competition allows). It is the only candidate worth a trial, and only with `msg`-variant (or newly retrained) encoders. Retraining a MIST encoder on train.parquet is the cleanest compliant route; the authors' encoders were trained on NPLIB1 or MassSpecGym with GLACIER augmentation.
- MSNovelist and anything built on SIRIUS fingerprints is out on provenance grounds. DiffMS/MolForge numbers are inflated.

### Gaps
- MS2Mol exact top-k numbers, training data and weight availability; no public weights found.
- DreaMS-based generation and MassGenie results; not found.
- Licences of the DiffMS, DualLGD and MolForge code and weights; not stated in the pages read.
- FRIGID's published NPLIB1 numbers use CANOPUS data, so whether the msg-only encoder performs similarly on natural products is unknown.

## 2. Use as candidate generator or reranker; top-25 recall on novel natural products

### Takeaway
Generators can be run conditioned on the known formula (FRIGID, DiffMS, MolForge all take a formula). Reported top-10 on natural-product benchmarks is about 15-25%; top-25 was not reported anywhere I found, so it must be measured on a true novel holdout.

### Cited Findings
- FRIGID takes the formula as input and uses a MIST fingerprint; ICEBERG-guided refinement raises NPLIB1 top-10 from 20.15% to 25.27%. — [GitHub coleygroup/FRIGID](https://github.com/coleygroup/FRIGID)
- The audit recommends excluding close test analogs from pretraining/augmentation and running spectrum-masking controls; leakage was the main source of inflated numbers. — [arXiv 2606.19624 HTML](https://arxiv.org/html/2606.19624)

### Inferences
- Your own PeakFormer fingerprint predictor plus a formula-conditioned decoder (FRIGID's DLM, or fingerprint-to-structure decoders pretrained on COCONUT/PubChem) is the natural integration. The decoder is unlabeled-structure-pretrained, so it can be used as a drop-in; your fingerprint model replaces MIST. Output should be fed to your existing LambdaRank ranker as extra candidates with a "generated" flag.
- I could not find a published top-25 for novel natural products. Assume it is only slightly above top-10 (about 25-30% at best under favourable conditions).

### Gaps
- No source reports top-25 or MRR@25 for generators. No source reports performance when the formula comes from an automatic formula assignment on timsTOF data.

## 3. Why generation may not have paid off, and a better integration

### Takeaway
Plausible reasons are the low hit rate of honest generators, dilution of the candidate pool and ranker with unrankable noise, and optimistic simulations. I found no Kaggle thread text on this (the discussion pages could not be read); the user's own report of teams and the "3x overstatement" is unverified here.

### Cited Findings
- Benchmark evidence that apparent gains are often artifacts: leakage, shortcut learning and bugs in at least 18 of 26 MassSpecGym papers; corrected FRIGID is 9% top-1 versus 18% claimed. — [arXiv 2606.19624 HTML](https://arxiv.org/html/2606.19624)
- A spectrum-blind PubChem default-order baseline reaches 49.98% hit rate@1 on a MassSpecGym retrieval variant with a particular candidate set, showing candidate-set artifacts can mimic skill. — [arXiv 2606.19624 HTML](https://arxiv.org/html/2606.19624)
- Competition rules: MRR@25 on InChIKey14 after tautomer canonicalization; internet-off inference means weights and candidate DBs must be packaged. — [Search result summary of competition](https://secure.businesswire.com/news/home/20260915334355/en/Enveda-Is-Launching-the-Next-AlphaFold-Contest.-This-Time-to-Solve-the-Structures-of-90-of-Biological-Molecules-That-No-One-Can-Identify.) (page itself 403; details from search snippet)

### Inferences
- Better integration, in order of likely payoff: (1) generate only for molecules where retrieval confidence is low and the ranker's top score is weak; (2) always condition on the known formula; (3) filter generated candidates by forward-model score (ICEBERG/GLACIER) and by fingerprint consistency before inserting, and cap the number inserted (e.g. 5-10) so they only occupy slots where existing candidates are poor; (4) deduplicate against the PubChem/COCONUT pool because a generated structure that is already in the pool adds no recall; (5) validate on a holdout where the truth is removed from all candidate sources and from decoder fine-tuning, not just from the DB.
- Because generator recall on a fully novel truth is only about 10-25%, any gain is limited to the fraction of test molecules for which the generated truth also beats ranker noise.

### Gaps
- No direct evidence about why other teams' generators failed; Kaggle discussion could not be read.
- The "3x overstatement" claim could not be verified.

## 4. Expected gain on the 0.52-weighted class

### Takeaway
Even optimistic generator performance adds about 0.01-0.03 to overall score; it is a small bet relative to the ~0.18 gap to the top.

### Cited Findings
- Class weights 0.28/0.20/0.52 as given in the assignment; honest generator top-1/top-10 numbers from FRIGID (14.16%/25.27% NPLIB1, 9.05%/12.23% MassSpecGym) — [GitHub coleygroup/FRIGID](https://github.com/coleygroup/FRIGID)

### Inferences
(My own arithmetic, not from a source.)
- MRR@25 ≈ P(rank 1) + sum over ranks 2-25 of P(rank k)/k. If top-1 = 10% and top-25 = 25%, with the remaining 15% spread roughly evenly over ranks 2-25 (mean reciprocal about 0.12), MRR ≈ 0.10 + 0.15 x 0.12 ≈ 0.118. Times 0.52 = about 0.06 overall.
- That 0.06 is an upper bound on the generator alone. The incremental gain over the current pipeline is smaller because the retrieval/ranker pipeline already gets part of class 3 right (pool overlaps with COCONUT/LOTUS/PubChem for "novel" molecules is low by definition, but analog-type truths may already be found). Pessimistic case: top-1 = 3%, top-25 = 10% gives MRR ≈ 0.04 and a 0.02 overall contribution, and zero if the generated candidates displace correct ones.
- Realistic expected increment: +0.005 to +0.02 on the LB, with risk of negative effect if insertion is uncapped.
- Spending 3 weeks on forward-model/fingerprint-model improvements for the retrieval ranker (classes 1 and 2, 0.48 weight, where truth is in the pool) likely has better return per compute unless a generator is a cheap add-on.

### Gaps
- No class-3 pool-recall figure for the team's current pipeline was available to me; the incremental estimate needs it.

## 5. Enveda papers (MS2Mol, EnvedaDark) and similarity to class 3

### Takeaway
MS2Mol/EnvedaDark is the closest published setting (novel natural products, Enveda spectra), but the available numbers use looser similarity thresholds, not exact InChIKey14, so they overstate exact-match performance relative to the competition metric.

### Cited Findings
- EnvedaDark: experimental spectra from 226 natural products absent from major databases; MS2Mol reports 21% within a close-match threshold and 62% within meaningful similarity; confidence scoring raises these to 63% and 98% for the top 10% of predictions. — [ChemRxiv MS2Mol](https://chemrxiv.org/engage/chemrxiv/article-details/6492507524989702c2b082fc) (via search snippet)
- Competition data: about 2.5M spectra from 275,000 molecules combining open libraries with the Enveda-180 release; scoring is MRR@25 with RDKit tautomer canonicalization and InChIKey14. — [BusinessWire release via search](https://secure.businesswire.com/news/home/20260915334355/en/Enveda-Is-Launching-the-Next-AlphaFold-Contest.-This-Time-to-Solve-the-Structures-of-90-of-Biological-Molecules-That-No-One-Can-Identify.)

### Inferences
- "Close match" (a Tanimoto-type threshold) at 21% implies exact-structure top-1 is substantially lower, plausibly low single digits to about 10%; this is consistent with the open-benchmark figures above. The confidence-scorer finding (high accuracy on the top 10% most confident predictions) suggests a useful design: only insert generated candidates when a confidence score is high.
- Class 3 shares the natural-product, novel-structure character but differs in instrument (timsTOF with 1-16 spectra per molecule) and in exact-match scoring.

### Gaps
- Exact MS2Mol thresholds, top-k numbers, training spectra and licence; ChemRxiv blocked.
- Enveda-180 release contents and the Kaggle host's statements about class-3 construction were not read.
