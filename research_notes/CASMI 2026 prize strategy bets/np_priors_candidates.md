# Natural-product priors and candidate-space strategies for Enveda CASMI 2026

Scope note: ~15 tool calls of web research. The Kaggle discussion tab could not be read (not accessible via search), so thread claims below come from the task brief only. Several quantitative questions (EnvedaDark recall, NP-likeness gains with modern MS/MS) could not be answered from public sources and are listed as Gaps.

## 1. Which public NP resources exist, how big, and what licence (allowed vs banned)?

### Takeaway
COCONUT 2.0 (CC0, ~695k molecules, 63 collections) is the only broad open NP aggregate; NPAtlas is microbial-only (~36.5k) and is CC BY-NC 4.0, which the rules allow (CC-BY-NC is permitted). NP-MRD, LIPID MAPS, HMDB, PubChemLite are open but mostly overlap PubChem/COCONUT; Dictionary of Natural Products is proprietary (banned) and I found no public licence statement for it.

### Cited Findings
- COCONUT 2.0 full dataset is CC0; code is MIT. The About page does not state a compound count. — [COCONUT About](https://coconut.naturalproducts.net/about)
- COCONUT 2.0 Zenodo "Complete database" record lists 695,133 molecules, 63 collections, 53,092 organisms (search summary of the record; count is "total molecules", not verified as unique; NAR paper figure not confirmed). — [Zenodo 13897048](https://zenodo.org/records/13897048); paper: [NAR 2025, PMC11701633](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC11701633/)
- COCONUT 2.0 describes its content as "elucidated and predicted" NPs, so it contains predicted/non-elucidated entries (reliability caveat). — [COCONUT About](https://coconut.naturalproducts.net/about)
- COCONUT per-source counts exist on Zenodo (e.g. FooDB 70,385), i.e. COCONUT ingests food/metabolite DBs, not only isolated NPs. — [Zenodo COCONUT 2.0](https://zenodo.org/records/13897048)
- LOTUS (Wikidata): over 750,000 referenced structure-organism pairs; Wikidata content is CC0. LOTUS-specific licence statement not explicitly confirmed in what I read. — [eLife 2022 LOTUS](https://elifesciences.org/articles/70780)
- NPAtlas 3.0: 36,545 compounds (microbial NPs; bacteria/fungi), data licence CC BY-NC 4.0 per download page (a derived MetFrag CSV on Wageningen is labelled CC-BY; conflict, likely derivative mislabel). — [NPAtlas download](https://npatlas.org/download), [NPAtlas 3.0 paper](https://strathprints.strath.ac.uk/id/eprint/91273), [WUR dataset](https://research.wur.nl/en/datasets/natural-products-atlas-npatlas-metfrag-local-csv/)
- NP-MRD (2025): 281,859 compounds (up from 40,908), ~5.1-5.5 M NMR spectra (many are computed/predicted entries per its design; not verified here). Data licence not found. — [NP-MRD 2025 summary](https://tagteam.harvard.edu/hub_feeds/4353/feed_items/14039769), [NP-MRD 2022](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC8728158/)
- LIPID MAPS: all databases CC BY 4.0; LMSD ~50,515 curated lipid structures (Jun 2026), larger in-silico set 1,132,490. — [LIPID MAPS terms](https://www.lipidmaps.org/terms-of-use), [LMSD](https://www.lipidmaps.org/resources/tools/7?task=1)
- HMDB 5.0: 217,920 compounds (2022). Licence not retrieved (HMDB is generally free for academic/non-commercial use; not verified here). — [HMDB statistics](https://www.hmdb.ca/statistics)
- PubChemLite (CCSbase-20260731): 468,619 compounds, a PubChem subset; licence not retrieved. — [PubChemLite](https://pubchemlite.lcsb.uni.lu/)
- Enveda-180 repo: describes drug-like Enamine REAL molecules (not natural products), code MIT, data licence not stated in README, Zenodo DOI 10.5281/zenodo.20436851, ChemRxiv 10.26434/chemrxiv.15004319. This conflicts with the brief's framing "enveda-np-examples vs enveda-180"; Enveda-180 appears to be a synthetic-library set, so it is likely a poor proxy for the NP test distribution. — [enveda-180 README](https://raw.githubusercontent.com/enveda/enveda-180/main/README.md)
- MS2Query paper: GNPS public libraries cover only ~2.5% of known natural products, motivating analogue search. — [MS2Query](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC10060387/)

### Inferences
- COCONUT+LOTUS are largely overlapping literature-derived sets; adding NPAtlas (CC BY-NC, permitted) adds mainly microbial compounds and is cheap, but most of it is likely already in COCONUT (COCONUT aggregates NPAtlas among its sources; not verified here).
- Expected incremental recall from NP-MRD / HMDB / LIPID MAPS / ChEBI over PubChem+COCONUT is small because PubChem already ingests them; their value is as membership/prior flags, not as new candidates.
- Do not use Dictionary of Natural Products, KNApSAcK (licence unverified), or anything SIRIUS/NIST/METLIN-derived. Prize rule needs open build code for every asset, so every list should be rebuilt from a pinned Zenodo/Wikidata snapshot with a script.
- Unchecked by me: ZINC NP, Super Natural III, StreptomeDB, MIBiG, FooDB, MetaboLights, KNApSAcK licences and sizes. FooDB content is already inside COCONUT.

### Gaps
- Licences for HMDB, ChEBI (ChEBI is believed CC BY 4.0), PubChemLite, NP-MRD, KNApSAcK, StreptomeDB, MIBiG, ZINC NP, Super Natural III were not confirmed.
- No public statement found for Dictionary of Natural Products licence.
- Exact unique-structure counts after tautomer/stereo-free InChIKey14 collapse for each resource were not found.

## 2. NP-likeness, class and taxonomy as prior or rerank feature: evidence

### Takeaway
Published evidence is thin and old: NP-likeness helped rank candidates in a CASE setup on only 41 molecules; taxonomic-distance re-ranking gave 1.5-7x F1 gains but requires known sample organism, which we do not have. No evidence found for gains combined with modern learned MS/MS scoring.

### Cited Findings
- Jayaseelan and Steinbeck 2014: NP-likeness filter in SENECA gave significant ranking improvements on 41 small test molecules; useful when spectra leave the problem underdetermined. — [BMC Bioinf 2014](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC4089557/)
- Open-source NP-likeness score implementation (Jayaseelan 2012), intended as a CASE filter. — [PMC3436723](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC3436723/)
- Rutz et al. 2019: taxonomic distance between source organism and candidate producer re-ranked candidates and raised recall/precision, 1.5- to 7-fold F1 increase over ISDB-DNP, MS-Finder, SIRIUS outputs. — [Frontiers Plant Sci 2019](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC6824209/)
- MS2Query combines MS2DeepScore top-2000 with random-forest reranking; reliable analogues for 35% of benchmark spectra (avg Tanimoto 0.63); reference-spectra benchmark, not NP-specific. — [MS2Query](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC10060387/)

### Inferences
- Taxonomy is unusable unless the hidden test or Enveda provides extract organism metadata; check the competition data for any such column. Otherwise skip.
- NP-likeness (open RDKit/Ertl-style score, fully reproducible from COCONUT) is a plausible low-cost stage-2 feature, but must be learned per class with a validation that is not NP-DB-biased (see section 4). Its signal overlaps with the DB-membership flag, so expect redundancy.
- NPClassifier / ClassyFire / CANOPUS: CANOPUS is banned (SIRIUS-derived). NPClassifier is open but I did not verify training-data provenance or licence; a class-conditioned prior would more safely be learned from our own train.parquet spectra (fingerprint-predicted class vs candidate class).
- Pre-2020 evidence does not predict the effect of a learned prior on top of fingerprint scoring; it must be tested.

### Gaps
- No NPClassifier-conditioned scoring or CANOPUS-free class-aware filtering benchmark found.
- No paper quantifying NP-likeness benefit on timsTOF NP data.

## 3. Biosynthetic/reaction-based candidate expansion

### Takeaway
BioTransformer is the open, citeable engine (human/gut/microbial/environmental, ~800 rules); published recall is high for drug metabolism (88-90% in v1 benchmarks) at ~46-49% precision, but is not validated for plant/NP chemistry and I found no recall-vs-size curve for NP analog expansion.

### Cited Findings
- BioTransformer v1: ~2,000 confirmed biotransformations and ~800 rules; recall 88% vs Meteor 71% (precision 49% vs 35%) on 40 compounds; recall 90% vs 61% vs ADMET Predictor on 60 CYP450 compounds; superbio mode simulates only one conjugation step and misses some two-step metabolites. — [BioTransformer 2019](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC6689873/)
- BioTransformer 3.0: authors claim 40-50% more accurate than earlier versions; independent 11-drug ADME benchmark found it best overall of four tools (exact recall numbers not retrieved). — [BioTransformer 3.0](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC9252798/)

### Inferences
- Metabolism rules target xenobiotics; plant NP diversification (glycosylation, prenylation, acylation, methylation, oxidation) is only partly covered. A hand-built mass-delta transform set (+162.053 hexose, +176.032 glucuronide, +14.016 methyl, +15.995 OH, +79.957 sulfate, +42.011 acetyl) applied to training-library structures is a cheaper, fully reproducible alternative; this overlaps the repo's existing gen_tier/reactions.py work.
- Our PubChem pool already contains most such products at the mass window; the gain is in ranking (an analog-of-known-library-structure feature, which the repo already has as analog.py) rather than recall. Expansion matters mainly where the answer is absent from PubChem (a subset of class 3).
- Evidence found does not allow a recall-vs-candidate-count estimate; this must be measured locally on training holdouts of "molecule not in PubChem" class.

### Gaps
- No RetroRules or reaction-based expansion recall data located.
- No data on what fraction of novel NP answers are reachable by one-step transforms of library structures.

## 4. Avoiding pitfalls and best-matching validation split

### Takeaway
The reported failure mode (curated-DB flags help on holdouts, hurt on LB) is consistent with selection bias in holdout molecules; I found no published source on it, so mitigation below is inference.

### Cited Findings
- Task brief (not independently verified): a Kaggle thread reports curated-DB membership flags looked strong on public holdouts but hurt on the LB, and another that popularity prior is overrated on library molecules. Public notebooks use fixed priors (z(fp) + 0.15 ln(1+PubChem substance records) + ln(1+PubMed) plus NP-DB / depositor / synonym / LOTUS-reference bonuses) and score 0.48-0.494 vs our 0.366.
- Competition format: hosted by Enveda on Kaggle, opened 14 Sep 2026, closes 14 Dec 2026; $50k prize pool. — [BusinessWire](https://secure.businesswire.com/news/home/20260915334355/en/Enveda-Is-Launching-the-Next-AlphaFold-Contest.-This-Time-to-Solve-the-Structures-of-90-of-Biological-Molecules-That-No-One-Can-Identify.)
- Community READMEs state class 2 needs formula retrieval from PubChem/COCONUT and class 3 needs a de novo/generative approach (individual competitors' notes, not official). — [example README](https://raw.githubusercontent.com/kabir0774/Enveda-Casmi-2026/main/README.md)

### Inferences
- Because test class 2 is, by definition, in PubChem with no public spectrum, popularity/doc-count features are legitimately informative for class 2 (a molecule with a compound-record in a DB is likely there because it is well documented), but for class 1 (library molecules; also well documented) they add little and may swamp spectral evidence. Fit/calibrate the prior separately per class, with a class detector (the repo already has class3_detector) and per-class weights rather than one fixed S.
- Best validation mimic: build class-stratified holdouts at the molecule level (scaffold/Murcko-cluster split or Tanimoto-threshold split vs the training library). Class 3 proxy: hold out molecules AND remove them from COCONUT/LOTUS/PubChem-popularity-derived features (or at least from NP-DB membership) so features cannot see the answer; class 2 proxy: remove spectra but keep structure in candidate DB. Weight classes 0.28/0.20/0.52 in the score. Check that the holdout's DB-membership rate matches the expected hidden test rate; if the holdout is over-represented in curated DBs, reweight by importance weights or drop membership flags.
- Public-LB is only ~125-130 molecules (high variance, SE of MRR roughly several points), so decisions should rest on a large local holdout with LB as a sanity check, and on paired comparisons.

### Gaps
- Could not read the Kaggle discussion threads; claims are unverified here.
- Could not find any official statement of the class mix on the public LB.
- Enveda-180 as described in its README is drug-like Enamine compounds, not NPs; I could not locate an "enveda-np-examples" set or confirm how Enveda-180 relates to the NP test data, so its use as an NP-proxy validation set should be checked directly in the Zenodo record.

## 5. Quantitative: fraction of novel-NP answers in COCONUT+LOTUS+PubChem; which resources add recall

### Takeaway
No public number found.

### Cited Findings
- GNPS public libraries cover ~2.5% of known NPs (so spectral-library coverage of NP space is small). — [MS2Query](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC10060387/)
- LOTUS holds >750k structure-organism pairs; COCONUT 2.0 ~695k molecules. — see section 1.

### Inferences
- The test definition itself gives a bound: 0.28 + 0.20 = 48% of test molecules are in the training library or PubChem; the 52% "novel" class are by definition absent from PubChem, so PubChem/COCONUT/LOTUS cannot contain them (if COCONUT/LOTUS entries were in PubChem they would not be class 3). Class 3 recall therefore depends only on generation (reaction expansion, de novo models), not on additional DBs. Adding NP DBs helps class 2 ranking and candidate coverage only for structures absent from our PubChem pool (should be near zero given PubChem is 105.9M).
- This implies the DB-membership bonuses matter only for class 2 (and class 1) and are counter-productive for class 3, which is a mechanism consistent with the LB drop; a per-class-detected application is advisable. This is my reasoning, not a published result.

### Gaps
- EnvedaDark / novel-NP benchmark coverage by COCONUT+LOTUS+PubChem: not found in public sources.
- Per-resource incremental recall on a remaining set: not found.

## Suggested priority bets (from inferences)
1. Per-class priors: separate class-2 prior (popularity, NP-DB membership, depositor, LOTUS refs) from class-1/3 handling; apply the class detector; validate with a holdout stripped of curated-DB features for class 3.
2. Keep pool union with COCONUT/LOTUS/NPAtlas (CC BY-NC allowed) as cheap flags; do not expect new recall.
3. Class 3 effort: mass-delta/biotransform analog expansion of library structures with analog-similarity ranking; measure reachability on local holdouts first.
4. Add reproducible NP-likeness (open implementation) as a feature only after per-class holdout test.
