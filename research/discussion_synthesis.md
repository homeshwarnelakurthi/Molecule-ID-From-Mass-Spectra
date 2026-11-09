# CASMI 2026 forum: synthesis of all 149 discussion threads

Sources: `research/raw/discussion/topic_<id>.md`, all **149 of 149** threads in `topics_index.json`, scraped through 2026-11-07. The last 18 were fetched during this pass, so none are missing. Every thread was read in full, including the nested comments.

- **Citation format.** `[#741745]` means `https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/741745`.
- **Host staff.** The hosts are **David Healey** (Enveda) and **Marie Killian** (Kaggle host). **inversion** and **Ashley Oldacre** are Kaggle admin accounts. The scraper marks only HOST-type replies with "(HOST)", but replies from inversion are official too.
- **Score context.** Unless stated otherwise, every score is the **public LB**: about 31% of the roughly 400 hidden molecules, so about 125–132 molecules. On that set one molecule moving from outside the top 25 to rank 1 is worth about 0.008, and a rank 2→1 move is worth about 0.004.
- **Speculation** is marked as *(speculation)*.

---

## 0. Leaderboard timeline (from the forum, for context)

| Date | Public LB fact | Thread |
|---|---|---|
| 09-16 | Library-only submission: 0.151–0.158. Adding COCONUT and analog propagation: about 0.245 | #741597, #742055 |
| 09-17 | haideptry reaches 0.339, rank 1 at that time | #741745 |
| 09-19 | Plateau of 0.32–0.34 for the public analog-propagation lineage. Top of the LB is 0.36 | #742055, #742088 |
| 10-05 | Fork of the "fusion pipeline" (v4 engine, engine 2, PubChem channel, ICEBERG/GLACIER): 0.413 | #745952 |
| 10-09 | MarvinTMB leads with **0.484** | #745072 |
| 10-10 | Public notebooks reach 0.436 | #748068 |
| 10-14/16 | E006/E007/v7c lineage: 0.440–0.446 | #749251, #749412, #749908 |
| 10-24 | Public base 0.464 (dmitriigluzdov). Gold estimated at about 0.471 | #752356 |
| 10-28 | 4,235 teams. **273 teams at exactly 0.472**, 176 at 0.464, only 16 above 0.48 | #753525 |
| 10-30 / 11-03 | Unmodified public copies score 0.477; forks reach 0.479 | #754292, #755319 |
| 11-03 | 4,639 teams. No competition GM in the top 100 | #755373 |

---

## 1. Host and admin statements (verbatim, short), by topic

### 1.1 Public LB, test set, reruns, metric

- **The public LB is computed on the hidden test, not on the visible file.** Healey: "the public leaderboard score is calculated not on the contents of the test.parquet downloadable dummy file … but rather on the public split of the Hidden test set" [#741404].
- **No ID overlap.** inversion: "There is no overlap in IDs between train and test, or between dummy test and rerun test. It's a relatively low-observation test set, so participants should be careful that they don't interpret noise with causation." [#745715]
- **Stereo is stripped.** Healey: "Yes, solutions are stereo-stripped before canonicalization." [#744556] inversion: "The metric has been updated to `RemoveStereochemistry`. This will be applied retroactively" (10-07) [#746878].
- **The hidden test m/z was fixed.** inversion: "The rerun test data has been updated to fix a tiny (mass of an electron) error in some of peak masses. A rerun of all submissions will begin shortly" (10-07) [#746954]. On 10-14: "All notebooks that were submitted before the update to the metric and the hidden test set have been rescored." [#749430]
- **The electron correction applies to the hidden test only.** Killian: "The electron-mass correction was applied only to the hidden test set (not the Enveda-180 data in train.parquet or the Enveda-180 Zenodo release). To apply the same correction to those datasets, subtract 0.000548 Da from positive-mode m/z values." [#748882]
- **Scorer version.** Killian (09-28): "The live scorer is identical to the published casmi-mean-reciprocal-rank v13. It has not changed." [#742265] Killian (10-13): "The live scorer uses first-match MRR and is identical to the published scorer (casmi-mean-reciprocal-rank v13). Adding valid, distinct guesses after an unchanged rank-1 guess will not lower that row's MRR score, provided the submission passes validation" [#748882]. A participant mentions "v14" in [#748029], so the version naming is ambiguous after the stereo update. The scoring notebook is linked from the Overview [#741851, #742274].
- **Empty entries.** Healey: "Empty entries are discarded before ranks are assigned. A;;B is read as two guesses, so B is at rank 2 … A trailing ; is not a guess" [#742274].
- **Class 3 definition.** Healey: "Class 3 is absent from both PubChem and COCONUT." [#742274] Killian: "By definition, class 3 structures are not in PubChem at all and must be predicted de novo." [#748552]
- **No class breakdown will be given.** Killian: "We will not provide the breakdown of the test set, but our hope is that there are enough novel structures to make it worth working on them." [#745758] Killian: "We will not release the information about class categories. Note that these categories were used to describe the test set and in no way impact scores. You are welcome to use more recent updates of the data sources used in train.parquet." [#750684]
- **Both splits contain all three classes.** Killian: "participants should expect members of all three classes in both sets." [#748882] The public/private split is 31%/69%, as quoted in the question in #748882.
- **No ion-mobility data.** Healey: "Its deliberately excluded; the test set has no CCS values." [#743368] Killian: "the test set does not include 1/K0 or CCS. It has the same columns as provided in test.parquet." [#743569]
- **Collision energy.** Healey: the `collision_energy_ev` value "is the nominal value", and "a list means multiple acquisitions merged into one spectrum." [#753419]
- **Training data update.** inversion: "There has been a small update to the training data, adding water loss adducts to some of the samples. It is recommended that you re-download" [#741471].
- **No individual debugging.** inversion: "We are unable to provide individual support for unsuccessful runs" (with a link to `kaggle.com/code-competition-debugging`) [#742463].
- **GPUs.** Killian: "The P100s have been sunsetted." In practice the choice is T4 [#742265].
- **Cross-test-spectra inference is allowed.** Killian: "Yes, automated, unsupervised processing across test spectra at inference time is allowed." [#752297] Healey: using similarity between test spectra of different `molecule_id`s is "yes its allowed" [#751373].

### 1.2 External data: allowed or forbidden

**The headline rule** is in Healey's 10-17 post [#750330], which is pinned and edited into the welcome post [#741359]:

> "decided to remove the restriction on noncommercial license open source data (for example, CC-BY-NC) … External data that is not open source, is not freely available to all, or is proprietary remains against the rules … NIST is not permitted, as it is not open or freely available and the data including derivatives such as model weights cannot be redistributed."

- **Original welcome post** [#741359]: data must be "*free to use*, publicly available and equally accessible". The "commercial use" clause was struck out by an edit.
- **NIST is banned.** Healey: "the NIST dataset is not permitted for solutions, any solution using or trained on NIST will be disqualified." [#744470] He also names METLIN and the Thermo/Bruker/SciEx vendor libraries as datasets to avoid [#742193, #742991].
- **Weights are judged by whether NIST data trained them.** Killian: "The relevant question is whether NIST-derived data was used to train the weights." and "Only checkpoints whose training data excludes NIST-derived spectra are allowed (except for the previously approved exception for GNPS-NIST14-MATCHES)." [#749217] Healey: "If the model weights aren't a derivative of NIST then they are not in violation" [#748799].
- **GNPS-NIST14-MATCHES is the one exception.** Healey: "specifically GNPS-NIST14-MATCHES is allowed … Allowed for library matching and training. However, I believe NIST would consider any newly created such datasets to be derivatives" [#745832].
- **Explicitly allowed, with host quotes:**
  - **train.parquet and anything trained on it.** It "can be treated effectively as open-source and any model trained on it is fine, redistributed artifacts are fine" [#745841]. "The noncommercial provision on the kaggle data license was intended to cover the test data" [#745072]. `enveda-np-examples` "should also be considered open source" [#742193].
  - **MassSpecGym and models trained on it** "with permissive licenses as fair game" [#742991]. "MassSpecGym is allowed, so is GLACIER" [#744338]. "GLACIER/ICEBERG, DreaMS and ChEBI/LIPID MAPS are all fine" [#745841]. The official DreaMS `ssl_model.ckpt`, GLACIER-MSG and ICEBERG-MSG (gen and inten_contr): "Yes, all of those are allowed." [#749217] "Officially released DreaMS checkpoints are fine to use." [#754610]
  - **MIST checkpoints** (Zenodo 23303289, MIT, MSG plus GLACIER-augmented): "yes allowed" [#751373].
  - **FRIGID official checkpoints** (CC BY-NC): "allowed for prize-eligible solutions … must provide the original training code and access to the permitted training data" [#746430, #748882]. Third-party mirrors such as MS-GPT are allowed only if they can be reproduced [#746430].
  - **DiffMS** (Zenodo 15122968) and **DualLGD** (Zenodo 20281201), which were pretrained on HMDB: "Yes, these weights are allowed." [#750252]
  - **TabPFN v2 and 2.5+** are eligible [#748882].
  - **CFM-ID 4**, even though it was trained on METLIN: "CFM ID 4 is fine. It's published by a major lab in a major journal, so we'll proceed with the assumption that the authors had permission" [#743774]. Spectra generated with CFM-ID from COCONUT structures are fine, and an LGPL runtime dependency is fine [#741912].
  - **ICEBERG PubChem atlas** (91.4M predicted spectra from NIST'23-trained weights, with NIST'23 structures excluded): "The atlas spectra are model outputs publicly offered by the authors and can be used." The predicted spectra or just the atlas membership list may be shipped in a private dataset together with the retrieval code [#745134]. *Open:* someone asked whether this still holds after the 10-30 intermediates ruling, and nobody has answered [#745134].
  - **SIRIUS / CSI:FingerID: NOT allowed** [#751373].
  - **Models trained on public libraries only** (MS2DeepScore 2.0, FIORA-OS) are allowed. Chemical language and graph models pretrained on PubChem are allowed [#751373].
  - **PubChem.** "PubChem structures for retrieval are acceptable for prize-eligible solutions." [#741857] Subsets are fine. PubChem-derived statistics such as CID-PMID, CID-Patent and CID-SID counts may be used as ranking features [#748882, #749209, #750461]. A private Kaggle dataset "does not need to be public during the competition" but must be included with a prize solution [#749209]. **PubChemLite** is fine [#751373].
  - **COCONUT.** "COCONUT's own license is sufficient." [#743234]
  - **LOTUS and NPAtlas** are acceptable [#748882]. NPAtlas and HMDB are acceptable [#745072].
  - **Newer GNPS / MassBank / MoNA releases** "are fine to use and CC BY-SA records are acceptable" [#745228]. They can be used as distributed, but data known to violate a licence must be avoided [#749217].
  - **Enveda-180 on Zenodo** (record 21346580, CC BY 4.0): "Yes you can use the Zenodo release" [#743569]. Its 816 structures that are missing from train "likely were filtered out in the train.parquet preparation. Data in the Zenodo release … are fine" [#745148].
  - **The approved list is not exhaustive.** "Competitors are not limited to the external datasets that have been explicitly approved by name." [#748552]
  - **CC-BY-NC-SA and "Other"-licensed Kaggle datasets** "should be fine … we're mostly worried about datasets with very restrictive redistribution licenses, like NIST" [#748363].
  - **EnvedaDark:** "IIRC it was not in fact published" [#754732].
  - **ChemBERTa:** "Yes, chemberta is open source" [#742011].
  - **Formulas as model inputs.** Using a candidate's own molecular formula as input to an eligible model is permitted [#745832].
- **Compute and handling.** Training data may be uploaded to a private Hugging Face repo and trained on cloud compute [#741876]. Private Kaggle datasets are fine [#749209].

### 1.3 Reproducibility and prize/LB eligibility (the most consequential rulings)

- **Shared weights need their training code.**
  - Killian, 10-14: "A team cannot use shared weights without the original training code. Alternatively, teams may retrain equivalent models themselves using permitted data and provide their own training code." [#745072]
  - Killian, 10-19: "the requirement applies to all weights, including competitor released weights trained on train.parquet." [#750612]
  - Killian, 10-27, on `fpnet-full1` and `prvsiyan/casmi26-ranker-features`: "Without the original training code, these components are not eligible. But if you retrain equivalent models with your own published code and permitted data, that would satisfy the rule." [#745072]
- **Intermediates need generation code.** Healey: "We need the code that generates the intermediates as well." [#751373] Bit-for-bit reproduction is not required when upstream sources change, but give "a version number or download date" [#751373]. Healey, 10-30: pre-built datasets are fine if they are free and open, but if "the models that generate those intermediates were using impermissible data, then the solutions can be disqualified". He added on 11-04: "**Intermediates also need to be reproducible. All solutions need to be fully provenanced to their data.**" [#753662] Healey, 11-04: "you may load publicly available weights if the code and data that produced those weights is available" [#753662].
- **Third-party fine-tunes without a recipe are not permitted.** Killian: "a third-party derivative whose recipe is unpublished and whose artifact carries no training record would not be permitted." [#749217]
- **Official checkpoints.** Ship the released checkpoint, a reference to the authors' training code and data, and your own fine-tuning and inference code. "You do not need to re-run the pretraining." [#748882]
- **Published author code is enough, even if not bit-identical.** "Yes, that is sufficient." Modified candidate tables need code documenting the changes [#748882, Q2/Q3 of LeeDongHyuk].
- **Non-reproducible submissions can be removed.**
  - Killian: "We reserve the right to remove submissions that are not reproducible from the leaderboard, regardless of ranking, which would affect the final leaderboard and medal eligibility." and "Yes, the leaderboard would be updated accordingly." [#748882] Healey says the same [#752541].
  - "Submissions found to be noncompliant may be disqualified and removed from the leaderboard." A non-commercial licence alone "does not automatically make a solution ineligible for prizes or medals." [#745615]
  - Healey: "Solutions need to be reproducible. If a solution is using an intermediate or model that isn't reproducible it would be in violation" [#754292]. A final submission must be "reproducible end-to-end from the competition data and openly documented resources? **Yes.**" [#754610]
- **Scope of the check.** Healey, 10-13: "I believe the compliance check only applies to the selected submissions" [#748065]. Killian: "We reserve the right to check any and all submissions." [#748882] On earlier submissions: "prior submissions that are not fully reproducible will not be eligible to win but will not disqualify your future submissions … If there is evidence that a team is knowingly using ineligible data and/or weights on unselected submissions, this may impact their eligibility." [#745841, #748882]
- **One compliant selection may be enough.** Healey, 11-04: if only one of the two selected submissions is reproducible, the team is still considered on that one: "I believe so, unless kaggles rules say otherwise". Public MIT inference code combined with weights a team retrains itself counts as reproducible: "Yes" [#748065].
- **Licence of a winning solution.** The winner must open-source it. Models trained on train.parquet may be open-sourced. "the **test** data when it is released will be restricted to noncommercial use" [#743236].
- **Licence clause 2.5.a.3** covers permitted weights used at inference, but the reproducibility requirement still applies. Candidate lists produced without using the weights are judged as data [#749397].

### 1.4 Questions still open (no host answer as of 11-07)

- The provenance crosswalk and row accession IDs, and the pinned scorer `scriptVersionId` [#751474, #744446].
- Whether the 22 duplicate spectra with conflicting labels will be corrected [#744446].
- Public/private stratification and the hidden test size [#745103, #756064].
- Whether an empty second final-selection slot is auto-filled [#749217].
- BMDMS-NP data, test-time adaptation of weights, and training on ICEBERG atlas outputs [#748882, #745134].
- Whether the ms-pred shim/runner code inside `ahmedberatozer/casmi26-iceberg` / `-glacier` is acceptable (it has no licence) [#753662].

---

## 2. Data issues, leaks, and whether hosts confirmed them

| Issue | Evidence | Host status |
|---|---|---|
| **The visible `test.parquet` is copies of training rows.** All 1,213 spectra (400 molecules) are bitwise-identical to `enveda-180` rows. 1,215 train rows match, 399 molecules map to one inchikey14, and `m_6ebcf9` maps to two. Binned-cosine search gives exactly 1.000, against a median of 0.94 on a true holdout | [#741756, #742278, #741404] | **Documented on the Data page** ("comprised of examples from the training dataset … will be replaced by the hidden test set"). Healey confirms the LB uses the hidden split [#741404]. Not a real leak. |
| **Hard-coding visible `molecule_id`→SMILES.** `imranarif536/casmi26-v44-pairtail-locked-top1` (0.417, previously 0.402) was forked by about 24 teams at 0.416–0.418 | [#745715] | inversion: **no ID overlap** between the dummy and rerun tests. The +0.015 was noise. |
| **One-electron m/z offset in positive mode.** The Enveda-180 calibrant uses neutral Na (22.989769). Positive-mode fragments read 0.49–0.55 mDa high against negative mode | Bryce Hedelius [#743395] | **Confirmed and fixed in the hidden test only** [#746954]. Train enveda-180 and Zenodo are not corrected: subtract 0.000548 Da from positive-mode m/z to match [#748882]. All submissions were rescored [#749430]. |
| **Stereo handling.** The same molecule written with and without stereo gave different metric keys (example: KOJSSZPTECJRNW vs SRMRLHNLDDQJLJ) | [#744556] | **Fixed.** The metric now applies `RemoveStereochemistry`, retroactively [#746878]. |
| **Shipped `inchikey14` is not tautomer-canonical.** 2,904 of 66,490 NP structures (4.4%) change key. The 66,490 shipped keys collapse to 63,449 metric keys | Tim [#742042] | Not addressed. Always use the metric key. |
| **Adduct mislabels in public libraries.** 6.9% of NP-library rows (174,977 of 2,532,125) have a neutral mass more than 10 ppm off. An alternative adduct rescues 40.1%, and 12,043 of 16,037 rescues are **formate `[M+CH2O2-H]-` mislabels** from GNPS/MassBank curation. Enveda labels are **clean**: 0 of 250 np-examples structures miss. Another participant reports about 40k rows affected; [M+Na]+ rows look like [M+H]+, and 2M dimers are unlabeled | DancingLumberjack [#742087], nafspf [#741641], Amirah [#740671] | Not addressed. Do not re-hypothesize adducts on the test; clean library labels for training. |
| **Duplicate spectra with conflicting labels.** 22 pairs of byte-identical spectra carry different inchikey14 (6 isomer pairs, msdial vs riken), for example bergapten and xanthotoxin | [#744446] | No host reply. |
| **Train/test shift.** Train is 46% timsTOF / 30% Orbitrap. Adducts in train: 52% [M+H]+, 18% [M-H]-, 13% dimers. In the visible test: 79% / 16% / no dimers. Precursor m/z in train runs from 2 to 2.4M. CE is written as `60`, `60.0` and `[60.0]`, and there are about 15 instrument spellings | [#744011] | Host: hidden test columns are the same [#743569]. The hidden neutral mass range is 157–1,159 Da (median 348), against 246–439 for the visible file [#741423]. |
| **timsTOF really means enveda-180.** 1,154,969 timsTOF rows, of which 1,153,785 are enveda-180. The 1,184 others belong to the np-examples structures | [#742055] | — |
| **np-examples are not a clean holdout.** All 250 structures also appear in other libraries, with 55,599 spectra in riken, gnps, mona, massbank, pluskal, msdial, drug_plus and masaryk | [#741597, #742055] | — |
| **Zenodo Enveda-180 has extra structures.** 816 inchikey14 (3,193 spectra) are not in train, and about 2,900 more appear only with in-source-fragment adducts | [#745148] | Host: probably filtered out during preparation, and fine to use. |
| **`collision_energy_orig` is negative in negative mode;** `collision_energy_ev` is positive | [#741423, #741641] | Host: `collision_energy_ev` is nominal, and a list means merged acquisitions [#753419]. |
| **Precursor peak present in only 56% of test spectra.** Peaks up to the precursor +2 Da are kept, so the M+1 isotope is visible | [#741423, #743254] | — |
| **Failure mode: filler or junk SMILES.** Padding with invalid SMILES scored 0.000 twice [#742088]. Lower scores after adding guesses [#748029] | — | Host: appending valid distinct guesses cannot lower a row [#748882]. The 0.000 was probably a validation failure. A failing `assert` makes Kaggle **silently score the previous `submission.csv`** [#749412]. |
| **Train file identity.** `train.parquet` SHA-256 is 9423f90e…bd98 | [#744446, #751474] | Unconfirmed as the current revision. |

---

## 3. Technical insights with numbers

### 3.1 Class shares (all estimated; the hosts refuse to give them)

| Estimate C1 / C2 / C3 | Method | Thread |
|---|---|---|
| ~16 / ~45 / ~39 | prvsiyan: library-only LB 0.151 divided by ~0.93 class-1 MRR. The class-2 figure rests on loose assumptions; one commenter's own equation gives about 18% | #741597 |
| 10–15 / 45–55 / 30–40 | haideptry's working hypothesis | #741745 |
| **~28 / ~20 / ~52** | Bull: class weights fitted to several LB scores (predicted 0.334, actual 0.322) | #748524 |
| ≥27.5% class 1 on public | Victor's probe: "library twin only at rank 1" scored 0.275, before the electron and stereo fixes | #742088 |
| ~16% class 1 | Aryan, cosine-only runs, without adduct control | #748524 |
| "almost half novel" of about 132 public molecules | Antriksh; consistent with Bull | #748029 |
| ~11% of answers not in PubChem | Marco, on a ruler built from train (not the test) | #748552 |

*Speculation:* the private 69% may hold a larger class-3 share, because Enveda's business is novel natural products and 31/69 is not a round split [#755039]. Healey's note "enough novel structures to make it worth working on" points the same way [#745758].

### 3.2 Where MRR is lost (class 1/2, retrieval)

- **Ranking beats recall about 17:1** on a class-2 holdout of 250 [#742055, DancingLumberjack]:
  - truth absent from the pool: 1.6%;
  - truth ranked 2–25: 40%, worth +0.274;
  - truth ranked above 25: 2.4%;
  - 36 molecules at rank 2 and 23 at rank 3.
- **Same-formula isomers explain almost all of the gap** (alex chilton, oracle analysis) [#742055]:
  - shipped MRR 0.7315 rises to 0.9869 when same-formula blockers are removed, so **95.1% of the gap is same-formula separation**;
  - about 83 candidates per window, 66 with the truth's formula;
  - 40 of 42 rank-2 blockers have the exact formula, and 69% have a different Murcko scaffold;
  - the median Tanimoto between truth and winner is 0.48.
- **Formula is rarely the problem.** The wrong winner has the same formula about 98% of the time [#743254]. Over 95% of formulas are predicted correctly [#745468].
- **Decomposition of the class-2 CV** [#742088]: rank-1 0.580, rank-2 0.070, ranks 3–25 0.051. The truth is in the top 25 for 96%.
- **Victor's public-LB probes** [#742088]:
  - top-25 ceiling about 0.40 for the 0.324 pipeline (81% extracted);
  - ranker #2 alone 0.055; ranks 3–25 alone 0.059;
  - re-ordering ranks 2–25 by Tanimoto-to-twin gives the same 0.324 total but a different tail in 90% of rows, which argues for **blending**.
- **Honest per-molecule ledger** (n=500) [#752735]: 21.6% in no database, 14.8% in the window but outside the top 25, 39.4% at rank 2–25, 23.8% at rank 1. Conditional MRR is 0.442.
- **Fingerprint representation is not the bottleneck.** Only 11.8% of targets have a bit-identical Morgan-2048 decoy, and the median nearest-decoy Tanimoto is 0.698 [#752735].

### 3.3 Candidate pools: PubChem vs COCONUT vs curated databases

- **Curated databases help early but add nothing once you have PubChem ∪ COCONUT.**
  - COCONUT, ChEBI and LIPID MAPS beat blind PubChem isomer expansion; ±8.5 ppm beat wider windows [#741745].
  - ChEBI, LIPID MAPS and NPAtlas add **no** coverage beyond PubChem ∪ COCONUT. Curated-DB membership flags looked great on holdouts but **hurt on the LB**, because holdout molecules are over-represented in curated databases [#743254].
  - NPAtlas adds 1,113 structures and zero holdout truths. LOTUS is 97.5% already contained [#742055].
  - Eight collections (LOTUS, NPAtlas, COCONUT, PubChemLite, ChEBI, LIPID MAPS, HMDB, MSG) are 95.2–100% inside PubChem. Their union adds 2 of 2,000 truths [#748552, #749217].
- **PubChem results are mixed.**
  - In CV, PubChem contains the answer about 96% of the time but leaves about 10,000 candidates per query [#744417]; elsewhere 5k–10k [#748524].
  - Adding PubChem isomers cut class-2 MRR from 0.52 to 0.35 [#741659, prvsiyan].
  - Full-PubChem expansion (top-50 isomers by a fingerprint model) dropped the LB from **0.335 to 0.205** [#743254].
  - PubChem as a full source gave +0.002, or +0.001 in tail slots 16–25 [#742088].
  - PubChem inserted at fixed ranks gave +0.01–0.02 locally but cut the LB from 0.295 to 0.288. Bull concludes there are "almost no" PubChem-only test molecules [#748524].
  - A 97M-structure expansion was +0.113 locally but only **+0.003 on the LB** [#752735].
  - It is net positive only when paired with strong same-formula ranking [#743254].
  - The public lineage uses a gated **PubChem promotion rule**: `rel > 250` ("# Skomuro LB 0.403 Rule"), later lowered to `rel > 150` in the 0.446+ notebooks. Promotion thresholds bought +0.006 once [#748068, #749908, #752356].
- **Mass window:** on timsTOF, 99% of precursors fall within about 5 ppm. Moving from 8.5 to 10 ppm leaves the candidate count unchanged [#743254].

### 3.4 Popularity prior trap

- **It is far weaker on the LB than in CV.** A PubChem popularity prior lifted CV class-2/3 MRR from 0.11 to 0.61 (+0.50), but the **LB only from 0.146 to 0.221 (+0.075)** [#748068, Aryan].
- **Why: library molecules are popular.** By popularity alone the answer is #1 in its 10 ppm PubChem window for **67% of np-examples** molecules but **about 0% of enveda-180 molecules without public spectra** (top-25 rate 99% vs 0.7%) [#748068, #748524].
- **Consequence:** any CV built from library molecules overrates such priors. Validate on "no public spectra" structures (Aryan's S2 split) [#748524].
- **Licence status:** CID-PMID, CID-SID and CID-Patent counts are allowed [#748882, #750461]. The dataset `dmitriigluzdov/casmi26-pubchem-popularity-prior` ships its build scripts [#754574].

### 3.5 Isomer-discriminating evidence: what worked and what did not

- **In-silico fragmentation (MetFrag-lite) gains depend on the setup.**
  - NeckBeard's ablation [#743254] of down-weighting 2-bond cuts (×0.6), linear intensity, 0.005 Da tolerance and H shift −2..+3 gave +0.065 on the tuning panel, but only **+0.023 ± 0.007 on held-out panels** (2.8× inflation). The LB moved 0.341→0.336, i.e. nothing.
  - Allowing 3-bond cuts cost −0.031, and multi-path penalties cost −0.015. Hand-written bond-propensity weights did nothing: **parsimony helps, hand-coded chemistry does not**.
  - Udam: offline gains below about 0.03 are invisible on the LB. The conversion is panel gain × isomer-limited share (about 1/3), minus overlap [#743254].
  - Against a shipped ranker, alex chilton saw MetFrag-lite at only +0.0037 (+0.0025 by leave-one-out, "free to delete") [#742055]. starkhushi found fragmentation choice tests below chance [#742055].
  - In contrast, Aryan's LambdaRank with **explained intensity of 1–2 bond cuts (±2H, 10 ppm) as the gap to the best candidate** was the single most important feature: S2 split 0.502→0.627, analog features 0.660, **LB +0.03–0.04** [#748524, #749251].
  - Truthseeking: single-bond fragmentation gives 16.7% top-25 vs 8.9% for a mismatched control [#744417]. Udam: connectivity-aware evidence is "where we found gains" [#743254].
- **ICEBERG/GLACIER forward simulators** (MSG-trained) give mixed results.
  - Public lineage: adopted as "+0.013", then dropped ("with ICEBERG 0.402, without 0.417") [#748068].
  - Bull: ICEBERG re-ranking gives +0.02 on class 2 overall but **about 0 on structures not in MassSpecGym** (memorization) [#748524].
  - As a learned feature: +0.0015 in the stratum with more than 100 candidates [#742055].
  - But across 481 public-lineage versions, the **largest repeatable steps (+0.008 each) came from giving ICEBERG/GLACIER evidence on more molecules** (N1A proxies, N1 challenger) [#752356].
  - A run of the E007 pipeline with ICEBERG and GLACIER takes about 2h38–2h44m [#749251].
- **Small or no-gain features** (alex chilton [#742055]): connectivity scoring 0; formula/sub-formula gate 0; collision-energy depth moved 4 of 249; S-CNLF fails 54.6%; ring-cut infeasibility −0.0018.
- **DreaMS.** It separates same-molecule pairs at AUC 0.88, but on the actual blocked pairs it is closer to the truth in only 20 of 42, i.e. below chance [#742055]. It is used as a retrieval embedding demo against MassSpecGym embeddings [#744893].
- **Isotopes.** M+1/M0 gives carbon count to ±25%, usable in 41% of molecules, for +0.011 only. M+2 is suppressed about 9× [#743254].
- **CCS / ion mobility** is not available in the test [#743368].
- **Collision energy** (visible test): intensity-weighted mean fragment m/z over precursor is 0.64 / 0.44 / 0.36 at 20/40/60 eV; merged spectra sit at 0.57. Only 24% of molecules have the full positive ladder [#741423].
- **Multi-adduct agreement.** Neutral masses agree to a median of 1.3 ppm (p90 3.1). 97 of 400 molecules appear in both polarities [#741423].
- **Aggregating across spectra.** One feature gave +0.019 at CV counts but +0.0065 ± 0.0033 when matched to test counts. The LB moved +0.008 [#742055].
- **Peaks.** Test median is 230 peaks vs 27 in train. At a 1% floor these become 18 vs 14, so most of the apparent shift is noise floor [#741404, #741423].

### 3.6 Spectrum→fingerprint models (FPNet) and rankers

- **haideptry's 0.339 FPNet** [#741745]: a 6-layer Transformer predicting 6,930 bits, scored as `f_c·z` (a Bernoulli log-likelihood), which is fast for tens of thousands of candidates. It feeds 31 features into a HistGBM (4 seeds × 2 priors) plus confidence gating.
- **Offline gains do not transfer.**
  - Own FP models with random-2% holdout hard-negative top-1 of 0.694 and 0.640 scored LB 0.330, below the originals (0.335). Random structure splits leak [#742055].
  - Public FP models score about 0.80 on public libraries vs about 0.49 on held-out timsTOF NPs. Fine-tuning on timsTOF raised hard-negative top-1 from 0.459 to 0.491, but the **LB fell from 0.337 to 0.328** [#742055].
  - "Fine-tune on timsTOF" really means "fine-tune on enveda-180 drug-like chemistry" [#742055].
- **FPNet training recipe** [#745952]: BCE plus hard negatives from the 10 ppm pool window, merge augmentation, bit-prior initialisation.
  - A second FPNet scored 0.548 vs 0.579 window MRR and added only +0.002 to the ensemble.
  - A 4-model ensemble went 0.335→0.337 [#742055].
  - An independent FP+ranker engine merged by RRF gave +0.001 [#748029, #749251].
- **Rankers.**
  - LightGBM LambdaRank beats a hand formula, mostly on class 2 [#756504, #749251].
  - Ranker seed noise is ±0.006–0.007 [#742088, #743254]. A seed change moves class-2 MRR by about 0.02 [#748524].
  - Engine-2 `max_depth` 6→7 gave +0.003/0.004 on older bases but −0.008 on the 0.464 base [#752356].
  - Ranking with a model that differs from the one the ranker was trained on cost about 0.02 on the LB [#749251].
  - A two-ranker engine (prvsiyan 0.65 + megayak 0.35) scored 0.323 vs 0.335 [#742055].
- **List-relative features.** Engine 1's ranker uses ranks, z-scores, gap-to-best, softmax and formula share. Adding candidates re-scores the originals and reshuffles the top 5 in about half the molecules [#752356].

### 3.7 Fusion and rank-1 protection (MRR shape)

- **Why generation is risky under MRR.** Moving a confident hit from rank 1 to rank 2 costs 0.5, while recovering a class-3 molecule at rank 5 gains only 0.2 [#741659].
- **Insert the alternative engine's top-1 at rank 2.** When engine 2's top-1 differs from the final #1, insert it at rank 2: E006 0.440→0.442 and v7c 0.441→0.443 [#749412].
  - Masked probes on disagreements: E006 was right on about 13, engine 2 on about 3.
  - Swapping engine 2's pick to rank 1 scored 0.403.
  - Inserting engine 1's pick at rank 3 was neutral.
- **Locking the engine's confident picks** raised validation from 0.63 to 0.89 but moved the LB from 0.413 to 0.409. Np-example structures are well documented and do not behave like the test's class 2 [#745952].
- **What separates 0.446+ from 0.443:** `rel>150` PubChem promotion, a metric-identity-exact engine-2 rank-2 insert, and the CC-BY ChEBI/LMSD candidate set [#749908].
- **Most other tweaks are noise.** About 20 tweaks were flat: gate thresholds, a sixth slot, LOTUS and popularity weights [#752356]. "Most of our 'small improvements' … ended up slightly worse" [#749908].

### 3.8 Class 3 (novel) attempts: mostly negative

- **Rule-based biotransformation** (blaise) [#753400]: 15 nearest analogs, 65 rules, up to 2 steps, 10 ppm.
  - The truth is generated 46% of the time with no analog limit, 32% if analogs are capped at Tanimoto ≤0.7, and 16.5% at ≤0.55.
  - Class-3 MRR is only 0.080 / 0.056 / 0.030, while costing 0.004–0.011 on in-pool molecules.
  - Expected gain is +0.004–0.010 if class 3 is 20% of the test. Not used.
- **Derivative candidates** (±O, ±CH₂, ±hexose, +acetyl, ±2H on strong analogs) gave 0.337→0.335 [#742055]. Novelty simulations by deleting the truth overstated reach about 3×, and generated candidates did not pay off on the LB [#743254].
- **Engine-1 generator** (Kino Lutor, V22) [#750241]: of 130 molecules absent from the candidate databases, only 7 were ranked first. Yet the generator *could* produce the truth for 100 of 130 given suitable parents. The default uses 6 parents; 12, 20 and 30 were being tested.
- **"Genfix"** (features-frozen generation) [#752356]: 20 parents × 100 children (500 total). Only new structures are inserted, on the first run's score scale minus δ=2.
  - On a "thin class-1" bench, ungated gen20 knocked the truth off rank 1 in 18 of 270 molecules (and cost −0.010 on the LB). Genfix knocked it off in 0 of 270.
  - Combined with a candidate-level PubChem gate: 0.464→0.465.
- **Monte Carlo graph rewiring plus FPNet** (Toshiko Miyake) [#755089]: +0.006–0.011 locally, nothing on the LB. GFN2-xTB energies show generated isomers are not less stable (median ΔE +1.7 vs −2.7 for the correct structures), so stability is not the filter. *Hypothesis:* biosynthetic reachability is.
- **Other reports.**
  - Tra Crew: a class-3 lever giving +0.003–0.004 on the LB, possibly +0.007–0.010 more, limited by GPU [#751300].
  - Bull and Mansur: local class-3 gains do not transfer to the LB [#751300].
  - Ace: class-3 score 0.0043 [#753363].
  - YahiaZakaria's three-mask validation: class 1/2/3 = 0.933 / 0.630 / 0.347 [#745952].
- **Generative models with weights** (all allowed): FRIGID (missing NGBoost token-length predictor) [#750401], DiffMS (MIST encoder reproducibility issue #27) [#750444], DualLGD, MS2Mol (Enveda; EnvedaDark, 226 NPs) [#745029].
- **Ideas.** hengck23's "trick": train a SMILES→MS/MS forward model, which can then score generated candidates or produce synthetic training data [#744343]. Also a peak→fragment-formula→assembly route ("neural SIRIUS") [#745070]. GrAFF-MS is NIST-trained and therefore not allowed [#744343].

### 3.9 Runtime and compute

- **Limits:** 9 h GPU notebook; T4 only, since P100 is retired [#742265]. Quota is 30 GPU-h/week plus 20 TPU-h/week [#742082].
- **Measured runtimes:** the full E007-type pipeline with ICEBERG/GLACIER takes about 2h38–2h44m [#749251]. A light pipeline commits in 317 s [#745866]. Scoring takes hours [#742789].
- **Fragmentation needs budget.** A 300 s fragmentation budget left 161 of 400 molecules unscored [#749251].
- **Pin the Docker image.** An unpinned copy of a 0.441 notebook scored 0.427 because of Python 3.13 vs 3.12 [#749908].
- **GPU runs are not bit-reproducible.** Identical code scored 0.437 vs 0.440 [#748029].
- **Rerun behaviour.** In the rerun, both `test.parquet` and `sample_submission.csv` are replaced [#745866]. **Never hard-code 400** [#749412].
- **Silent dead artifacts.** Offline artifacts keyed to the visible test's masses or formulas match nothing at grading and fail silently [#744172].

---

## 4. Validation strategies and their findings

1. **Hold out by the metric key (inchikey14 after tautomer canonicalization and stereo stripping) across every library.** Assert zero self-matches in a library search of the holdout [#742055, #748524, #756504]. Holding out by `ingest_lib` or by random rows inflates CV to 0.33–0.37 [#741597].
2. **Match spectra per molecule to the test.** The test averages about 3.03 spectra per molecule, CV about 4.3–5.0. Use 5+ resampling draws; a single draw varies by ±0.011 [#742055, #748524]. Restrict to the 10 test adducts. Use about 80/20 pos/neg and precursors of 240–470 [#744011].
3. **Simulate classes by masking** [#748524, #751356, #745952]:
   - class 1: remove the same-library spectra;
   - class 2: remove all spectra of the structure;
   - class 3: also remove candidates with Tanimoto ≥0.7 to the truth.
4. **Simulate class 1 cross-instrument.** No public library has timsTOF NP spectra, so a real class-1 match has median entropy about 0.90, against about 0.99 between public libraries. Hide the whole instrument family [#756504].
5. **Bull's set: 1,250 held-out structures** [#748524]: 250 np-examples, 600 NP structures in COCONUT but not in MassSpecGym, and 400 not in COCONUT. Weight classes by an LB-fitted mix of **~28/20/52** (predicted 0.334 vs actual 0.322). Bootstrap over structures. Average seeds.
6. **Evaluate MSG-trained models only on structures not in MSG** [#748524].
7. **Aryan's S1/S2 splits** [#748524, #749251]. S1 is the 250 np-examples structures (all have public spectra). S2 is 490 held-out enveda-180 structures with no public spectra (class-2-like; the answer is reachable only via PubChem). The two disagree sharply on priors; only accept changes that help S2.
8. **Two proxies** [#743254]: a public-library class-2 holdout plus a small timsTOF NP panel. When a change targets NP chemistry, the timsTOF panel predicts better. Also use a **same-formula isomer panel** as a sensitive development metric, built on several datasets so it is not tuned to one.
9. **Do not tune on the evaluation panel.** Doing so inflated a gain 2.8× [#743254].
10. **Controls must be able to fail.** A blind control reading 0 was vacuous because its candidate coverage was 0 [#752735]. The halogen-isotope control was vacuous too [#742055].
11. **Local→LB transfer is weak and inconsistent.** Fingerprint ranker +0.009 local → +0.019 LB; 97M pool +0.113 → +0.003; larger ranker +0.011 → −0.011 [#752735]. The direction matches but the size is about 4× smaller [#748524, #749251]. Tra Crew built a calibrated mock scorer that predicted his last ~15 submissions [#751356].
12. **Noise math.**
    - Public set is about 125 molecules. The SE of a difference is about 0.016 [#743254].
    - Real +0.005 gains show as losses 31% of the time. Best-of-7 variants gains +0.019 from noise alone [#753511].
    - 85%-agreeing pipelines show a 0.005 fake gain 40% of the time [#753525].
    - A paired offline comparison on 600 molecules has SE about 0.0065 [#753511].
    - Treat differences below about 0.006–0.01 as unmeasurable [#742055, #742088].
13. **The public lineage has no CV backing.** Its 0.43+ score was never cross-validated, and `fpnet_full1` was trained on all the data, so it cannot be validated [#748068].

---

## 5. External datasets and models (Kaggle slugs and licences as stated)

| Asset | Content | Licence / status | Thread |
|---|---|---|---|
| `pri2si17/coconut-natural-products-2026-09` | COCONUT dump | COCONUT CC0 / CC BY 4.0 | #741607 |
| `aryanawasthiteykik/casmi26-coconut-morgan-maccs-fingerprints` | 436k COCONUT 2.0 structures with Morgan-2048 + MACCS, sorted by mass | — | #748540 |
| `aryanawasthiteykik/casmi26-spectrum-to-fingerprint-mlp` | Aryan's own spectrum→FP MLP | — | #748540 |
| `samartalwar/casmi-2026-spectral-library-massbankharmonized` | 139,744 MassBank spectra (20,204 structures) incl. 648 CASMI 2012/2016 | MassBank per-record | #741874 |
| `rishavae/casmi-2026-candidate-database` | ~18M structures: COCONUT (460k) plus a PubChem bioactive slice (100–1,200 Da), deduplicated on IK14 | — | #753724 |
| `truthseeking/casmi-2026-experiment-compendium` | 377-page experiment log | — | #744417 |
| `ahmedberatozer/casmi26-v4b-models`, `-v3-models`, `-fpnet-full1`, `-v2-pool`, `-pubchem-tier`, `-iceberg`, `-glacier` | Engine-1 FPNet banks, rankers, pool, PubChem tier, ICEBERG/GLACIER packages with shims | "Other (non-commercial)". **Training code was later published as `ahmedberatozer/casmi26-training-code` (MIT, 10-19), with known gaps (not bit-exact)**. The iceberg/glacier shim code has no licence | #745072, #748065, #748882, #753662 |
| `prvsiyan/casmi26-fp-models-v2`, `prvsiyan/casmi26-ranker-features`, `prvsiyan/coconut-casmi26-candidates` | FP models, ranker features, COCONUT candidates | CC BY-NC-SA. Ranker-features was **ruled ineligible without training code** (10-27). prvsiyan released partial scripts on 10-31 | #745072, #753662 |
| `megayak/casmi26-simulated-ranker-rows` | Simulated ranker rows | CC0, no generation code | #753662, #754292 |
| `dmitriigluzdov/casmi26-attributed-v4g-reproduction-assets` | Bundles byte copies of prvsiyan ranker-features and megayak rows; used by the 0.477 notebook | Reproducibility at risk (Healey 11-05) | #754292 |
| `dmitriigluzdov/casmi26-fold-safe-fpnet` | 5 FPNet checkpoints plus training scripts | Apache-2.0 | #748882 |
| `dmitriigluzdov/casmi26-pubchem-popularity-prior` | PubChem documentation counts and depositor flags, with build scripts | — | #754574 |
| `dmitriigluzdov/casmi26-natural-product-knowledge-table` | Includes 751 harmonized MassBank/MoNA/GNPS spectra | Generation code requested | #753900 |
| Zenodo 20042904 (Cappelletti) | 443,905 GNPS+MSG spectra / 45,007 SMILES | CC BY 4.0 | #754574 |
| Enveda-180 Zenodo 21346580 / 20436851 | 1.16M timsTOF spectra of 184k Enamine compounds, **with CCS and RT** | CC BY 4.0, allowed | #743569, #755965 |
| Public S3 mirrors (scigantic) | Enveda-180, COCONUT 10-2026 (738,794), LOTUS (674,454), MassBank 2026.03 open records (96,949), GNPS community CC0 (581,722) | Open licences; 2,077 Enveda-180 compounds also have GNPS [M+H]+ spectra | #755965 |
| GNPS-NIST14-MATCHES | GNPS library annotated via NIST14 | **Explicit exception: allowed** | #745832 |
| MassSpecGym, ICEBERG/GLACIER MSG (coleygroup/ms-pred), MIST (Zenodo 23303289), DreaMS (Zenodo 10997887), FRIGID (Zenodo 19685145, CC BY-NC), DiffMS (Zenodo 15122968), DualLGD (Zenodo 20281201), CFM-ID 4, TabPFN, ChemBERTa, MS2DeepScore 2.0, FIORA-OS | Models | Allowed (see §1.2) | — |
| ICEBERG PubChem atlas (iceberg-ms.mit.edu) | 91.4M predicted spectra | Allowed as model outputs; post-10-30 status unconfirmed | #745134 |
| SIRIUS/CSI:FingerID, NIST, METLIN, vendor libraries, GrAFF-MS (NIST-20) | — | **Not allowed** | #751373, #744470, #742193, #744343 |
| BMDMS-NP (2,739 plant NPs, ~289k spectra; AGPL code, no data licence) | — | Asked, no answer | #748882 |
| GitHub `Majyles/kaggle-casmi-2026` | Clean open pipeline (0.313): identity search, analog propagation, LightGBM lambdarank | Open | #756504 |

**Key public notebooks referenced:**
- prvsiyan `analog-propagation-casmi-2026-baseline`
- haideptry `0-339-top-1-4-channel-transformer-analog-ensemble`
- octaviograu `enveda-molecule-evidence-ranking`
- starkhushi EDA / modeling / fragmentation-check notebooks
- josefreitasalvesneto statistical tour
- hengck23 DreaMS demo
- aryanawasthiteykik `casmi26-validation-that-behaves-like-the-test`, `casmi26-the-popularity-prior-trap`, `casmi26-gpu-fingerprint-fragmentation-ranker`
- antriksharya `casmi26-v7c-e2rank2-0-443`
- cosmorin `casmi26-how-to-reproduce-a-0-465-public-score`
- dmitriigluzdov "The Data Behind Spectra to Structures" (the 0.464 base)
- harshitsama leaderboard noise check

The public lineage chain, roughly in order, credited in [#749412, #752356]: prvsiyan → ahmedberatozer (engine 1, v4b) → canqiang (E006) → saddamaditya (v7c, MetFrag-lite) → flexonafft (metric-identity fusion) → samanyu1808 (ICE fallback) → obstacledeveloper (metric-safe tail) → dmitriigluzdov (0.464) → 0.472/0.477 copies. Also credited: Igor Zharov, Seyit Kaan Güneş, Saner Turhaner, dariushafshar.

---

## 6. Top participants' disclosed methods

- **haideptry, "[0.339 Top 1 Solution]"** (09-17) [#741745]. Score path 0.149 → 0.193 → 0.205 → 0.239 → 0.339.
  - Four channels: (1) exact spectral match (entropy, cosine); (2) mass-shifted analog propagation, `AnalogScore(c) = Σ_a Sim(q,a)^4 · Tanimoto(f_c, f_a)` with ±CH₂/±OH/±hexose shifts; (3) MetFrag-lite chemical heuristics as a filter; (4) the FPNet 6-layer Transformer (6,930 bits).
  - 31 features, HistGBM with 4 seeds × 2 priors, confidence gating, ±8.5 ppm.
  - COCONUT 2.0, ChEBI and LIPID MAPS were better than blind PubChem.
- **MarvinTMB**, LB leader at 0.484 (10-09) [#745072, #746302]. Discloses nothing except "You do not need NIST or any additional data for a better score" [#744470], an analytical ceiling of about 0.76 with a realistic maximum of about 0.55 (by class extrapolation), and support for remapping IDs [#745715].
- **Adarsh, "All you need is a good ranker"** [#743974]. CV MRR is 0.846 in regime A (class 1) and 0.584 in regime B (class 2). Few molecules are missing from the top 25, so the bottleneck is the ranker. Over 95% of formulas are correct; isomers are the failure [#745468].
- **Udam Liyanage, "Lessons from ~30 submissions"** [#743254]. Lessons: don't analyse the visible test; dedupe by the metric key (8% of holdout molecules had a tautomer twin under a different PubChem key); 98% of errors are same-formula; the window width doesn't matter; curated DBs add nothing; novelty simulations overstate reach 3×; one molecule ≈ 0.0025 of total MRR; GBDT seed noise ±0.007; track two proxies; connectivity-aware evidence wins.
- **hengck23, "trick: train a smiles to MS/MS predictor too!"** [#744343]. Build a forward model (SMILES, adduct)→MS/MS alongside the inverse. Uses include candidate scoring, synthetic data and cycle consistency (dMSdMol). Also "Understanding the actual task" [#745029], which points to Enveda's MS2Mol, EnvedaDark, MS2Prop and PRISM and to NP databases (COCONUT, LOTUS, NPAtlas). Also a DreaMS retrieval demo [#744893] and fragment-formula-assembly ideas [#745070].
- **DancingLumberjack / alex chilton** [#742055, #742087, #742088]. Most rigorous ablations, numbers in §3.2 and §3.5. Their conclusion is "isomer discrimination after analogs have spoken"; seven same-formula separators failed against the ranker.
- **Bull** [#748068, #748524, #751300]. Validation framework, the 28/20/52 class fit, the warning about public-notebook overfitting, and local class-3 gains that do not transfer.
- **Aryan Awasthi** [#748068, #748524, #749251, #749908, #752356]. Independent engine (own spectrum→FP MLP plus LambdaRank with fragmentation and analog features) scoring 0.272 alone. The popularity-trap analysis. Docker pinning. Genfix. From a team at 0.464–0.465 he estimated gold at about 0.471 and his own odds as low.
- **Antriksh Arya** [#749412]. Masked LB probes plus the engine-2 rank-2 insert (+0.002).
- **YahiaZakaria20** [#745952]. 0.413 fork, three-mask validation (0.933/0.630/0.347), an exact CPU replay of the fusion stage for 50-setting grids, and an FPNet training kernel.
- **NeckBeard** [#743254]. MetFrag-lite ablation, held-out correction, and PubChemLite (+385,760 structures, pool 712k→1,074k).
- **Victor alexandre** [#742088]. LB probes and the 0.40 ceiling.
- **starkhushi** [#742055]. 0.158 → 0.223 → 0.243 → 0.250 → 0.283 with their own pipeline, then a plateau at 0.335–0.337 on the prvsiyan lineage.
- **Pathik Patel** [#752735]. An honest retrieval baseline (0.281–0.303) with failure ledgers.
- **Yohann Roux** [#756504]. Open-source pipeline (0.313).

---

## 7. The 15 most actionable takeaways for a team aiming at top-5 (ranked)

1. **Build only on fully reproducible components, retrained by us where needed.** Hosts may remove non-reproducible *selected* submissions from the leaderboard, medals included, and re-rank the LB [#748882, #752541, #754292, #754610]. Shared weights and intermediates need their original training or generation code [#745072, #750612, #753662].
   - `prvsiyan/casmi26-ranker-features` and `fpnet-full1` were ruled ineligible without code [#745072].
   - `megayak/casmi26-simulated-ranker-rows` and the v4g bundle are at risk [#754292].
   - Several hundred teams sitting at 0.472–0.479 depend on these assets, so a top-5 finish is likely decided by teams with clean, independently validated pipelines. *(Speculation: post-check removals could reshuffle the LB.)*
   - Keep version and download dates for every source [#751373].
2. **Do not steer by the public LB.** It has about 125 molecules, a difference SE of about 0.016, and best-of-K winner's curse [#743254, #753511, #753525]. Build a structure-disjoint CV:
   - metric-key holdout across all libraries;
   - spectra-per-molecule matching with 5+ draws;
   - class masking;
   - MSG-exclusion for MSG-trained models;
   - an S2-style "no public spectra" split;
   - class weighting fitted to the LB (~28/20/52);
   - paired bootstrap tests and multi-seed averages.
   
   See [#742055, #748524].
3. **Assume class 3 is large (about 40–52%) and possibly larger in private** *(speculation)* [#748524, #755039, #745758]. This is the main differentiator left. Nobody has shown a robust LB gain yet; the best reports are +0.003–0.004 [#751300] and genfix's +0.001 [#752356]. Analog-parent generation can reach the truth for 46% (or 100 of 130 with good parents), but ranking it is the problem [#753400, #750241].
4. **Generate safely.** Protect rank 1. Insert generated or novel candidates only below confident database hits, on a frozen score scale (genfix, δ penalty), gated by a "retrieval failed" detector. Validate on a thin-class-1 bench (ungated generation pushed truths off rank 1 in 6.7% of molecules, −0.010 LB) [#752356, #741659].
5. **Make same-formula isomer discrimination the core of the class-1/2 ranker.** It accounts for 95% of the class-2 gap, and 98% of errors are same-formula [#742055, #743254]. Use a learned listwise ranker (LightGBM LambdaRank) with list-relative features [#756504, #749251, #752356].
6. **Use parsimonious in-silico fragmentation as a relative feature.** Explained intensity of 1–2 bond cuts, ±2–3 H, tight tolerance, linear intensity, 2-bond cuts down-weighted, expressed as the gap to the best candidate: S2 0.50→0.63, LB +0.03–0.04 [#748524, #749251, #743254]. Do not add 3-bond cuts or hand-written propensities [#743254].
7. **Extend forward-simulator coverage.** Getting ICEBERG/GLACIER (MSG, allowed) or CFM-ID 4 / our own forward model to score more molecules gave the biggest repeatable public steps, +0.008 each [#752356]. Our own SMILES→MS/MS model ("hengck23 trick") also enables generation scoring [#744343]. Beware memorization: evaluate only on structures not in MSG [#748524].
8. **Pool: train structures ∪ COCONUT ∪ gated PubChem.** Curated databases add about 0 beyond PubChem ∪ COCONUT [#743254, #748552]. Blind PubChem expansion is catastrophic (0.335→0.205) [#743254]. Promote PubChem candidates only through a calibrated gate (rel>150 was the best public setting) [#749908]. Validate on S2, because there are probably few PubChem-only test molecules [#748524]. Keep a ±5–10 ppm window, since the window width barely matters on timsTOF [#743254].
9. **Treat the popularity prior with suspicion.** It is worth +0.50 in library CV but only +0.075 on the LB [#748068]. It is allowed (CID-PMID/SID/Patent counts) [#748882], but weight it from S2-type validation only.
10. **Get the metric identity exactly right.** RDKit 2026.03.3, tautomer canonicalization, stereo removal, IK14. Deduplicate all 25 slots with this key; 4.4–8% of structures have tautomer twins [#742042, #743254, #744556, #746878]. Never emit unparseable filler [#742088].
11. **Correct the positive-mode m/z of train enveda-180 by −0.000548 Da** to match the corrected hidden test, if tight fragment-formula tolerances (≤5 mDa) are used [#748882, #743395].
12. **Exploit test structure legally.**
    - Pool evidence across all spectra of a `molecule_id`: polarities, adducts (neutral masses agree to 1.3 ppm), and CE ladders, keeping in mind that merged lists are separate acquisitions [#741423, #753419].
    - Transductive cross-molecule processing is explicitly allowed [#752297, #751373].
    - Do not re-hypothesize adducts on the test, since Enveda's labels are clean [#742087]. Drop dimer adducts and clean formate mislabels in training libraries [#742087, #744011].
13. **Blend independent engines with rank-aware fusion.** Insert a second engine's top-1 at rank 2 on disagreements (+0.002) [#749412]. A Tanimoto-to-analog ordering finds a different 90% of tail hits [#742088]. Use RRF over metric identities with top-1 protected [#749251]. Expect small gains: additional FPNet seeds give +0.002 [#745952].
14. **Engineer the notebook defensively.**
    - Pin the Docker image (0.441 vs 0.427) [#749908].
    - Never hard-code 400. A failing assert silently scores the previous CSV [#749412].
    - Build mass-keyed artifacts live, not from the visible test [#744172].
    - Budget runtime, since a full ICEBERG/GLACIER pipeline takes about 2.7 h and a fragmentation timeout left 161 of 400 molecules unscored [#749251]. T4 only.
    - Plan for 30 GPU-h/week; use cloud training, which is allowed [#741876, #742082].
15. **Choose final submissions for robustness and diversity.** At least one selection must be fully reproducible; Healey says one compliant selection still counts [#748065]. Prefer the variant with the best structure-disjoint CV, weighted toward class 2/3, over the best public score. Hundreds of identical forks will move together on private [#753511, #755319].

---

*Coverage note:* All 149 topics were read. About 30 are low-content: team-up requests, beginner questions, a learning roadmap, certificates, and complaints about forks. They are not cited individually where they hold no facts (e.g. #741666, #742171, #742186, #743064, #744612, #745056, #745645, #746155, #746478, #749778, #750703, #751689, #751908, #752234, #752498, #753686, #750572). Two posts appear truncated in the source itself: #748552 (Marco's eight-collection table) and #752846 (Marco's "visible split says 0.99" post); their key numbers are cross-checked against #749217.
