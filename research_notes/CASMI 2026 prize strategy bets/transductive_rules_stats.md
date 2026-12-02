# Transductive methods, rule boundaries and statistics for Enveda CASMI 2026

Research limits: the Kaggle Rules, Data and Discussion pages could not be retrieved (the fetch returned only the page title, and the BusinessWire release returned 403). Rule text below is therefore NOT quoted from Kaggle. Anything marked UNVERIFIED must be read by the team on the Rules tab before relying on it.

## What do the Rules and host statements say about test-set use, probing, external data, teams, final selection and code constraints?

### Takeaway
I could not retrieve the official Rules text, so no rule can be quoted with its section name. Secondary sources confirm only that this is a code competition with internet off, a roughly 400-molecule / 1,500-spectrum hidden timsTOF test set, and a 7 Dec entry and team-merge deadline. The legality of test-set transduction, leaderboard probing, external data and team size remain unconfirmed and must be checked manually.

### Cited Findings
- Competition runs 14 Sep to 14 Dec 2026 (23:59 UTC); the entry and team-merge deadline is 7 Dec 2026; the prize pool is $50,000 with $16k for first place — [community README](https://raw.githubusercontent.com/ibnmarzuk/casmi26-molecule-id/main/README.md); the search summary of the press release gives the same dates and the 7 Dec deadline — [BusinessWire release (listed in search; page itself returned 403)](https://secure.businesswire.com/news/home/20260915334355/en/Enveda-Is-Launching-the-Next-AlphaFold-Contest.-This-Time-to-Solve-the-Structures-of-90-of-Biological-Molecules-That-No-One-Can-Identify.)
- It is a Kaggle featured code competition; the notebook must run with internet off and write /kaggle/working/submission.csv; scoring happens only when the notebook re-runs on the hidden test set — [community README](https://raw.githubusercontent.com/ibnmarzuk/casmi26-molecule-id/main/README.md)
- Hidden test is about 400 molecules and about 1,500 timsTOF spectra, none published; training is about 2.5M spectra from about 275k molecules, including Enveda-180 — [search summary of the release](https://secure.businesswire.com/news/home/20260915334355/en/Enveda-Is-Launching-the-Next-AlphaFold-Contest.-This-Time-to-Solve-the-Structures-of-90-of-Biological-Molecules-That-No-One-Can-Identify.) and [community README](https://raw.githubusercontent.com/ibnmarzuk/casmi26-molecule-id/main/README.md)
- Metric: MRR@25 after RDKit tautomer canonicalization and InChIKey14 matching; up to 25 SMILES per molecule_id — [community README](https://raw.githubusercontent.com/ibnmarzuk/casmi26-molecule-id/main/README.md)
- Models and candidate databases must be packaged as Kaggle Datasets because inference runs offline — [search summary of community repos](https://raw.githubusercontent.com/ibnmarzuk/casmi26-molecule-id/main/README.md)
- The README states nothing on external-data rules, team size, runtime or GPU limits, submission caps, final-selection mechanics, or whether the hidden test comes from shared extracts/families — same README (explicit silence).

### Inferences
- Standard Kaggle code-competition rules (UNVERIFIED here) usually allow notebooks to use the whole test input at inference, since the scoring rerun receives all test spectra in one file. Transductive reranking across test molecules is therefore normally permitted unless the Rules or hosts prohibit it. Hand-labelling test data and using leaderboard feedback to extract test labels are the typical prohibited areas ("probing" is commonly discouraged or banned; methane probing is the highest-risk item).
- Standard Kaggle practice (UNVERIFIED): external data must be publicly available and reasonably accessible to all; maximum team size and a "two final submissions" selection rule are set per competition. The user's brief says 2 finals; verify.
- Detecting the rerun by hashing spectrum_ids and switching behaviour is a borderline "hardcoding to the visible test" pattern; it is not needed if the pipeline is generic, and it risks disqualification if framed as special-casing. Recommend not relying on it beyond a fail-safe for crashes.

### Gaps
- The exact Rules text (sections on Data Access and Use, External Data, Team Limits, Submission Limits, Probing/Private Sharing, Winner Obligations) was not obtainable. Action: team to open the Rules tab and paste sections 2.x/ "Competition-specific rules" into a note; also read the host's pinned discussion threads.
- No host statement (Healey, Oldacre, inversion) was retrieved on transductive use or probing.

## What does the metabolomics literature say about network-based and propagation methods, and do hidden-test families exist?

### Takeaway
Network-based annotation propagation yields moderate, dataset-dependent gains and mostly family-level (analog) rather than exact-structure identification. For exact-InChIKey14 MRR, propagation helps only when a neighbour's top candidate set contains the query's structure (shared scaffold or biosynthetic family), which is plausible within shared extracts but unproven for this hidden test.

### Cited Findings
- MS2Query (Nat Commun 2023, 14:1752): at its chosen threshold it returned an analogue for 35% of query spectra with average Tanimoto 0.63, versus 0.45 for modified cosine at the same 35% recall; recall across four case studies ranged 15% to 75% — [MS2Query, PMC10060387](https://pmc.ncbi.nlm.nih.gov/articles/PMC10060387)
- MS2Query's principle: a good analogue should have other chemically close library structures that also resemble the query, i.e. it aggregates over several neighbours rather than one — [MS2Query summary](https://pubmed.ncbi.nlm.nih.gov/36658161/)
- Nearest-neighbour suspect library (Nat Commun Dec 2023): annotation propagation over a global network with thresholds precursor mass 20 ppm, cosine >= 0.8, >= 6 matched ions raised average GNPS match rate from 5.5% to 9.3% (1,335 datasets) and 5.7% to 8.9% on 72 later datasets; results are level-3 (family) annotations and no overall accuracy or false-discovery rate was reported — [PMC10733301](https://pmc.ncbi.nlm.nih.gov/articles/PMC10733301)
- SNAP-MS (Nat Commun Jan 2023) annotates MS2 spectral-network subnetworks via formula distributions in microbial natural-product libraries — [search summary](https://pmc.ncbi.nlm.nih.gov/articles/PMC9852437) (title/abstract level only; not read in full)
- The public notebooks' network rule (cosine >= 0.6, >= 6 peaks) is looser on cosine than the 0.8 used for suspect propagation above; from the brief, it was neutral or slightly negative offline and +0.005 on the public LB (one or two molecules).

### Inferences
- Reported literature gains are for annotation rate against reference libraries, not for exact-structure top-1 among generated candidates, so they do not transfer directly to MRR@25.
- Whether hidden molecules form families depends on how the ~400 were sampled; Enveda-180 style data come from many biological extracts, so analog pairs likely exist, but no source confirms this. The right test is empirical: on the validation holdout, measure the fraction of molecules having a neighbour at cosine >= 0.6 whose true Tanimoto to the query is >= 0.6, and the fraction where the query's InChIKey14 appears in the neighbours' top-5 lists. If the latter is under about 3%, the rerank cannot beat noise.
- Safer variants: use the network only to break ties among near-equal candidates (rank 2 to 1 moves), require mutual-neighbour agreement, and cap the weight, mirroring the 0.35 coefficient but selected on a large validation set, not the public LB.

### Gaps
- No published accuracy for propagation specifically to exact InChIKey14 identification was found.
- Did not find evidence on test-set composition (shared extracts) beyond the 400-molecule count.
- GNPS 2016 / Nat Methods 2020 / MolNetEnhancer / NAP / Mass2Motifs numbers were not fetched in this pass.

## Statistical strategy: LB noise, choosing two finals, public-to-private shift

### Takeaway
With about 128 public molecules, per-submission public MRR has a standard error near 0.035 and the expected absolute public-private gap has sd near 0.04, so differences below roughly 0.01 on the public board are noise. Pick finals by large-sample local validation, using the public LB only as a sanity gate.

### Cited Findings
- Public/private splits of a test set produce score variation attributable to small test sets, and models that do better on the public part tend to do worse on private in simulation — [AIcrowd shake-up simulation](https://discourse.aicrowd.com/t/simulating-leaderboard-shakeups-to-give-some-context/5917)
- Fine-tuning purely for public LB performance risks overfitting the public test set — [Kaggle Chronicles, arXiv 2511.06304](https://arxiv.org/pdf/2511.06304)
- Standard advice: trust local CV over the public board; shake-up size varies strongly by competition — [Kaggle shake-up handbook](https://medium.com/global-maksimum-data-information-technologies/kaggle-handbook-tips-tricks-to-survive-a-kaggle-shake-up-23675beed05e), [lecture notes](https://www.lamsade.dauphine.fr/~ebenhamou/Becoming_a_Kaggle_Master/static/slides/lec-3.pdf)
- I found no rigorous source quantifying noise vs test size; the numbers below are my own calculation.

### Inferences (own calculation, assumptions stated)
- Per-molecule reciprocal rank is roughly bimodal (many 1.0, many 0). With mean about 0.49 assume per-molecule sd about 0.40.
- Public n about 128: SE of a single MRR is about 0.40/sqrt(128) = 0.035. Private n about 290: SE about 0.024. Expected sd of (private minus public) for the same model is about 0.40*sqrt(1/128+1/290) = 0.042. Public-private gaps of +-0.04 are normal and unrelated to overfitting.
- Paired difference between two nearly identical pipelines is much tighter: if k molecules change rank with typical magnitude 0.4, sd of public difference is about 0.4*sqrt(k)/128. For k = 8 this is about 0.009; for k = 2 about 0.004. A +0.005 gain (the network trick) is within one sd of zero for any plausible k and is not evidence of a real effect.
- Overfitting risk: tuning 2-3 constants (0.35 weight, 0.6 cosine, 0.25 fusion weight) on public LB selects noise. Each tested variant effectively adds a draw from a noise sd of about 0.005-0.009; best-of-10 selects an expected +1.5 sd (about +0.01) of pure noise, which will not reappear on the private 69%.
- Finals selection: (1) final A = best pipeline by large local validation (CASMI-style holdout, ideally several thousand spectra's molecules, SE under 0.01); (2) final B = a deliberately different but nearly equally good variant (different candidate-source or no-network version) to hedge, not the second-highest LB. Do not choose both finals from the top of the public LB. Weight the public LB at most as a tie-breaker (a combined estimate that weights validation by its precision, i.e. n-weighted, makes the public 128 worth under 5% when validation has thousands).
- Because public rows are part of the private-scored total set only in the sense of the final standing (verify whether final ranking uses private only; in most Kaggle comps it does), the real optimisation target is the 290 private molecules.

### Gaps
- Actual per-molecule score variance on this competition unknown; measure it on the validation holdout and recompute.
- Typical public-to-private rank shift for small-LB science competitions: no quantitative source found.

## Legitimate edge ideas

### Takeaway
Gains most likely to be real and rule-safe come from model-family diversity, calibrated rank-1 selection, and rank-2/3 hedging, all validated on a large holdout; each is worth fractions of a percent individually, so combine and test them in one paired validation framework.

### Cited Findings
- None of these specific ideas was found in cited literature during this pass; MS2Query's design (aggregate evidence over several candidates rather than trusting one) is the nearest cited support — [MS2Query, PMC10060387](https://pmc.ncbi.nlm.nih.gov/articles/PMC10060387)

### Inferences
- MRR arithmetic: rank 1 = 1.0, rank 2 = 0.5, rank 3 = 0.333. Moving a correct answer from 2 to 1 gains 0.5; losing a rank-1 to rank-2 costs 0.5. So a swap is worth doing only if P(candidate B correct) exceeds P(A correct); no hedge gains unless calibrated probabilities exist. Calibrate the final score into P(correct) on the holdout (isotonic regression) and sort by it; this is where leader-safe fusion (0.25 on rank 1, 0.75 on ranks 2-25) is a heuristic for protecting confident leaders.
- Hedging by diversity: where the top two candidates are near-duplicates (same formula, high Tanimoto), the marginal MRR of slot 2 is low; inserting the best candidate of a different formula class at rank 2-3 helps when P(formula wrong) is material. Estimate P(formula class correct) from the holdout; gains are largest on molecules with low rank-1 confidence.
- Ensembling different model families (fingerprint-prediction neural net, fragment-based ranker, forward-spectrum predictor) via rank/score averaging typically gives steady gains because errors are partially independent; validate with paired bootstrap on the holdout.
- Exact-metric dedup with backfill is rule-safe and strictly beneficial: duplicates after tautomer/stereo canonicalization waste slots.
- timsTOF mass-error prior (centre about -1.5 ppm) is a reasonable use of the public test description; keep it as a feature fit on training spectra rather than public-LB tuned.
- Borderline or risky: methane-probe LB probing (extracts test-label information through submissions; likely a rules problem and offers little because the LB covers only about 31%); md5 rerun detection for behaviour switching; hand-curated external libraries that include NIST/METLIN/CSI:FingerID-derived data (banned by the brief's constraint); any use of private sharing outside the team (team merges close 7 Dec).

### Gaps
- No quantitative gain estimates from the literature for these tricks in this competition; must be estimated on the holdout.
