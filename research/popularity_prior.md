# PubChem popularity prior as stage-2 features (honest-holdout CV)

## Sources and build
- NCBI PubChem FTP, `https://ftp.ncbi.nlm.nih.gov/pubchem/Compound/Extras/`: `CID-SID.gz` (1.9 GB; CID, SID, link type), `CID-PMID.gz` (0.3 GB; CID, PMID, type; not CID-sorted, pairs repeat per type so distinct pairs are counted), `CID-Patent.gz` (6.1 GB; CID, publication number), `CID-InChI-Key.gz` (6.9 GB; gives ik14 per CID). md5s are recorded in `pubchem_pop_summary.json`. No NIST/METLIN/SIRIUS data.
- Build code: `scripts/data/build_pubchem_pop.py` (verbatim copy is the notebook `kaggle_pkg/pop_build/casmi26-pubchem-pop.py`). Private Kaggle CPU notebook `homeshwarrao/casmi26-pubchem-pop` (kernel_source casmi26-data-build is declared but the build does not need it; it streams the InChIKey file itself, so no CID column is needed from our pubchem_full table). Runtime 24.7 min. Key list dataset: private `homeshwarrao/casmi26-pop-keys` (holdout top-300 ik14 + answers).
- Output (Kaggle notebook output): `pubchem_pop.parquet`, 669 MB, 69.3M rows of 105.9M PubChem ik14 (filter: n_sid>1 or n_pmid>0 or n_patent>0), sorted by ik14. Columns: n_cid, n_sid, n_pmid, n_patent (SUM over CIDs sharing ik14) and *_max variants. Missing row means in PubChem with sid=1, pmid=0, patent=0. It is over the 500 MB limit so it was NOT kept on the PC; only the exact counts for the holdout keys are local: `kaggle_pkg/out_pop_build/pubchem_pop_keys.parquet` (8.6 MB), plus summary json and log.
- Aggregation: SUM is primary (stereo-isomers are one compound); MAX kept for robustness. In CV they are equivalent (+0.0093 vs +0.0084).

## CV (scripts/baseline/pop_cv.py, 3 LightGBM seeds, 5 folds, paired bootstrap)
Baseline = `frag_analog_fwd`. Class 3 reads 0.0 for all variants (plain ik14 equality), so the weighted delta covers only the 48% of weight that classes 1 and 2 carry; class-3 effect is untested.

| variant (added columns) | weighted delta [95% CI] | class 1 | class 2 |
|---|---|---|---|
| pop1 (`pop`) | +0.0110 [+0.0066,+0.0155] | +0.016 [+0.003,+0.029] | +0.033 [+0.022,+0.045] |
| pop_core (pop_sid, pop_pmid, pop, _rk, _gap, _z) | +0.0093 [+0.0042,+0.0143] | +0.007 [-0.009,+0.023] | +0.037 [+0.025,+0.049] |
| pop_all (+patent, n_cid, all rel.) | +0.0108 [+0.0057,+0.0160] | +0.009 [-0.007,+0.025] | +0.041 [+0.028,+0.053] |
| pop_pat | +0.0084 [+0.0033,+0.0133] | +0.004 | +0.037 |

Per source (pop1 / pop_all): e180 +0.012 [+0.002,+0.021] / +0.020 [+0.009,+0.030]; np_ex +0.062 [+0.041,+0.086] / +0.067; public +0.012 [+0.004,+0.021] / +0.008 [0.000,+0.018]. Per class x source (pop1): 2/e180 +0.015, 2/np_ex +0.147, 2/public +0.031 (all CIs above 0); 1/public +0.015 [-0.002,+0.031]; 1/np_ex +0.021. Molecules changed 212-241, about 2:1 improved to worsened. Patent counts add nothing. The single scalar `pop` is as good as the full set (the extra columns give no gain beyond noise).

Feature importance (pop_core): popularity columns hold 5.4% of gain (pop 0.017, pop_z 0.011, pop_gap 0.009, pop_rk 0.007); ms_gap 0.40 and ms_z 0.18 dominate.

## Answers vs decoys (top-300 non-answers)
Decoys: median sid 2, pmid 0, patent 0, only 4-10% have a PMID. Answers (median sid / pmid / patent; answer's percentile within its own molecule):
- np_ex (all classes): 500 / 890 / 13,400, 99% have PMIDs, answer is the most popular candidate in 69% of molecules. Extremely strong signal.
- public: 23 / 1 / 0.5; 50% have PMIDs; class 1 median pctile 0.99, class 3 0.96, class 2 0.88 (class-2 public answers are only 71% in PubChem).
- e180: 3 / 0 / 0, only 3% have PMIDs; percentile 0.55-0.63, most popular in 0-0.3% of molecules. Essentially uninformative beyond "in PubChem at all" (97% are).

## Recommendation
Adopt as features (not as a post-hoc score boost): minimum set `pop_sid`, `pop_pmid`, `pop = ln(1+n_sid)+ln(1+n_pmid)` plus `pop_rk`, `pop_gap`, `pop_z` within the top-300 (log1p of SUM columns); pop alone gives the largest point estimate and is the safest. Patents and n_cid: skip.

## Risks
1. The holdout answers of np_ex and public are known compounds, so measured gains (np_ex +0.06) are optimistic for the hidden test, which has many obscure class-3 molecules. The e180 gain (+0.012 to +0.02) is more modest and comes from the answer being slightly better documented than isomer decoys, not from PMIDs.
2. Class 3 (52% of the score) is untested here; public notebooks warn that popularity is a trap for novel compounds. The ranker only learned on molecules whose answer is in the candidate list, so keep popularity as features within stage 2 and verify on the real holdout metric with the class-3 tolerance rule before shipping.
3. Counts are a PubChem snapshot (Nov 2026) and grow with time; fine for the competition but not stationary.
4. The 4-fold-free table is a 5-fold CV on 1750 molecules; CIs are bootstrap over molecules, seeds only partly averaged.
