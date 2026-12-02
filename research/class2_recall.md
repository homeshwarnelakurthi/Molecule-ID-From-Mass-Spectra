# Class-2 recall gap: cause attribution and fix test (holdout, 1,750 molecules, PeakFormer x2)

## Cause attribution (kernel casmi26-recall-diag; all 75 missed class-1/2 answers, each assigned to one cause)
Control: 80 found class-2 molecules (55 via the PubChem tier, rank by fp log-likelihood median 1, p99 2,330, max 2,674; 25 via train/COCONUT/LOTUS).

| cause | c2 e180 (22 missed) | c2 public (45) | c1 public (8) |
|---|---:|---:|---:|
| A1 answer not in the pubchem_full table (by ik14; no RDKit-key alias either) | 16 | 42 | 0 |
| C true mass 5-20 ppm from the query M (wide-error spectra) | 0 | 2 | 8 |
| E in the +-5 ppm window but fp rank > 4,000 (ranks 4,241-8,471; window 9.8k-28k) | 6 | 1 | 0 |
| D window >40,000 truncated / B flagged multi-isotopic / adduct error | 0 | 0 | 0 |

So about 77% of misses (58/75) are not recoverable by any window or cap setting: the structure is simply not in our PubChem table (class-2 public 28%, e180 2.7%). Mass error explains 10 (all non-timsTOF, mostly ToF/qtof public data; class-1 misses fail at the 10 ppm train-tier window). Only 7 (about 9%) are fp-prefilter cuts.
Adduct handling is not a cause. Missed answers have median |ppm| below 1 and no wrong-adduct signature.

## Fixes tested (full holdout-eval pipeline, Kaggle CPU, private; paired vs out_holdout_eval_pf2)
- A: MAX_PUBCHEM 4000 -> 8000 (kernel homeshwarrao/casmi26-holdout-eval-recall-a, out_recall_a)
- B: PPM 5 -> 10 (kernel homeshwarrao/casmi26-holdout-eval-recall-b, out_recall_b)
Only those parameters differ from the pf2 notebook.

| | recall c2 | first-stage wMRR | stage-2 frag_analog wMRR (delta, 95% CI) | cands/mol mean (p90) | runtime |
|---|---:|---:|---:|---:|---:|
| baseline | 0.921 | 0.3573 | 0.3917 | 2,797 (4,223) | 151 min |
| A (8000) | 0.928 | 0.3553 (-0.0020, CI -0.0072..+0.0032) | 0.3928 (+0.0011, -0.0042..+0.0062) | 4,158 (8,172) | 148 min |
| B (10 ppm) | 0.920 | 0.3554 (-0.0019, -0.0078..+0.0036) | 0.3903 (-0.0013, -0.0071..+0.0043) | 3,190 (4,237; max 12k) | 153 min |

Recall by source (A): c2 e180 0.963->0.972, c2 public 0.700->0.707; B changed nothing on c2 (wider window adds candidates but the 4,000 cap still cuts them) and lost 0.3 pp on class 1. Both are neutral on MRR: the extra recall is below the paired noise and more candidates slightly hurt class 1 (first stage -0.009 for A, -0.015 for B). Runtime is not affected (stage 2 truncates to the top 300), so 400 test molecules are far inside the 9 h limit either way. No fix gives a detectable gain.

## Real-test relevance
Holdout timsTOF molecules (767 class 1/2) have |ppm| <= 5 for 99.9% (max 5.7) and median +0.5 ppm; other QTOF/TOF public molecules (450) have 90% within 5 ppm, 97.6% within 10 ppm, max 18 ppm. All 10 mass-error misses are non-timsTOF, so a ppm change cannot matter on the real timsTOF test. The e180 misses (the realistic class 2) are 16 table gaps and 6 prefilter cuts out of 600 (3.7%); an e180-like test class 2 therefore has at most about +1 pp recall available, and the public-source 30% gap is largely a holdout artifact (PubChem gaps for public-library structures plus non-timsTOF mass error).

## Recommendation
Keep the submission parameters unchanged (--ppm 5, --max-pubchem 4000, --max-window 40000). If a free option is wanted for class 2, --max-pubchem 6000 would recover about 5 of the 6 e180 prefilter misses, but the paired result is not significantly positive, so it is optional. The remaining ceiling is PubChem coverage (about 2.7% of e180 answers absent). A newer or complementary structure source would add more than any window setting.

## Files
Local scripts and tables are in scripts/recall_diag (local_diag.py, local_pubchem_check.py, make_diag_notebook.py, compare_runs.py, cmp_a.txt, cmp_b.txt). Kernels and notebooks are in kaggle_pkg/recall_diag, holdout_eval_recall_a and holdout_eval_recall_b. Downloaded outputs are in kaggle_pkg/out_recall_diag, out_recall_a and out_recall_b.
