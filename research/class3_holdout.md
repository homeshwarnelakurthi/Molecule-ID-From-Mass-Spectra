# Class-3 holdout variants: strict, medium, lenient

Date 2026-11-09.
- Builder: `scripts/class3/build_lenient_holdout.py`, which writes `data/holdout_lenient/`.
- Library: `data/work/holdout_lenient/` is built by `build_library.py --exclude data/holdout_lenient/train_exclude_rows_lenient.npy`.
- `data/holdout/*` is not modified.

## Why

The strict holdout (`data/holdout/`, validation_design.md §3) removes two things for every class-3 answer:
- the answer itself;
- every train structure with Morgan-2/2048 Tanimoto ≥ 0.7 to the answer.

Both go from the reference library (spectra) and from the candidate pool (all tiers, through `candidate_exclude.csv` and the oracle Tc filter).

This is a stress test, not the real setting. Real class-3 test molecules are novel structures that are not in PubChem. Novel NPs usually do have close relatives in libraries and databases, such as a glycoside of a known aglycone or a methylated or hydroxylated congener.

In our holdout, before removal:
- 62% of class-3 answers have a train-tier neighbour with Tc ≥ 0.7;
- 35% have one with Tc ≥ 0.85;
- 23% have one with Tc ≥ 0.95.

Strict therefore deletes exactly the evidence that analog methods use. It caps any analog or generative approach near zero by construction.

## Definitions

| variant | removed from library and candidate pool (per class-3 molecule) | library used |
|---|---|---|
| **strict** | answer and every structure with Tc ≥ 0.70 to it | `data/work/holdout2` (global removal), or `holdout_lenient` plus a per-molecule oracle filter on hits with Tc ≥ 0.70 |
| **medium** | answer and every structure with Tc ≥ 0.85 to it | `holdout_lenient` plus a per-molecule oracle filter on hits with Tc ≥ 0.85 |
| **lenient** | answer only: its exact ik14 (it has no spectra in the library). Analogs with Tc < 1, and Tc = 1 structures with a different ik14, are kept | `holdout_lenient` |

The answer is still excluded under every variant: a generated candidate counts only if the generator creates it from other structures.

Classes 1 and 2 are unchanged in all three variants:
- class-2/3 answers are fully excluded from the library;
- class-1 answers lose their same-family spectra.

The lenient library only adds back the spectra of class-3 *neighbours*: 95,257 train rows, which is 77,869 spectra after QC (2,223,083 vs 2,145,214).

## Files (`data/holdout_lenient/`)

| file | content |
|---|---|
| `train_exclude_rows_lenient.npy` | strict `train_exclude_rows` minus the rows of neighbour-only structures (58,238 rows instead of 153,495) |
| `neighbours.csv` | `molecule_id, ik14, tanimoto, is_answer`: train-tier Tc ≥ 0.7 neighbours (copied from strict `candidate_exclude.csv`) |
| `candidate_exclude_{lenient,medium,strict}.csv` | per-molecule train-tier exclusions. Lenient lists 533 rows (the answers), medium 30,888 and strict 86,900 |
| `variants.json` | thresholds |
| `sample_c3.txt`, `sample_c2.txt`, `sample_c12.txt` | evaluation samples (seed 0): 300 class-3 (169 public, 83 e180, 48 np_ex), 300 class-2, plus 150 class-1 + 300 class-2 |
| `analog_hits_all.parquet` | modified-cosine analog search for all 1,750 holdout molecules against the lenient library (top 150 structures per molecule) |

**External tiers (COCONUT, LOTUS, PubChem, seed pools).** Apply the same per-molecule oracle filter:
- drop candidates whose ik14 equals the answer's (lenient);
- drop candidates with Tc ≥ 0.85 (medium) or Tc ≥ 0.70 (strict) to the answer.

The filter uses only the answer fingerprint, and only to remove items. It never adds anything.

**Caveat on the FP model.** `fpnet_e3.pt` was trained on train minus the *strict* exclusions, so the neighbour spectra were not seen in training. Lenient and medium numbers are therefore slightly pessimistic for anything that uses the FP model. Retraining is not needed for the comparison.

## How to report

- **Always report all three class-3 numbers:** strict / medium / lenient, for example "class 3: 0.00 / 0.08 / 0.17".
- **Use medium as the headline** for class-3 decisions. Strict is a floor, a worst case where no analogs exist. Lenient is an optimistic ceiling: the closest analog can be a Tc 0.95 congener differing by one OH.
- **The real test probably sits between medium and lenient.** CASMI-style "novel" molecules are typically new congeners of known scaffolds.
- **Class-weighted totals:** report the 0.28/0.20/0.52 weighted score with the class-3 term computed under each variant, giving three totals.
- **Count both sides of every class-3 gain.** A gain must not be bought with class-1/2 losses. Any change that adds generated candidates must also be scored on classes 1 and 2: they are displaced by the generated candidates, and their candidate pools do not change between variants.
- **Lockbox:** the `split` column from the holdout still applies. Tune on `dev` and touch `lockbox` only at milestones.
