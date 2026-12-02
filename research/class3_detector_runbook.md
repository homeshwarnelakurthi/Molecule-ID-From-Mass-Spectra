# Class-3 detector (gen_tier3): fit and use

Code: `scripts/baseline/gen_tier3.py` (copied to `kaggle_pkg/artifacts/code/`, together with the changed `run_pipeline.py` and `stage2.py`).
Study: `research/class3_next.md` (adaptive insertion, holdout gain over the v12 SAFE rule: strict +0.0047, medium +0.0111, lenient +0.0179).
Date 2026-11-14. Nothing is pushed to Kaggle; no kernel or dataset was versioned.

## What changed in the pipeline

| file | change |
|---|---|
| `scripts/baseline/gen_tier3.py` (new) | `generate` (= gen_tier2.generate + per-molecule mass / n_spectra / analog-hit stats in `Gen.attrs['mol']`), `insert` (SAFE rule for everyone, adaptive rule for molecules with p >= t), `fit`, `build_features`, `detect`, CLI `fit` |
| `scripts/baseline/run_pipeline.py` | `--gen-tier-module gen_tier3` and `--class3-model <file>` (path, or name under `data/work/<tag>/`). gen_tier / gen_tier2 behaviour unchanged |
| `scripts/baseline/stage2.py` | one line in `predict`: `stage2.LAST_TABLE = T` (the top-K stage-2 feature table, read by gen_tier3 as the detector's evidence). No behaviour change |

At test time gen_tier3 needs: the first-stage table `F` (columns `molecule_id, ik14, model_score, lib_max, fp_ll, fp_cos, in_train, in_pubchem, in_coconut, in_lotus`),
the final stage-2 sort key, the generated list from `gen_tier3.generate`, and `stage2.LAST_TABLE` with the forward-model (`fwd_cos_max`, `gl_cos_max`) and `pop` columns.
If any of that is missing, or the detector file / its `.json` sidecar is missing, or anything raises, it prints
`WARNING: class-3 detector failed -> gen_tier2 SAFE result is used` and returns exactly the gen_tier2 output (verified identical on a 40-molecule subset for
`detector=None`, a missing file and `evidence=None`). So a broken detector can only cost the gain, never the v12 behaviour.
A feature-set mismatch (detector trained with other columns) also falls back. A firing share differing from the training share by more than 0.20 switches to a rank rule
with the training share (guard against a shifted feature distribution).

Kernel flags for the run (not applied to any kernel yet): `--gen-tier --gen-tier-module gen_tier3 --gen-model <fpnet.pt> --class3-model <class3_detector.txt>`
(the kernel's `find('class3_detector.txt')` path works; the sidecar `class3_detector.txt.json` must sit next to it, so add both to the artifacts dataset).
GEN_MODEL generation, stage 2 (FWD + POP) and the detector all run in one process; the detector adds about 20 s CPU on 400 molecules.

## Fit entry point

```
python -I scripts/baseline/gen_tier3.py fit \
  --feats  feats_holdout_pc_fp_oof.parquet \
  --gen    gen_agg.parquet \
  --s2feats stage2_feats_top300.parquet \
  --fwd    fwd_holdout_top150.parquet fwd_gl_holdout_top150.parquet \
  --pop    pubchem_pop.parquet \
  --final  <final OOF DB ranking> \
  --hits   analog_hits_all.parquet \
  --sol    solution_meta.csv \
  --out    class3_detector.txt
```

In a kernel: `import gen_tier3; gen_tier3.fit(F, Gen, EV, RANK, MOL, sol, out)` with the DataFrames described below. It runs in about 25 s on CPU (1,750 molecules; feature building is the cost) and writes
`class3_detector.txt` (LightGBM text model) and `class3_detector.txt.json` (threshold `t`, `K = 2`, `G = 5`, feature list, OOF AUC, firing share by class).

### Tables and columns it needs (holdout, 1,750 molecules)

| input | source | columns used |
|---|---|---|
| `--feats` first-stage OOF table (3-seed eval kernel: `feats_holdout_pc_fp_oof.parquet`) | holdout eval kernel | `molecule_id, ik14, model_score, lib_max, fp_ll, fp_cos, in_train, in_pubchem, in_coconut, in_lotus` |
| `--gen` generated lists with a `variant` column (`gen_agg.parquet`) | `scripts/class3/gate2_prep.py` (needs `kaggle_pkg_analog/out_v2/gen_all.parquet`, produced by the class-3 generation run on the holdout; class 3 rows in variants strict / medium / lenient, class 1/2 rows as `all`) | `molecule_id, variant, ik14, smiles, gen_score, fp_ll, n_seed, n_lib, lib_s, steps` (`gz` is recomputed) |
| `--s2feats` stage-2 feature cache | holdout eval kernel (`stage2_feats_top300.parquet`) | `molecule_id, ik14, frag_ei, frag_score, frag_top10, an_tc_w, an_tc_max, an_top_mcos` |
| `--fwd` forward-model files (ICEBERG then GLACIER) | `casmi26-fwd-holdout` / `-150` kernel | `molecule_id, ik14, fwd_cos_max` (ICEBERG) and `fwd_gl_cos_max` (GLACIER); the stage-2 `add_fwd` merge also needs `fwd_cos_z, fwd_cos_mean, fwd_n_cov` etc. |
| `--pop` popularity table | `casmi26-pubchem-pop` (`pubchem_pop.parquet` or `pubchem_pop_keys.parquet`) | `ik14, n_sid, n_pmid` |
| `--final` final OOF DB ranking | OOF of the stage-2 variant that will ship (`frag_analog_fwd_pop`), e.g. `oof_stage2_fwd.parquet` | `molecule_id, ik14` and `r` (1 = best) or `final_score` |
| `--hits` analog hits of the holdout | `python scripts/class3/analog.py search` output (`analog_hits_all.parquet`) | `molecule_id, mcos, mod` |
| `--sol` `solution_meta.csv` | holdout dataset | `molecule_id, sim_class, fold, mass, n_spectra` |

Class 3 molecules are trained on the `medium` generation variant (oracle-filtered near neighbours, mimics a truly novel answer), class 1/2 molecules on the unfiltered
variant `all`, exactly as in the study. The class-3 `gen_agg` is the only input the 3-seed eval kernel does not already produce: it comes from the (CPU, local) generation run
of `scripts/class3/gate2_prep.py`; it does not depend on the fingerprint ensemble (generation scores use the type-1 `fpnet.pt`), so the existing file is valid for v13.
The DB ranking, first-stage table, stage-2 features and forward-model files DO change with the 3 seeds / fwd top-150 and must be the v13 ones, so the detector is refitted on them.

### Threshold choice

`t` is set so the same share of holdout molecules fires as in the study (40 %, = p >= 0.5123 there): `t = quantile(OOF p, 0.60)`. On the study tables this gives 0.5071 (the study's
0.5123 on its own OOF). K = 2 and G = 5 are the study's choices (stable across the 5 CV folds). To re-pick t, K, G under a class-1/2 tolerance on the refitted detector, re-run
`scripts/class3/next_policy.py --ext` on the v13 tables (5 min CPU) and pass `t=` to `fit`.

## Smoke test of the production code (`scripts/class3/prod_check.py`, 2.5 min CPU; log `data/holdout_lenient/gate2/prod_check.log`)

Run on the existing holdout tables (2-seed pf2 stage 2, fwd top-60, pop), production feature code and fit:

| check | study | production code |
|---|---|---|
| detector OOF AUC class 3 vs rest / vs class 2 | 0.829 / 0.797 | **0.829 / 0.797** |
| firing share by class at the chosen t (class 1 / 2 / 3) | 0.10 / 0.31 / 0.76 (t = 0.5123) | 0.100 / 0.312 / 0.749 (t = 0.5071) |
| adaptive, in sample: d class 1 / d class 2 | -0.0017 / -0.0019 | -0.0020 / -0.0020 |
| adaptive weighted gain over no generation, strict / medium / lenient | medium +0.0228 | +0.0102 / **+0.0226** / +0.0383 |
| adaptive minus SAFE, paired 95 % CI, strict / medium / lenient | +0.0047 / +0.0111 / +0.0179 | +0.0046 [+0.0021, +0.0074] / +0.0117 [+0.0082, +0.0155] / +0.0184 [+0.0143, +0.0229] |
| SAFE reference | +0.0056 / +0.0109 / +0.0199 | +0.0056 / +0.0109 / +0.0199 |

End-to-end `gen_tier3.insert` on production-format inputs (F, score, Gen, evidence): DB rank 1 and 2 unchanged for all 1,750 molecules in all three variants,
no duplicate InChIKey14 in any list, 25 per list. Class 1 delta -0.0013, class 2 -0.0019 (gen_tier2 SAFE: -0.0003 / -0.0004). Its weighted gains (strict +0.0119, medium +0.0251,
lenient +0.0416) are slightly above the simulation because `insert` applies the final model fitted on all 1,750 molecules to the same molecules (in-sample p): treat the
OOF simulation numbers above as the honest ones; the end-to-end run is a functional check (97 % of the units have identical reciprocal rank as the simulation).
`gen_tier3.generate` returns exactly the rows of `gen_tier2.generate` (checked on 4 molecules); its extra analog statistic `m_hitmax` matches the study, `m_nmod` differs by a
few counts on some molecules (library tag `holdout2` here vs `holdout_lenient` in the study); it is a low-importance feature.

## Not verified here

* No Kaggle run: the detector has not been run inside the kernel with the real test tables (the log lines to expect are
  `[gen_tier3] detector: p >= ... for N/400 molecules; top-5 generated inserted after DB rank 2, M rows` and no `WARNING`).
* The refit on the 3-seed / fwd-150 tables does not exist yet (needs the s3 eval kernel output); the shipped file must come from that fit.
* A firing share on the test set far from 40 % would trigger the rank-rule guard; the share is printed in the log (`detector: p >= t for N/400`).
