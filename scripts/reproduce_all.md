# Reproduce everything: raw data to holdout scores and Kaggle submission

These are the exact ordered commands that produced the current artefacts (`kaggle_pkg/artifacts/fpnet.pt`,
`ranker.txt`, `train_exclude_rows.npy`) and the holdout numbers in `scripts/baseline/README.md`. They were
reconstructed from the logs in `data/work/holdout/` (`fp_train.log`, `chain.log`) and the file timestamps of
2026-11-09. Each step is deterministic on CPU apart from the caveats listed at the end.

Run every command from the project root with the pinned environment:

```bash
python -m venv .venv && .venv/Scripts/pip install -r requirements.txt   # Python 3.12.7 locally; Kaggle is 3.13
PY=".venv/Scripts/python.exe -I"                                         # -I: isolated mode, as everywhere in the repo
```

## 0. Inputs (nothing here is produced by us)

| file | source | licence |
|---|---|---|
| `data/train.parquet`, `data/test.parquet`, `data/sample_submission.csv` | `kaggle competitions download -c enveda-CASMI26-molecule-id-mass-spectra` | competition rules (train treated as open by the hosts, #745841) |
| `data/external/coconut/coconut_pure_shard_01.parquet`, `data/external/pubchem/pubchem_pure_shard_0[1-8].parquet` | `kaggle datasets download rishavae/casmi-2026-candidate-database` (files dated 2026-10-30), **or** rebuild with step 0b | CC0 as labelled; upstream COCONUT/LOTUS Zenodo records are CC BY 4.0, PubChem is public domain |
| `data/external/lotus/candidates_lotus.parquet` | `kaggle datasets download qwertykeypadapple/casmi26-lotus-candidates` (dated 2026-11-01), **or** rebuild with step 0b | CC0 as labelled (Zenodo record 19360665 is CC BY 4.0) |
| RDKit 2026.3.3 wheel (Kaggle only) | Kaggle dataset `metric/rdkit-2026-3-3-wheel`; byte sizes match the official PyPI wheels | BSD-3-Clause |

### 0b. Rebuild the candidate tables from the upstream sources (removes the dependency on the two Kaggle datasets)

```bash
$PY scripts/data/build_candidate_dbs.py download --what coconut lotus      # ~180 MB, writes data/raw/manifest.json
$PY scripts/data/build_candidate_dbs.py coconut                            # -> data/external_rebuilt/coconut/
$PY scripts/data/build_candidate_dbs.py lotus                              # -> data/external_rebuilt/lotus/
$PY scripts/data/build_candidate_dbs.py download --what pubchem            # ~10 GB incl. CID-Patent
$PY scripts/data/build_candidate_dbs.py pubchem --coconut data/external_rebuilt/coconut/coconut_pure_shard_01.parquet \
        --pubchem-select pmid_or_patent                                    # selection rule: see the script docstring
$PY scripts/data/build_candidate_dbs.py compare --new data/external_rebuilt --ref data/external
# to adopt: copy data/external_rebuilt/{coconut,pubchem,lotus}/*.parquet over data/external/... and redo steps 2-9
```

## 1. Validation holdout (seed 2026)

```bash
$PY scripts/validation/build_holdout.py            # -> data/holdout/ (test.parquet, solution*.csv, train_exclude_rows.npy, ...)
```

## 2. Holdout-safe library and candidate pool (tag `holdout`)

```bash
$PY scripts/baseline/build_library.py --tag holdout --exclude data/holdout/train_exclude_rows.npy --workers 4
$PY scripts/baseline/build_candidates.py --tag holdout --workers 8
$PY scripts/baseline/build_pubchem_ext.py           # -> data/work/pubchem_ext.parquet (shared by all tags)
```

## 3. Spectrum to fingerprint model (fpnet.pt shipped today)

```bash
$PY scripts/baseline/fp_model.py train --tag holdout --epochs 4 --threads 10 --seed 0   # ~66 min CPU; log = fp_train.log
cp data/work/holdout/fpnet.pt data/work/holdout/fpnet_e3.pt    # manual rename: fp_model.py overwrites fpnet.pt after every
                                                               # epoch; the shipped file is the final (epoch index 3) state
# (fpnet_e0.pt was a manual copy taken after epoch 0; it is not shipped)
```

Optional GPU model (not shipped yet), on Kaggle via `kaggle_pkg/train_gpu/train-fpnet2.py`:

```bash
$PY scripts/baseline/fp_model2.py train --tag holdout --epochs 1 --limit 51200 --out /tmp/dry   # timing dry run (100 steps)
$PY scripts/baseline/fp_model2.py train --tag holdout --epochs 30 --max-hours 7.3 --out <dir>   # full run
```

## 4. Holdout features, out-of-fold ranker and scores

```bash
$PY scripts/baseline/features.py --tag holdout --holdout                     # -> feats_holdout.parquet (name 'holdout')
$PY scripts/baseline/rank.py --tag holdout --feats feats_holdout.parquet --rule lib --diag --out subs/holdout_v0_lib.csv
$PY scripts/baseline/fp_features.py --tag holdout --feats feats_holdout.parquet --holdout --pubchem \
        --model fpnet_e3.pt --suffix _e3                                    # -> feats_holdout_pc_fp_e3.parquet (~13 min)
$PY scripts/baseline/ranker.py cv --tag holdout --feats feats_holdout_pc_fp_e3.parquet   # -> ..._e3_oof.parquet
$PY scripts/baseline/rank.py --tag holdout --feats feats_holdout_pc_fp_e3_oof.parquet --rule model --diag \
        --out subs/holdout_v1_ranker.csv
$PY scripts/validation/score.py subs/holdout_v1_ranker.csv --baseline subs/holdout_v0_lib.csv   # official-metric score
```

Expected (2026-11-09 run): weighted MRR 0.2958 (95 % CI 0.282-0.309), class 1 0.790, class 2 0.295, class 3 0.030.

## 5. Final ranker (ranker.txt shipped today)

The ranker is fitted on **all** holdout pseudo-molecules (labels from `data/holdout/solution_meta.csv`, which is
built only from `train.parquet`). This is a scripted, reproducible step, not a manual one:

```bash
$PY scripts/baseline/ranker.py fit --tag holdout --feats feats_holdout_pc_fp_e3.parquet --model-out ranker_e3.txt
```

## 6. Package for Kaggle

```bash
cp data/work/holdout/fpnet_e3.pt     kaggle_pkg/artifacts/fpnet.pt
cp data/work/holdout/ranker_e3.txt   kaggle_pkg/artifacts/ranker.txt
cp data/holdout/train_exclude_rows.npy kaggle_pkg/artifacts/
cp scripts/baseline/*.py scripts/baseline/README.md kaggle_pkg/artifacts/code/
md5sum kaggle_pkg/artifacts/{fpnet.pt,ranker.txt}   # 2026-11-09: 4b3414ac... / fbba7c80...
kaggle datasets version -p kaggle_pkg/artifacts -m "<message>" --dir-mode zip            # (user action)
# candidate DBs: kaggle_pkg/candidate_dbs/ = byte copies of data/external/{coconut,pubchem,lotus}
```

## 7. Submission notebook (Kaggle, CPU, internet off; `kaggle_pkg/kernel/casmi26-baseline.py`)

The notebook rebuilds every non-learned intermediate from scratch on the full training data, then runs inference:

```bash
build_library.py --tag full                         # all train rows (no exclusion) -> reference library
build_candidates.py --tag full
build_pubchem_ext.py
run_pipeline.py --tag full --queries data/test.parquet --ranker-tag full --out submission.csv
#   = features.py (name test) -> fp_features.py --pubchem (fpnet.pt) -> ranker.predict (ranker.txt) -> top-25
```

Measured on Kaggle (v4 log): library 97 s, candidates 110 s, PubChem tier 163 s, features + ranking 190 s for 400
molecules; 566 s total.

## Known sources of run-to-run differences

- `fp_model.py` on CPU with 10 threads: float reductions are not bit-identical across thread counts / machines.
- `fp_model2.py` on GPU: fp16 autocast and CUDA kernels are not deterministic (forum #748029: 0.437 vs 0.440).
- LightGBM: `num_threads` defaults to all cores and the row-wise/col-wise histogram choice is made by timing; both can
  change the last digits of the model. Seeds are pinned (LightGBM defaults, now explicit in `ranker.py`).
- `ProcessPoolExecutor.map` returns results in input order, so the multi-process builders are order-deterministic.
- Upstream databases change (COCONUT monthly, PubChem weekly); the manifest records URL, md5 and download date.
- Kaggle image: Python 3.13 and its own torch / LightGBM / pandas versions, not `requirements.txt`.

## 8. Addendum 2026-11-14: steps added for v10 to v13

```bash
# 8a. More fingerprint-model seeds (same config; run on Kaggle T4, ~7 h each, private kernels)
#     kaggle_pkg/train_gpu_s1/train-fpnet2.py   --seed 1  -> fpnet2_s1.pt  (done)
#     kaggle_pkg/train_gpu_s2/train-fpnet2.py   --seed 2  -> fpnet2_s2.pt  (IN PROGRESS, kernel homeshwarrao/casmi26-train-fpnet2-s2)
# 8b. Popularity table
python -I scripts/data/build_pubchem_pop.py          # Kaggle kernel casmi26-pubchem-pop -> pubchem_pop.parquet
# 8c. Forward-model features for the holdout (Kaggle GPU) and the stage-2 fit
#     kaggle_pkg/fwd_holdout/casmi26-fwd-holdout.py            (TOPK 60, done)
#     kaggle_pkg/fwd_holdout_150/casmi26-fwd-holdout-150.py    (TOPK 150, IN PROGRESS)
python -I scripts/baseline/stage2.py ...             # variants frag_analog_fwd, frag_analog_fwd_pop (see its --help)
# 8d. Submission notebook switches (kaggle_pkg/kernel/casmi26-baseline.py)
#     FWD=True FWD_TOPK=60 (v13 plan: 150), POP=True, GEN_TIER=True with --gen-tier-module gen_tier2, EXT_LIB=False
#     MODEL_FILE='fpnet2.pt,fpnet2_s1.pt' (v13 plan: add fpnet2_s2.pt, re-fit ranker_pf2 / stage-2 on 3-seed features)
```
