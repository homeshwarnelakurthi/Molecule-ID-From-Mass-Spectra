# Kaggle compute setup (all heavy compute on Kaggle)

The local PC only writes code, light checks (`.venv/Scripts/python -I`) and pushes notebooks / datasets with the
Kaggle CLI (`export PYTHONIOENCODING=utf-8`, user `homeshwarrao`). Everything that builds data, trains or
evaluates runs in private Kaggle notebooks.

## What runs where

| notebook (private) | local folder | hardware | internet | job |
|---|---|---|---|---|
| `homeshwarrao/casmi26-data-build` | `kaggle_pkg/data_build/` | CPU | ON | rebuild COCONUT / LOTUS / full PubChem candidate tables from upstream |
| `homeshwarrao/casmi26-holdout-eval` | `kaggle_pkg/holdout_eval/` | CPU | OFF | full holdout pipeline + official-metric score + ranker fit |
| `homeshwarrao/casmi26-baseline-v1` | `kaggle_pkg/kernel/` | CPU | OFF | submission notebook (prepared for rebuilt tables, NOT pushed yet) |
| `homeshwarrao/casmi26-train-fpnet2` | `kaggle_pkg/train_gpu/` | GPU T4 | OFF | PeakFormer (fp_model2) training (separate workstream) |

## Datasets

| dataset (private) | local folder | contents |
|---|---|---|
| `homeshwarrao/casmi26-baseline-artifacts` | `kaggle_pkg/artifacts/` | `code/*.py` (scripts/baseline/* + `build_candidate_dbs.py`, `score.py`, `casmi_metric.py`), `fpnet.pt` (type-1 model, = local `data/work/holdout/fpnet_e3.pt`, holdout rows excluded), `ranker.txt` (fitted on the legacy ext-tier features), `train_exclude_rows.npy` |
| `homeshwarrao/casmi26-holdout` (CC0) | `kaggle_pkg/holdout/` (copy of `data/holdout/`) | `test.parquet`, `solution.csv`, `solution_meta.csv`, `candidate_exclude.csv`, `holdout_structures.csv`, `train_exclude_rows.npy`, `query_map.parquet`, `exclude_ik14_full.txt`, `summary.json` |
| `metric/rdkit-2026-3-3-wheel` | - | pinned RDKit wheel (same version as the metric) |

Code changes reach Kaggle only through the artifacts dataset:
copy changed files into `kaggle_pkg/artifacts/code/`, then from inside `kaggle_pkg/artifacts`
`kaggle datasets version -p . -m "<msg>" --dir-mode zip`, and wait until `kaggle datasets files
homeshwarrao/casmi26-baseline-artifacts` lists the new sizes (status `ready`) before pushing a notebook.

## 1. Data build — `homeshwarrao/casmi26-data-build`

Inputs: artifacts dataset (`code/build_candidate_dbs.py`), competition data (`train.parquet`, only for the
`in_train` flag), RDKit wheel. Internet ON (allowed: not a submission notebook).

Runs `build_candidate_dbs.py coconut_full`, `lotus_full`, `pubchem_full --work <scratch>/pcf_work --prune`:
- raw downloads (COCONUT 2026-11 CSV dump, LOTUS Zenodo 19360665, NCBI `CID-SMILES.gz` 1.5 GB, `CID-Mass.gz` 1.4 GB,
  `CID-InChI-Key.gz` 7.4 GB) and PubChem intermediates go to the scratch disk (`/kaggle/temp` or `/tmp`), never to
  the output; `--prune` deletes the raw PubChem files after stage 1 and each intermediate partition once consumed.
- Output (`/kaggle/working`): `external_rebuilt/coconut/coconut.parquet`, `external_rebuilt/lotus/lotus.parquet`,
  `external_rebuilt/pubchem_full/{index.json, part_000..099.parquet, build_stats.json}`, `manifest.json`
  (URLs, md5, download dates), `build_summary.json` (rows, sizes, per-step seconds).
- Size: the full PubChem table is ~3.2 GB (104 M rows, 100-1600 Da; multi-component / isotopic / charged records are
  *flagged*, not removed, and `PubChemFull` drops multi/isotopic at read time), so the output (~3.3 GB) is far below
  the 20 GB `/kaggle/working` limit and no build-time filtering was needed.
- Resumable: a table already present in `/kaggle/working` is skipped; if a previous version's output is attached as
  an input (add `homeshwarrao/casmi26-data-build` to `kernel_sources` before re-pushing), finished tables are copied
  instead of rebuilt; inside a run `pubchem_full` keeps stage done-markers. A heartbeat logs disk use every 10 min.
- Consumers attach it with `"kernel_sources": ["homeshwarrao/casmi26-data-build"]` and locate it with
  `glob('/kaggle/input/**/external_rebuilt/pubchem_full/index.json')`, then symlink `external_rebuilt` into
  `$CASMI_ROOT/data/`.

Runtime / size of the first run: see "Run log" below.

## 2. Holdout eval — `homeshwarrao/casmi26-holdout-eval`

Inputs: competition data, artifacts, `casmi26-holdout`, RDKit wheel, kernel source `casmi26-data-build`.
Top-level parameters: `MODEL_FILE` / `MODEL_TYPE` (`fpnet.pt`/1, or `fpnet2.pt`/2 — then also attach the kernel or
dataset that holds `fpnet2.pt`; the file is found by name anywhere under `/kaggle/input`), `MAX_PUBCHEM` (4000),
`PPM` (5), `PREFILTER` (`fp`), `MAX_WINDOW` (40000), `FP_WORKERS` (4).

Stages: `build_library --tag holdout --exclude train_exclude_rows.npy` -> `build_candidates --sources rebuilt` ->
`features --holdout` -> `fp_features --holdout --pubchem --pubchem-src full --ppm 5 --prefilter fp --max-pubchem 4000
--max-window 40000 --fp-workers 4` -> `ranker cv` (OOF) -> `ranker fit` (all holdout molecules) -> `rank.py --rule
model --diag` (OOF submission) -> `score.py --skip-official-check` (official metric functions).

Outputs: `holdout_summary.json` (weighted / per-class / per-class-and-source MRR, top-1, recall-in-pool,
stage seconds), `oof_submission.csv`, `per_molecule.csv`, `score.txt`, `rank_diag.txt`, `ranker.txt` (fit on these
exact features: candidate ranker for the submission notebook), `feats_holdout_pc_fp_oof.parquet` (no SMILES).

Runtime note: with `--prefilter fp` every PubChem candidate in the ±5 ppm window (up to 40k per molecule) is
fingerprinted and scored by the model before the top 4000 are kept, so `fp_features` dominates: locally ~4 s/molecule
with 4 workers, i.e. ~2 h for 1,750 holdout molecules (Kaggle CPU is slower; budget 3-5 h, well under the 12 h
limit). The old `--prefilter mass` cap ("closest 4000 by mass") was a bug: isomers share the exact mass, so it kept
the true answer only ~50 % of the time for unpopular class-2 molecules.

## 3. Submission notebook — `homeshwarrao/casmi26-baseline-v1` (prepared, not pushed)

`kaggle_pkg/kernel/casmi26-baseline.py` now uses the rebuilt tables: inputs = artifacts + RDKit wheel + competition
+ kernel source `casmi26-data-build` (the legacy `homeshwarrao/casmi26-candidate-dbs` dataset is no longer attached;
`build_pubchem_ext.py` is no longer run). It runs `build_library --tag full`, `build_candidates --sources rebuilt`,
`run_pipeline.py --pubchem-src full --ppm 5 --prefilter fp --max-pubchem 4000 --max-window 40000 --fp-workers 4
--model MODEL_FILE --model-type MODEL_TYPE` (new pass-through args in `run_pipeline.py`). Dry-checked locally with a
fake `/kaggle/input` tree (path discovery and command lines). Before pushing:
1. replace `kaggle_pkg/artifacts/ranker.txt` with the `ranker.txt` from the holdout-eval output (the current one was
   fitted on legacy ext-tier features and mis-calibrates the full-PubChem tier), and set the same parameters;
2. version the artifacts dataset, then `kaggle kernels push -p kaggle_pkg/kernel`;
3. runtime grows with the fp prefilter (~4 s/molecule locally with 4 workers) — check against the test size.

## How to rerun

```bash
export PYTHONIOENCODING=utf-8
cd "/d/Enveda CASMI 2026/kaggle_pkg"
# code change -> artifacts
cp ../scripts/baseline/*.py ../scripts/data/build_candidate_dbs.py ../scripts/validation/score.py ../scripts/casmi_metric.py artifacts/code/
(cd artifacts && kaggle datasets version -p . -m "msg" --dir-mode zip)
kaggle datasets status homeshwarrao/casmi26-baseline-artifacts        # wait for 'ready'
# data build (only when upstream releases change) / holdout eval
kaggle kernels push -p data_build
kaggle kernels push -p holdout_eval                                    # only after data_build output exists
kaggle kernels status homeshwarrao/casmi26-holdout-eval
kaggle kernels output homeshwarrao/casmi26-holdout-eval -p out_holdout_eval   # small files: summary, csv, logs
```

Changing the model: edit `MODEL_FILE`/`MODEL_TYPE` in `holdout_eval/casmi26-holdout-eval.py`, add the source that
holds the weights to `kernel_sources` (e.g. `homeshwarrao/casmi26-train-fpnet2`) in its `kernel-metadata.json`, push.

## Run log

### casmi26-data-build v1 (2026-11-09, pushed 22:40 UTC) — COMPLETE, 62.4 min, output 3.25 GB
- Kaggle CPU image: 4 CPUs, Python 3.13, `/tmp` scratch ~1 TB free (overlay), `/kaggle/working` 20.9 GB free.
- coconut_full 545 s (COCONUT `coconut_csv-11-2026.zip`, 248 MB, md5 8acaa264...) -> 473,204 structures (26,015 in train).
- lotus_full 186 s (Zenodo 19360665, md5 b17048b3...) -> 150,291 structures (11,723 in train).
- pubchem_full 3,004 s: NCBI downloads ~3.5 min total (all three md5s equal the local 2026-11-09 copies and NCBI's
  .md5), stage 1 stream join ~16 min, stages 2-3 ~25 min -> 104,041,144 rows in 100 parts, 3.22 GB
  (identical row count to the local build; multi 9.56 M, charged 1.71 M, isotopic 0.20 M flagged; 258,489 in train).
- Peak scratch ~13.6 GB (raw files + stage-1 partitions); no failures, NCBI reachable from Kaggle.

### casmi26-holdout-eval v1 (2026-11-09, pushed 23:44 UTC) — COMPLETE, 57.1 min
Parameters: fpnet.pt (type 1), `--ppm 5 --prefilter fp --max-pubchem 4000 --max-window 40000 --fp-workers 4`
(confirmed in the log). Kaggle image: Python 3.13, numpy 2.1.3, pandas 2.3.3, lightgbm 4.6.0, torch 2.11 CPU,
RDKit 2026.3.3. Candidate pool 713,455 (train 262k, COCONUT 473k, LOTUS 150k) + PubChem tier; 4.89 M feature rows,
median 3,798 candidates per molecule.

Stage seconds: build_library 114, build_candidates 122, features 15, fp_features 1,702 (~1 s/molecule with 4 workers,
faster than the ~4 s local estimate), ranker cv 705, ranker fit 175, rank diag 40, score 521.

Official-metric score (score.py, 1,750 structures, shares 0.28/0.20/0.52):
| | class 1 | class 2 | class 3 | weighted | unweighted |
|---|---:|---:|---:|---:|---:|
| Kaggle, ppm 5 + fp prefilter (this run) | 0.836 | 0.145 | 0.029 | **0.278** [0.266, 0.291] | 0.256 |
| local honest re-score, ppm 10 + mass cap 4000 | 0.820 | 0.131 | - | 0.256 | - |

Per class/source MRR (recall-in-pool): c1 np_ex 0.937 (1.00), c1 public 0.812 (0.97); c2 e180 0.075 (0.885, all via
PubChem tier), c2 np_ex 0.432 (1.00), c2 public 0.238 (0.70); c3 e180 0.000, c3 np_ex 0.029, c3 public 0.044
(class 3 answers are excluded from the pool by construction; the non-zero c3 MRR comes from the metric's own
matching). The fast ik14 diagnostic in rank_diag.txt reads lower (weighted 0.254) because it uses shipped ik14 instead
of the metric's canonical key. Outputs saved locally in `kaggle_pkg/out_holdout_eval/` (summary JSON, per-molecule,
OOF submission, ranker.txt fitted on these features, logs).
Caveat: the comparison with the local number also differs in software versions (local venv vs Kaggle image), so
treat it as indicative; a paired comparison needs both OOF submissions scored with `score.py --baseline`.
