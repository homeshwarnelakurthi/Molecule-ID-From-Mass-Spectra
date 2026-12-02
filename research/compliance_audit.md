# Compliance, reproducibility and hygiene audit (2026-11-09)

Scope: our Kaggle entry for Enveda CASMI 2026 as of 2026-11-09 (baseline v2: library search + COCONUT/LOTUS/PubChem
candidates + `fp_model.py` FPNet + LightGBM LambdaRank). The audit trained no models, pushed nothing to Kaggle and
made no git commits. Host rulings are cited by forum thread number (see `research/discussion_synthesis.md` §1.2-1.3).

**Bottom line.** Every learned artefact is produced by our own code from `train.parquet` and permitted data. Nothing
is NIST-derived, and SIRIUS/CSI:FingerID is not used. The one real eligibility gap is the **candidate tables**: we
ship byte copies of two Kaggle datasets whose generation code is not published. The hosts have ruled that such
intermediates are not eligible without it (#745072, #751373, #753662, #754292, #754610). The new
`scripts/data/build_candidate_dbs.py` closes the gap exactly for COCONUT and LOTUS (see §1a). For PubChem it can only
close it approximately, because the rishavae PubChem selection rule is unpublished. Before the final selection we
must switch to rebuilt tables and refit the ranker on them.

---

## 1. Component inventory

Risk: **H** = would probably fail the host's reproducibility check as shipped; **M** = defensible but needs a
documented step; **L** = compliant.

| # | Component | Produced by | Inputs | Input licence | Generation code? | Retrainable from public data? | Risk | Action |
|---|---|---|---|---|---|---|---|---|
| 1 | `train.parquet`, `test.parquet` | competition | — | CC BY-NC 4.0; hosts treat train as open (#745841) | n/a | n/a | L | Never redistribute test; train-derived models may be open-sourced (#743236) |
| 2 | Holdout (`data/holdout/*`, incl. `train_exclude_rows.npy`, shipped in artifacts) | `scripts/validation/build_holdout.py` (seed 2026) | train.parquet (+ optional MassSpecGym ik14 list, absent and unused) | as 1 | yes, `scripts/validation/build_holdout.py` | yes | L | Ship `scripts/validation/` with the prize code (it is **not** in the artifacts dataset today) |
| 3 | Reference library `lib_meta/lib_spec/structs` (tags `holdout`, `full`) | `scripts/baseline/build_library.py` | train.parquet | as 1 | yes | yes, and rebuilt inside the submission notebook | L | — |
| 4 | `coconut_pure_shard_01.parquet` (435,074 rows) | Kaggle `rishavae/casmi-2026-candidate-database` (2026-10-30) | COCONUT 2.0 (Zenodo 13692394) − train structures | labelled CC0; upstream Zenodo record is **CC BY 4.0** | **no** (only a prose description, which disagrees with the data, see §1a) | **yes now**: `scripts/data/build_candidate_dbs.py coconut` | **H → L after switch** | Rebuild, replace the copy, re-version `casmi26-candidate-dbs` |
| 5 | `pubchem_pure_shard_0[1-8].parquet` (17,595,828 rows) | same rishavae dataset | PubChem "bio-active" slice − COCONUT − train | labelled CC0; PubChem is public domain | **no**; the selection rule is unknown | **approximately**: `build_candidate_dbs.py pubchem --pubchem-select ...` | **H** | Rebuild with an explicit rule, adopt, refit the ranker (§1a) |
| 6 | `candidates_lotus.parquet` (149,983 rows) | Kaggle `qwertykeypadapple/casmi26-lotus-candidates` (2026-11-01) | LOTUS frozen metadata, Zenodo 19360665 | labelled CC0; Zenodo record is **CC BY 4.0** (LOTUS/Wikidata content CC0) | README with steps, **no code** | **yes now**: `build_candidate_dbs.py lotus` | **M → L after switch** | As 4 |
| 7 | `cands.parquet`, `cand_fp.npy` | `build_candidates.py` | 3 + 4 + 6 | as inputs | yes | yes, once 4 and 6 are rebuilt | inherits 4/6 | Rebuilt in the notebook at runtime; nothing to ship |
| 8 | `pubchem_ext.parquet` | `build_pubchem_ext.py` | 5 + train structures | as inputs | yes | inherits 5 | inherits 5 | As 7 |
| 9 | `fpnet.pt` (md5 `4b3414ac…`, shipped) | `fp_model.py train --tag holdout --epochs 4 --seed 0` (local CPU, 66 min, `data/work/holdout/fp_train.log`) | train.parquet minus holdout rows; targets are Morgan FPs of **train** structures only | as 1 | yes, `scripts/baseline/fp_model.py` | yes | L | Document the manual rename `fpnet.pt → fpnet_e3.pt` (done in `scripts/reproduce_all.md`). The script overwrites `fpnet.pt` every epoch, so the shipped file is simply the final epoch |
| 10 | `ranker.txt` (md5 `fbba7c80…`, shipped) | `ranker.py fit --tag holdout --feats feats_holdout_pc_fp_e3.parquet` (400 rounds; parameters in the file match `PARAMS`) | holdout features (2, 3, 7, 8, 9) and labels from `solution_meta.csv` (train-derived) | inherits 4/5/6 through the candidate sets and the `in_*` flags | yes | yes (no manual step besides the copy) | **M** (inherits 4-6) | Fitting on holdout features is a scripted step (§4-5 of `reproduce_all.md`). Refit after the DB switch |
| 11 | `fpnet2.pt` (PeakFormer, not shipped) | `fp_model2.py` on a Kaggle T4 | as 9 | as 1 | yes | yes | L | GPU run was cancelled before epoch 1 finished (§3) |
| 12 | RDKit 2026.3.3 wheel | Kaggle dataset `metric/rdkit-2026-3-3-wheel` (host-provided; licence field "unknown") | — | RDKit is BSD-3-Clause | n/a (third-party binary) | n/a | L | All four cp310-cp313 wheels match the official PyPI files byte for byte in size (PyPI upload 2026-06-05). Cite PyPI as the source |
| 13 | Kaggle image packages (torch, LightGBM, pandas, …) | Kaggle Docker image | — | OSS licences | n/a | n/a | L | Notebook now logs versions; pin the image (§2) |
| 14 | `scripts/casmi_metric.py` | copy of the host metric notebook | — | host's | n/a | n/a | L | Local scoring only; not part of inference |
| 15 | Our code | `scripts/**` | — | **no LICENSE file in the repo**; artifacts dataset says MIT | — | — | M | Add an MIT `LICENSE` before the final selection (user decision) |

Banned items checked: no NIST, METLIN, vendor library, GrAFF-MS, SIRIUS/CSI:FingerID, or third-party weights appear
anywhere (`grep` over `scripts/` and the kernels). The only external data are COCONUT, LOTUS and PubChem. All three are
public, free and equally accessible, and PubChem is explicitly approved (#741857). COCONUT's licence is sufficient
(#743234).

### 1a. The rishavae / LOTUS shards: why they are a risk and what fixes it

**Why it is a risk.** The forum treats a dataset without generation code the same way it treats unreproducible
weights. `prvsiyan/casmi26-ranker-features` was ruled ineligible "without the original training code" (#745072).
Healey: "We need the code that generates the intermediates as well" (#751373); "Intermediates also need to be
reproducible. All solutions need to be fully provenanced to their data" (#753662). Pre-built *free and open*
datasets are acceptable in principle (#753662, 10-30). They pass only if their construction can be shown, and
"modified candidate tables need code documenting the changes" (#748882). Neither Kaggle dataset ships code.
Inspecting the rishavae data shows that its description is **not** an accurate recipe:

| claim in the rishavae description | what the shipped shards contain (measured 2026-11-09) |
|---|---|
| "salts, solvents and counter-ions removed" | 3.4-4.7 % of PubChem rows and 0.6 % of COCONUT rows contain `.` (e.g. `…​.[Na+]`, `Cl.…`) |
| "8 to 75 heavy atoms" | heavy atoms range 1-86 (PubChem) and 1-90 (COCONUT); 0.7 % of PubChem rows and 2.0 % of COCONUT rows fall outside 8-75 |
| COCONUT "460,762" structures | 435,074 rows |
| (undocumented) | **zero overlap with the 275,810 train InChIKey14s** in both COCONUT and PubChem ("pure" = train removed), and PubChem ∩ COCONUT = 0 |
| PubChem "bio-active small molecules" | 17,595,828 rows, 100-1200 Da; the selection rule is not stated anywhere |
| (format) | SMILES are RDKit-canonical isomeric SMILES of the whole record; `inchikey14` = `MolToInchiKey[:14]` of that record and `exact_mass` = `ExactMolWt` (100 % agreement on 20k-row samples) |

So a reviewer cannot rebuild these tables from the description. That is exactly the situation the hosts ruled on.

**Fix: `scripts/data/build_candidate_dbs.py`** (new; documented in its docstring and in `scripts/reproduce_all.md`
§0b):

- `download` fetches the official files into `data/raw/` and writes `data/raw/manifest.json` with the URL, byte
  size, md5 and UTC download date. The hosts asked for a version or download date (#751373). PubChem md5 values are
  checked against NCBI's `.md5` files.
  - COCONUT 2.0: `https://zenodo.org/api/records/13692394/files/coconut-09-2024.csv.zip/content`, the source rishavae
    names. `--coconut-url` accepts a monthly dump, e.g.
    `https://coconut.s3.uni-jena.de/prod/downloads/2026-11/coconut_csv_lite-11-2026.zip`.
  - LOTUS: `https://zenodo.org/api/records/19360665/files/260413_frozen_metadata.csv.gz/content`.
  - PubChem: `https://ftp.ncbi.nlm.nih.gov/pubchem/Compound/Extras/{CID-SMILES.gz, CID-Mass.gz, CID-PMID.gz, CID-Patent.gz}`.
    All URLs were checked with HEAD requests on 2026-11-09. Sizes: 1.49 GB, 1.39 GB, 0.33 GB and 6.6 GB.
- The `coconut` and `pubchem` steps ("pure" format) reproduce what the shards actually contain. RDKit parses the
  whole record and writes a canonical SMILES; `ik14` and `ExactMolWt` come from the same mol. The steps keep
  100-1200 Da, deduplicate on ik14 (first occurrence, i.e. lowest CID for PubChem) and subtract train ik14s; PubChem
  also subtracts COCONUT ik14s. They write the same file names and columns. `--min-ha/--max-ha` exist but are off by
  default, because the shipped data does not apply them. PubChem is streamed and joined on CID with `CID-Mass.gz`
  for a cheap mass prefilter. Rows are partitioned by the first ik14 letter, so deduplication is exact without
  holding about 100M keys in memory. A `pubchem_cid_map.parquet` (CID per row) is written for provenance.
- The `lotus` step follows qwertykeypadapple's README: `structure_smiles_2D`, then remove stereo, keep the largest
  fragment, neutralise, keep 100-1500 Da, deduplicate on ik14 and sort by mass.
- `compare` reports the counts and ik14 Jaccard of the rebuilt tables against `data/external/`.

**Validated on 2026-11-09.** We downloaded COCONUT (89 MB, md5 `439fca46…`) and LOTUS (90 MB, md5 `b17048b3…`) and
ran the script. Results from `compare`:

| table | rebuilt | Kaggle copy | shared ik14 | Jaccard | notes |
|---|---:|---:|---:|---:|---|
| COCONUT | 435,311 | 435,074 | 435,074 | **0.9995** | 695,133 raw rows; 460,762 unique ik14 in 100-1200 Da, **exactly the number rishavae states**. The copy is a strict subset. 237 extra rows (none salts, none in train by either ik14 definition) are probably from a different train snapshot used for subtraction. SMILES are identical for 99.998 % of shared keys |
| LOTUS | 149,983 | 149,983 | 149,983 | **1.0000** | every intermediate count matches the README: 709,740 rows, 0 unparseable, 8,508 out of mass range, 551,249 duplicates |

So the COCONUT and LOTUS tables now have generation code that reproduces them, exactly or with 237 harmless extra
candidates. The rebuilt files are in `data/external_rebuilt/` (git-ignored) and are not yet used by the pipeline.

**PubChem cannot be reproduced exactly.** The "bio-active" selection is unpublished. The script makes the rule
explicit with `--pubchem-select {pmid_or_patent (default), pmid, patent, all, file:<cids>}`. The recommended path:

1. Rebuild with an explicit rule and run `compare`.
2. Run the holdout (`reproduce_all.md` §2-5) on the rebuilt tier and check that class-2 recall and MRR are not worse.
   The current tier gives 94-100 % class-2 recall.
3. Freeze the rule and the download date, upload the rebuilt shards as the new `casmi26-candidate-dbs` version, and
   refit `ranker.txt`.

Alternatives with clean provenance are PubChemLite (CC0, approved #751373) or the full PubChem mass window. The full
window is about 6x larger and denser, so it needs the `--max-pubchem` cap revisited. Until this is done, **do not
make a final selection that depends on the rishavae PubChem shards alone**. Healey indicated that one compliant
selection is enough (#748065), so if needed, pair one rebuilt-DB submission with one experimental submission.

**Licence labels.** Both Kaggle datasets relabel CC BY 4.0 upstream data (COCONUT and LOTUS on Zenodo) as CC0, and
our private `casmi26-candidate-dbs` metadata repeats "CC0-1.0". Set it to CC BY 4.0, or "other" with attribution
to COCONUT 2.0 (Chandrasekhar et al. 2025), LOTUS (Rutz et al. 2022) and PubChem, when re-versioning. CC BY is fully
compatible with the rules.

### 1b. fpnet.pt and ranker.txt provenance (verified)

- `kaggle_pkg/artifacts/fpnet.pt` == `data/work/holdout/fpnet_e3.pt` == `data/work/holdout/fpnet.pt` (same md5). It is
  the final state of the 4-epoch run logged in `fp_train.log` (val Tanimoto 0.266). The run used default arguments
  (`--seed 0 --bs 512 --lr 1e-3 --cap 6 --threads 10`). The only manual action was copying `fpnet.pt` to `fpnet_e3.pt`.
  `fpnet_e0.pt` was a mid-run copy that is not shipped.
- `kaggle_pkg/artifacts/ranker.txt` == `data/work/holdout/ranker_e3.txt`. The model header shows `lambdarank`, 400
  iterations, lr 0.05, 31 leaves, `lambdarank_truncation_level 25` and LightGBM's default seeds (bagging 3,
  feature_fraction 2, data 1), which matches `ranker.PARAMS`. It is fitted on the holdout pseudo-molecules whose answer is
  in the candidate pool (in practice classes 1-2; `ranker.fit` drops groups without a positive). Their labels come from `solution_meta.csv`, and the holdout is a deterministic
  function of `train.parquet` (seed 2026). This counts as training on competition data and is reproducible. The
  write-up should say so explicitly: "the ranker is trained on simulated queries held out from train.parquet".
- In the submission, `fpnet.pt` (trained **without** the holdout rows) is used with a `full` library that **includes**
  them. This is intentional and consistent, but worth one line in the write-up.
- `kaggle_pkg/artifacts/code/*.py` are byte-identical to `scripts/baseline/*.py` after this audit. The Kaggle
  dataset itself still holds the pre-audit code: the only differences are comments, explicit default seeds and
  progress logging, so behaviour is identical. Re-version it when convenient.

### 1c. RDKit wheel

The wheel comes from the host's `metric/rdkit-2026-3-3-wheel` dataset, the same one the official metric uses. File
sizes for cp310-cp313 equal the official PyPI `rdkit==2026.3.3` manylinux_2_28 wheels: cp313 is 37,187,145 bytes on
both. RDKit is BSD-3-Clause. Low risk; cite PyPI in the write-up.

### 1d. LOTUS source

The Zenodo record 19360665 is titled "LOTUS … frozen dataset union wikidata (with metadata) 2026-04-13". Its licence
is CC BY 4.0, and it contains `260413_frozen_metadata.csv.gz` (90.3 MB) and `lotus_exporter.py`. This is the record
the qwertykeypadapple README cites. It is public, free and open. The CC0 label on the Kaggle copy understates the
attribution requirement, but this does not affect eligibility.

---

## 2. Reproducibility gaps

| Gap | Status / evidence | Fix |
|---|---|---|
| Seeds | `build_holdout.py` 2026; `fp_model.py`/`fp_model2.py` `--seed 0` (torch + numpy; pandas sampling seeded from the numpy RNG); `score.py` 0; `noise_sim.py` 0. LightGBM relied on implicit defaults | **Done:** `ranker.PARAMS` now pins `bagging_seed=3, feature_fraction_seed=2, data_random_seed=1`. These equal LightGBM's defaults, so the model is unchanged |
| ProcessPool order | `build_library.py`, `build_candidates.py` and the new DB builder use `ProcessPoolExecutor.map`, which preserves order | none |
| LightGBM threads | `num_threads=0` (all cores) plus auto row/col-wise selection by timing, so the last digits can differ between machines | Accept, or add `num_threads=4, force_col_wise=True, deterministic=True` in a **new** ranker version. That changes the model, so it was not applied |
| torch CPU (`fp_model.py`) | 10 threads; float reductions differ slightly by thread count | Accept; record the thread count (it is the default 10) |
| torch GPU (`fp_model2.py`) | fp16 autocast and CUDA kernels are non-deterministic (#748029) | Accept; checkpoints are the artefact of record |
| Versions | `requirements.txt` pins the local venv (Python 3.12.7, torch 2.15.0+cpu, LightGBM 4.7.0, …). Kaggle runs **Python 3.13** (cp313 wheel in the logs) with its own torch/LightGBM/pandas. A forum case lost 0.014 from an unpinned image (#749908) | **Done:** both Kaggle scripts print package versions at start. **To do (user):** in the notebook UI, set Environment to "Pin to original environment" for the final versions, and copy the version line into `requirements-kaggle.txt` |
| One entry point | Steps lived in the README, logs and memory | **Done:** `scripts/reproduce_all.md`, the exact ordered commands from raw downloads to holdout scores and to `submission.csv` |
| Manual steps | `fpnet.pt → fpnet_e3.pt` copy; copying artefacts into `kaggle_pkg/` | Documented in `reproduce_all.md` §3 and §6 |
| Provenance of DBs | none before this audit | **Done:** `build_candidate_dbs.py` with a manifest (md5 + date) |
| Prize package completeness | The artifacts dataset ships `scripts/baseline` only | Final package must include `scripts/validation/` (holdout and labels for the ranker), `scripts/data/`, `scripts/reproduce_all.md`, `requirements.txt` and a LICENSE |

---

## 3. Kaggle hygiene (playbook check)

| Item | Finding | Recommendation |
|---|---|---|
| Dry run before full runs | The submission notebook was iterated (v1-v4) and finishes in 566 s on CPU. The GPU job `casmi26-train-fpnet2` went straight to `--epochs 30` with no timing run. A local CPU smoke run exists (`data/work/smoke/fpnet2.pt`), but it does not time the T4 | Always run `fp_model2.py train --epochs 1 --limit 51200` (100 steps) on the T4 first and read s/step |
| Progress visibility | `fp_model2.py` printed nothing between "params 12.97 M" (158 s) and cancellation (~55 min) | **Done:** `--log-every 100` prints loss, s/step and epoch ETA. Logging only; the training maths is unchanged |
| Checkpointing / resume | `fp_model2.py` saves `fpnet2_last.pt` and `fpnet2.pt` after every epoch (weights + cfg only). It **cannot resume**: optimizer, GradScaler, step counter and RNG are not saved, and the time-limit check runs only at the start of an epoch | Proposed (not implemented, needs a test run): save `{sd, opt, scaler, step, ep, rng.bit_generator.state, torch RNG}` every N steps to `/kaggle/working/ckpt.pt`. Add `--resume ckpt.pt` and check `--max-hours` inside the batch loop. Chain sessions by attaching the previous version's output as input |
| Time budget | Measured CPU notebook: library 97 s, candidates 110 s, PubChem tier 163 s, features + ranking 190 s for 400 molecules (~0.48 s/molecule). The hidden-test rerun scales linearly with molecules, so 9 h allows ~60k molecules | No issue. Keep `molecule_id`s read from `test.parquet` (already done; nothing hard-codes 400) |
| GPU cost estimate | Per epoch: 1,455,169 sampled spectra at cap 8, i.e. **2,843 steps** of batch 512 × 65 tokens. A 12.97 M-param, 6-layer d=384 encoder costs about 2 TFLOP per step (forward + backward). The T4 should manage roughly 0.25-0.4 s/step (12-19 min/epoch), but the cancelled run went **>52 min without finishing epoch 0, so >1.1 s/step**. At that rate 30 epochs take ≥26 h, and `--max-hours 7.3` would stop after about 7 epochs. The last epoch could start at 7.2 h and end past 8.3 h, close to the 9 h hard limit | Measure with the dry run. Likely suspects (unverified): the attention fallback with a padding mask and `norm_first` (see the "nested tensor" warning), a per-step `loss.item()` sync, and the fp16 path. Set `--epochs` from the measured s/step, check time inside the loop, or train in several resumable sessions |
| Disk | Submission notebook peak is ~1.5 GB in `/kaggle/working/proj` (library 0.4 GB, `cand_fp.npy` 0.18 GB, PubChem tier ~0.6 GB, features) and is deleted at the end; GPU job uses `/kaggle/temp` or `/tmp` | Fine (20 GB limit). A rebuilt PubChem tier with `pmid_or_patent` could be several times larger, so re-measure |
| Memory | `pubchem_ext.parquet` (17.9 M rows) is loaded whole (~1.5 GB) | Fine on 30 GB; re-check if the tier grows |
| Model quality note (no change made) | `Sinus` uses wavelengths down to 1e-3 Da; at m/z ~1000 the phase (~6e6 rad) exceeds float32 precision, so the finest channels are noise | Consider `lo=-2` in a future model version |

---

## 4. Rules checklist

| Rule | Status |
|---|---|
| Entry and team-merger deadline **2026-12-07** | Team exists; any merge must happen by then |
| Final submission deadline **2026-12-14 23:59 UTC** | Plan the last GPU training run to finish by about 12-10 |
| 5 submissions/day, 2 final selections | At least one selection must be fully reproducible (rebuilt DBs + refit ranker); one compliant pick is enough (#748065) |
| Team size ≤ 5 | OK |
| Team name **"homi"** | **User action:** set it on the Kaggle Team page (cannot be done from here) |
| Notebook: ≤ 9 h, internet off, `submission.csv` | CPU notebook 566 s, internet off, output asserted |
| NIST / NIST-derived banned; SIRIUS/CSI:FingerID banned | None used |
| External data public, free, equally accessible; CC BY-NC allowed since 10-17 | COCONUT (CC BY 4.0), LOTUS (CC BY 4.0 / CC0), PubChem (public domain) |
| Every weight/intermediate has generation code + permitted data | Weights OK; **candidate tables: fix in progress (§1a)** |
| Winners open-source training + inference code | Code is ours; **add a LICENSE (MIT) file** to the repo before publishing |
| Competition data licence (CC BY-NC; do not publish data) | GitHub repo `homeshwarnelakurthi/Molecule-ID-From-Mass-Spectra` is **private** (verified with `gh`). Kaggle datasets are private. `.gitignore` verified: 58 tracked files, none of them data or weights; tracked `research/figures/*.png` are aggregate EDA plots |
| `.gitignore` | **Fixed:** the bare `data/` pattern also ignored `scripts/data/` (the new generation code), so it is now `/data/`. Also added `data/raw/`, `data/external_rebuilt/`, `*.pkl *.pth *.ckpt *.safetensors *.onnx *.joblib *.h5 *.whl *.gz *.zip *.part *.log`, `kaggle.json`, `.kaggle/` and `.env` |

---

## 5. Changes made by this audit (no model logic or ranking behaviour changed)

- **New** `scripts/data/build_candidate_dbs.py`: rebuilds COCONUT, LOTUS and PubChem candidate tables from the
  official downloads, with a manifest and a `compare` step.
- **New** `scripts/reproduce_all.md`: ordered commands from raw data to holdout scores and `submission.csv`.
- `scripts/baseline/ranker.py`: LightGBM seeds made explicit with their default values, so the model is identical.
- `scripts/baseline/fp_model2.py`: `--log-every` progress/timing lines and a docstring covering the dry run,
  determinism and the lack of resume.
- `kaggle_pkg/artifacts/code/`: re-synced with `scripts/baseline/` (byte-identical).
- `kaggle_pkg/kernel/casmi26-baseline.py`, `kaggle_pkg/train_gpu/train-fpnet2.py`: print runtime package versions.
- `.gitignore`: root-anchored `/data/` and extra data, weight and credential patterns.

## 6. Open actions (owner: user), in priority order

1. Run `build_candidate_dbs.py pubchem` with a frozen rule, then run the holdout on the rebuilt tables (COCONUT +
   LOTUS + PubChem), refit `ranker.txt`, and upload a new `casmi26-candidate-dbs` version with CC BY 4.0 metadata.
2. Add an MIT `LICENSE` file; include `scripts/validation`, `scripts/data` and `reproduce_all.md` in the prize package.
3. Set the team name "homi" on the Team page; pin the notebook environment for the final versions.
4. Run the T4 timing dry run before any new `fp_model2.py` job; add resume support before multi-session training.
5. Re-version `casmi26-baseline-artifacts` with the synced code. The changes are comments and logging only, so
   there is no need to do it before the next real model update.

---

## 7. Addendum 2026-11-14: assets added for v10 to v13 (build code for every weight / data asset)

| Asset | Shipped in | Built by | Data used (permitted) | Status |
|---|---|---|---|---|
| `fpnet2.pt` (seed 0), `fpnet2_s1.pt` (seed 1) | `casmi26-baseline-artifacts` | `scripts/baseline/fp_model2.py train` via `kaggle_pkg/train_gpu/train-fpnet2.py` and `kaggle_pkg/train_gpu_s1/train-fpnet2.py` (`--seed 0` / `--seed 1 --epochs 30 --dim 384 --layers 6 --bs 512 --cap 8`) | `train.parquet` minus holdout rows (`train_exclude_rows.npy`) | done, in v7 to v12 |
| `fpnet2_s2.pt` (seed 2) | will go into `casmi26-baseline-artifacts` | same script, `kaggle_pkg/train_gpu_s2/train-fpnet2.py`, `--seed 2`, same config as seed 1; kernel `homeshwarrao/casmi26-train-fpnet2-s2` (T4, ~7 h, private) | as above | **IN PROGRESS** (started 2026-11-14); not yet shipped, not in any submission |
| `ranker_pf2.txt`, `stage2_frag_analog_fwd_pop_pf2.txt` | artifacts dataset | `scripts/baseline/ranker.py fit`, `scripts/baseline/stage2.py` on the holdout OOF features (`kaggle_pkg/holdout_eval_pf2/`) | holdout split | done; to be re-fit for 3 seeds + forward-model top-150 (v13, pending) |
| Forward-model features (`fwd_cos_*`, `gl_cos_*`) | computed at inference | `scripts/baseline/fwd_features.py` (ICEBERG, GLACIER) with our MIT shims in `kaggle_pkg/fwd_models`; holdout features from `kaggle_pkg/fwd_holdout/` (top 60) and `kaggle_pkg/fwd_holdout_150/` (top 150, **IN PROGRESS**) | MassSpecGym-released checkpoints (no NIST; MassSpecGym/MassBank-derived, public); dataset `casmi26-fwd-models` is private | v10 to v12 use top 60 |
| `pubchem_pop.parquet` (popularity prior) | kernel output of `casmi26-pubchem-pop` | `scripts/data/build_pubchem_pop.py` | NCBI PubChem CID-SID and CID-PMID tables (public) | done, used in v11, v12 |
| Generated class-3 candidates (gen tier, evidence-gated SAFE profile) | computed at inference | `scripts/baseline/gen_tier2.py` (uses `generate.py`, `reactions.py`, `analog.py`, `score.py`); gate checked with `scripts/class3/` | train library, COCONUT, LOTUS, PubChem only | done, used in v12 |
| External MassBank/GNPS library rule (`ext_lib.py`) | not used (EXT_LIB=False) | `scripts/data/build_ext_library.py` | public MassBank / MoNA / GNPS | built, switched off |

All of these stay in the private repo / private Kaggle datasets until after 2026-12-14. No NIST, METLIN or SIRIUS data is involved.
