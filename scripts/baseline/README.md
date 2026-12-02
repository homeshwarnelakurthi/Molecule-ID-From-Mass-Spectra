# Baseline pipeline (v1) — all components self-built, prize-eligible

Every learned artefact is trained by code in this folder on `train.parquet` (+ public CC0 candidate DBs), so the
reproducibility rule is satisfied. No NIST-derived data, no third-party weights.

> Compliance note (2026-11-09): the external candidate tables are copies of Kaggle datasets without published
> generation code. Rebuild them with `scripts/data/build_candidate_dbs.py` (see `research/compliance_audit.md`
> and `scripts/reproduce_all.md`) before a prize-eligible final selection.

## Stages
| step | script | output (data/work/<tag>/) | time (local CPU) |
|---|---|---|---|
| 1 | `build_library.py --tag T [--exclude rows.npy]` | lib_meta.parquet, lib_spec.npz, structs.parquet | ~2 min |
| 2 | `build_candidates.py --tag T` | cands.parquet (train+COCONUT+LOTUS, 704k), cand_fp.npy | ~2 min |
| 3 | `build_pubchem_ext.py` | ../pubchem_ext.parquet (17.9M: 'pure' PubChem + all train structures) | ~3 min |
| 4 | `fp_model.py train --tag T` | fpnet.pt (spectrum → Morgan-2048) | ~20 min/epoch CPU |
| 5 | `features.py --tag T [--holdout]` | feats_<name>.parquet (mass window ±10 ppm, library cosine) | ~3 min / 1.7k molecules |
| 6 | `fp_features.py --tag T --pubchem` | + PubChem tier, fp log-likelihood / cosine | ~22 min / 1.7k molecules |
| 7 | `ranker.py cv|fit` | LightGBM LambdaRank (OOF on holdout / final model) | ~5 min |
| 8 | `rank.py` / `run_pipeline.py` | submission csv | seconds |

## Key choices
- Neutral mass per spectrum from adduct table (`common.ADDUCTS`); enveda positive-mode electron offset corrected (train + holdout queries only; hidden test is already fixed).
- Library: labels with |ppm| > 15 vs formula dropped; peaks: > precursor−0.5 removed, 1 % floor, top-64, sqrt, L2.
- Library similarity: 0.01 Da bins, query smeared ±1 bin, sparse matmul; per candidate max over (query spectrum × library spectrum, same polarity).
- Candidate pool: train structures ∪ COCONUT ∪ LOTUS, plus PubChem window (≤ 2000 closest by mass) fingerprinted on the fly.
- Holdout safety: `train_exclude_rows` removed from library *and* FP-model training; class-3 `candidate_exclude` + Tanimoto ≥ 0.7 oracle filter on every tier.

## Known gaps / next levers
1. FP model is small and CPU-trained (val Tanimoto ≈ 0.25). Train bigger on Kaggle GPU (transformer over peaks, formula-aware, more epochs) — biggest lever for class 2.
2. No fragment-explanation / forward-model features yet (isomer ranking — proven lever).
3. No class-3 generation (analogs/biotransformations).
4. Final top-25 not deduped by the *metric* key (uses shipped ik14).
5. PubChem window capped at 2000 → recall loss in dense mass regions.

## Results (holdout, 1,750 pseudo-molecules; weighted = 0.28/0.20/0.52 class shares)
| version | class 1 | class 2 | class 3 | weighted |
|---|---:|---:|---:|---:|
| v0 library cosine only | 0.811 | 0.011 | 0 | 0.229 |
| + PubChem tier, FP model epoch 0, LambdaRank (Kaggle notebook v1) | 0.776 | 0.175 | 0 | 0.252 |
| + FP model epoch 3 (val Tanimoto 0.266), LambdaRank | 0.760 | 0.282 | 0 | **0.269** |

Recall (answer in candidate pool): class 1 97-100%, class 2 94-100% (with PubChem ext tier), class 3 0% by construction.

## Kaggle
- Private dataset `homeshwarrao/casmi26-baseline-artifacts` (code + fpnet.pt epoch 0 + ranker.txt).
- Private notebook `homeshwarrao/casmi26-baseline-v1`: CPU, internet off, full run in ~10 min on the visible test.
- Pending: submission via API returned 400/403 → submit from the notebook page (Output → Submit).
- Ready locally for v2: data/work/holdout/fpnet_e3.pt + ranker_e3.txt.
