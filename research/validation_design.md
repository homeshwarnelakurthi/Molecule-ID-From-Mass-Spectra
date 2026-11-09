# Validation design for Enveda CASMI 2026

Goal: a local yardstick that (a) can tell real gains of about 0.01 from noise, (b) ranks pipelines the way the **private** LB will, and (c) cannot be gamed by memorisation, popularity priors or leaked structures.
Implementation: `scripts/validation/build_holdout.py` writes `data/holdout/`, `scripts/validation/score.py` scores it, and `scripts/validation/noise_sim.py` holds the noise model.

## 1. Why the obvious options fail
- `data/test.parquet` (visible) is 400 enveda-180 training structures. Any pipeline that uses train scores about 0.99 on it, so it is useless.
- The public LB is about 125 molecules. Our simulation (section 7) gives an SD of 0.041 for a pipeline's public score and an SD of 0.0495 for the public–private gap. Paired comparisons of two similar variants have SD 0.010–0.020. Selecting on it produces a winner's curse (best of 7 null variants ≈ +0.019, thread 753511).
- Holding out library NPs only (enveda-np-examples, GNPS…) overrates popularity priors. For 67% of np-examples the answer is the most popular PubChem entry in its window. For enveda-180 structures with no public spectra that is about 0% (thread 748068). Test class 2 is the second kind.
- Models trained on MassSpecGym (ICEBERG, GLACIER, …) look better on MSG structures than they are (thread 748524: +0.02 → 0).

## 2. Holdout composition (structure level, IK14, across all 11 libraries)
Structures are held out by `inchikey14` (the metric key's connectivity block) **in every library at once**. The query spectra, and depending on class some or all other spectra of the structure, go into `train_exclude_rows.npy`. **Both the reference library and every trainable model (fingerprint nets, encoders, rankers) must drop these rows.**

Three sources:

| source | what | why | queries |
|---|---|---|---|
| `np_ex` | all 250 enveda-np-examples structures | NPs on the test instrument and pipeline. Closest to test | timsTOF spectra of the structure (all eligible, at most 16): the natural test grouping |
| `e180` | enveda-180 structures with **no spectrum in any public library** (pool 177k), mass in [157, 1159] | the realistic **class 2** (unpopular, never published). Same instrument | timsTOF, k drawn from the np-examples spectra-per-molecule distribution |
| `public` | structures only in public libs (not enveda), with QTOF/TOF spectra in a test adduct, NP-likeness ≥ 0 (RDKit NP_Score) | NP chemistry diversity for classes 1 and 3 | **TOF-family spectra preferred** (closest to timsTOF), same k distribution |

Spectra sampling matches the test:
- Only the 10 test adducts.
- timsTOF base peak ≥ 1000 counts.
- |precursor error| ≤ 20 ppm.
- At least 3 peaks.
- Peaks above precursor + 2 Da removed and intensities renormalised to max 1, as in the test cleaning.
- 1–16 spectra per pseudo-molecule, drawn from the empirical distribution of eligible spectra per np-examples structure (median 4, mean 4.7). The hidden test reports a median of 3 and 1–16.
- Several draws per structure are available through `--n-draws` (Bull: one draw → ±0.01). Draws are averaged per structure before bootstrapping.

## 3. Class simulation (what is removed)

| class | removed from reference library / training | removed from candidate pool | sources |
|---|---|---|---|
| 1 (in public libraries) | all spectra of the structure **from the query's instrument family** (timsTOF for np_ex, TOF for public). At least one spectrum from another family remains, so class 1 is a cross-instrument match, as in the real test (thread 756504) | nothing | np_ex, public |
| 2 (known, no public spectra) | **all** spectra of the structure | nothing from external DBs. The answer naturally disappears from the train-structure tier, so it must come back via COCONUT/PubChem | np_ex, e180, public |
| 3 (novel) | all spectra of the structure **and of every train structure with Morgan-2/2048 Tanimoto ≥ 0.7** | answer plus all Tc ≥ 0.7 neighbours (`candidate_exclude.csv` for train structures; for external tiers, filter with Tanimoto to the answer, which is an oracle *filter only*) | np_ex, e180 (NP-like subset), public |

Notes:
- Class 3 is assigned first. Any class-1/2 answer that is a class-3 neighbour is demoted to class 2, because its spectra are gone.
- Report class 3 under two candidate filters. **Strict** (Tc ≥ 0.7 neighbours removed from the pool) is the default. **Lenient** removes only the answer. Real class 3 lies between them: novel NPs usually have PubChem analogs at Tc 0.5–0.8. A scaffold-level stress test (drop candidates sharing the answer's Murcko scaffold) is possible with the `scaffold` column of `holdout_structures.csv`.
- Each structure has one class (disjoint). That way a single library build and a single pipeline run score all classes. Per-scenario reruns (Bull's "every structure × every class") are optional and cost 3×.

## 4. Contamination control
- `msg_clean_proxy` is true when the structure has no spectrum in any public library, so it cannot be in MassSpecGym. These are the e180 structures. If `data/external/massspecgym_ik14.txt` exists, the builder also fills `in_msg`.
- **Rule:** any component trained on external spectra (ICEBERG, GLACIER, DreaMS fine-tunes, MIST checkpoints) is accepted only on its delta on the MSG-clean subset.
- Train-side leakage: every learned component is retrained on train minus `train_exclude_rows`. Public assets trained on all of train (for example `fpnet_full1`) cannot be scored on this holdout.

## 5. Scoring, CIs and decisions
`score.py SUB.csv [--baseline OLD.csv] [--shares 0.28,0.20,0.52]` does the following:
- Computes the per-molecule reciprocal rank with the official metric's canonicaliser and checks it against `casmi_metric.score()`.
- Averages draws per structure.
- Reports MRR per class and source, the **class-weighted MRR** with a stratified bootstrap 95% CI over structures, and the dev, lockbox, MSG-clean, timsTOF-only and pseudo-public/private splits.
- With `--baseline`, runs a **paired** bootstrap of the weighted delta and reports q (the share of structures that changed) and the per-class and per-source deltas.

Decision rule for adopting a change:
1. The paired 95% CI of the weighted delta is above 0.
2. No class and no source drops by more than its own 1 SE. The e180 class-2 and np_ex subsets are vetoes against popularity-type gains.
3. Retrained components are run with 3 seeds. Compare seed means.
4. The **lockbox** (30% of structures) is touched only at milestones (end of weeks 2, 3 and 5), never during tuning.

RDKit caveat: the official key uses RDKit 2026.03.3 and the venv has 2026.09.1. TautomerEnumerator changes between releases can flip a few matches. Deltas are unaffected in expectation. For absolute numbers, install the pinned version in a separate venv.

## 6. Class-share reweighting and LB calibration
- Default shares are 0.28 / 0.20 / 0.52 (thread 748524, fitted to the LB). Private is suspected to be more class-3-heavy. **Always also report shares (0.20, 0.20, 0.60) and the minimum over a grid** (class 1 ∈ [0.15, 0.30], class 3 ∈ [0.45, 0.65]).
- Calibration: `score.py --calibrate lb.csv` takes rows of (holdout submission of variant v, public LB of v) and fits shares on the simplex (grid 0.02) by least squares. It reports the share range within RMSE + 0.004.
  - Use ≥ 4 variants that differ mostly in **one class's** performance: library-only (class 1 only), + PubChem/COCONUT tier (class 2), + analog/de novo (class 3), a full pipeline.
  - The public LB has about 0.04 SE, so treat fitted shares as ±0.1.
  - Holdout difficulty also differs from test (cross-instrument class 1 is harder than library-to-library, e180 is drug-like), so check whether an affine fit (LB ≈ a + b·pred) is needed. If the intercept is far from 0, the per-class difficulty mismatch matters more than the shares.
- Use calibrated shares for **ranking variants**, not for predicting the private score.

## 7. Expected noise levels (`scripts/validation/noise_sim.py`)
Per-molecule reciprocal rank: P(rank 1) = 0.42, ranks 2–25 = 0.28 (∝ 1/r), miss = 0.30. That gives mean RR 0.48 and per-molecule SD 0.458.

| n molecules | SD of MRR | 95% half-width |
|---|---|---|
| 125 (public LB) | **0.041** | 0.080 |
| 275 (private LB) | **0.028** | 0.054 |
| 400 (whole test) | 0.023 | 0.045 |
| 1,250 (holdout-sized) | 0.013 | 0.025 |

- A class mixture (shares 28/20/52, class MRRs 0.87/0.53/0.37, multinomial class counts) gives almost the same values: 0.041 / 0.028 / 0.023.
- Fixed 400-molecule test split 125/275: SD of the public–private gap = **0.0495**, and |gap| > 0.05 in 31% of splits. A team's private rank is therefore loosely tied to its public rank.

Paired noise between two variants with no true difference:

| share of molecules changed (q) | n = 125 | n = 275 | n = 1,700 |
|---|---|---|---|
| 0.05 (rank 1↔2 swaps) | 0.010 | 0.0067 | 0.0027 |
| 0.10 | 0.014 | 0.0095 | 0.0038 |
| 0.20 | 0.020 | 0.0135 | 0.0054 |
| 0.05 (hit↔miss flips) | 0.020 | – | 0.0055 |

The holdout resolves about 0.008–0.01 paired deltas at 95%. The public LB resolves only about 0.03–0.04.

## 8. Built holdout (seed 2026, Tc 0.7, 1 draw)
SIZES_PLACEHOLDER

## 9. Using it in a pipeline
1. Load train and drop `np.load('data/holdout/train_exclude_rows.npy')` (global row indices in `train.parquet` order). Rebuild the reference library, the train-structure candidate tier and every training set from the remainder.
2. Run inference on `data/holdout/test.parquet` exactly as on the Kaggle test.
3. For class-3 molecules, remove `candidate_exclude.csv` IK14s (and, for external tiers, Tanimoto ≥ 0.7 to the answer) from the candidate pool. Keep this filter in an isolated function that is called only in holdout mode.
4. Write a `molecule_id,smiles` submission and run `score.py`.
5. Ranker training data must be simulated from the **remaining** train with the same rules (k-fold by structure). Never train on holdout molecules.
