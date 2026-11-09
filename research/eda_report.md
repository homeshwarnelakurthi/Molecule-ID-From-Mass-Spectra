# EDA Report — train.parquet / test.parquet

Scripts: [scripts/eda_train.py](../scripts/eda_train.py), [scripts/eda/](../scripts/eda) (01 spectrum features → 05 tables/figures). Caches: `research/eda_cache/`. Figures: `research/figures/`.

## 1. Library overview
| ingest_lib | spectra | IK14 | % positive | median peaks | median \|ppm\| | % rows \|ppm\|≤5 |
|---|---:|---:|---:|---:|---:|---:|
| enveda-180 | 1,153,785 | 182,941 | 77% | 138 | 0.98 | 99.6 |
| pluskal_ms2 | 527,581 | 46,821 | 61% | 21 | 1.66 | 90.4 (9.6% >500 ppm, all formate-adduct mislabels) |
| riken | 347,171 | 15,892 | 90% | 9 | 3.75 | **56.7** (noisiest labels) |
| gnps | 220,849 | 45,750 | 82% | 46 | 1.67 | 86.9 (6.4% >500 ppm) |
| massbank | 101,727 | 9,180 | 67% | 11 | 1.95 | 90.2 |
| mona | 92,416 | 11,681 | 75% | 57 | 1.80 | 90.8 |
| spectraverse | 50,933 | 9,631 | 66% | 47 | 0.65 | 99.1 |
| msdial | 40,765 | 9,127 | 58% | 11 | 1.47 | 98.1 |
| drug_plus | 2,545 | 2,539 | 100% | 108 | 1.73 | 94.3 |
| **enveda-np-examples** | 1,184 | 250 | 67% | 141.5 | 1.65 | 97.5 |
| masaryk | 652 | 416 | 100% | 9 | 1.48 | 99.7 |

- 2.54M spectra, **275,810 IK14**, 51,291 formulas. Only **10%** of structures appear in >1 library.
- enveda-180 and enveda-np-examples share **0** structures; all 250 np-examples also exist in other public libraries (so they are class-1-like).
- Peak counts: median 42 overall, 95th pct 628, 99th pct 1,347 → cap/top-N needed. timsTOF spectra (enveda-*) are dense (~140 peaks) vs Orbitrap/library spectra (10–60).
- CE units: eV 1.37M, NCE 0.79M, unknown 0.33M, V 57k.
- Adducts in train: 20+ types incl. dimers ([2M+Na]+ 190k, [2M+H]+ 92k); test uses only 10 → filter or map.

Figures: `lib_counts.png`, `peaks_by_lib.png`, `ce_by_lib.png`, `adduct_mix_by_lib.png`, `peak_intensity_hist.png`.

## 2. Domain shift (see `domain_chemistry.png`, `domain_spectra.png`, `chem_pca.png`)
- **Chemistry:** enveda-180 is drug-like (RDKit NP-score mode ≈ −1.5, MW tightly 250–450, low O/C, ≤3 stereocentres, 1–3 aromatic rings). enveda-np-examples and other libraries are NP-like (NP-score 0–3, broad MW up to 1,200, high O/C, many stereocentres, often 0 aromatic rings). **The hidden test (NP-like) resembles np-examples/other libs chemically but enveda-180 instrumentally.**
- **Spectra:** test/enveda spectra are timsTOF, dense (10²–10³ peaks); public libs are sparse. Models trained on public libraries must be robust to many low-intensity peaks → intensity floor / top-N preprocessing matters.
- Visible test m/z is tightly 250–400 (it's enveda-180 copies); hidden test is 157–1,159 Da, median 348.

## 3. The visible test.parquet is useless for validation
- All **1,213/1,213** visible test spectra are exact copies of **enveda-180** training rows (same adduct, same CE); every one of the 400 molecules maps to a single IK14.
- Exact-lookup MRR@25 on it = **1.000**; excluding enveda-180 copies = **0.000**. Only 5/400 of those structures exist in any other library.
- → Use it only as a smoke test for the notebook's I/O. Validate on `data/holdout/` (see validation_design.md).

## 4. Molecule grouping
- Hidden test: 1–16 spectra per molecule (median 3). np-examples: 250 structures × 4.7 spectra, mixing polarities, adducts ([M+H]+ 569, [M-H]- 276, [M+CH2O2-H]- 105, [M+NH4]+ 98, [M+Na]+ 80, …) and CE (20/40/60 eV single + merged "20,40,60").
- **Aggregate per molecule**: combine evidence over positive & negative modes and over adducts (each adduct gives an independent neutral-mass estimate and different fragments).

## 5. Precursor mass calibration & the electron offset (important)
Median (measured − theoretical precursor m/z), rows with \|ppm\|<20:

| lib / mode | Δ (mDa) | ppm |
|---|---:|---:|
| **enveda-180 positive** | **+0.687** | +1.88 |
| enveda-180 negative | +0.224 | +0.62 |
| **enveda-np-examples positive** | **+0.676** | +1.87 |
| enveda-np-examples negative | +0.162 | +0.43 |
| pluskal / msdial / massbank / mona (both modes) | ≈0.00 | ≈0.0 |
| gnps positive | +0.06 | +0.17 |

- The enveda positive-mode offset ≈ **one electron mass (0.549 mDa)** + ~0.14 mDa instrument bias. Host confirmed the electron error and **fixed it only in the hidden test** (thread 746954). → Subtract 0.000548 Da from enveda-180 / np-examples positive-mode precursor (and likely fragment) m/z before using them as references or to calibrate a mass prior. The public notebooks' "true mass ≈ −1.5 ppm from neutral" prior was measured on uncorrected np-examples — re-derive it after correction.
- Offset is m/z-dependent in enveda-180 positive (2.4 ppm at 200–300 → 0.6 ppm at >700), i.e. mostly a constant in Da → use **Da-based tolerance + small ppm**, not pure ppm.
- The shipped `precursor_error_ppm` is not consistently signed/defined across libs (given − recomputed differs by ~1.5 ppm for most libs; enveda-180 column appears to be \|ppm\|). Recompute it yourself.

## 6. Label noise
- 4.71% of rows have \|ppm\| > 20. 56,600 of them are explained by another adduct within 10 ppm — **52,460 are `[M+CH2O2-H]-` rows (all pluskal_ms2: 50,790)** whose precursor matches formate under a different mass convention → systematic adduct-mass mislabel, fixable.
- riken positive: broad ppm errors (only 57% ≤5 ppm) — down-weight or filter at 10 ppm.
- **46,880 exact-duplicate spectrum groups** (≥5 peaks) covering 94,312 rows; 47,432 redundant copies. Some carry conflicting IK14 (thread 744446) → dedupe before training/library search.
- Shipped `inchikey14` is not metric-canonical for ~4.4% of structures (thread 742042) → recompute keys with the metric function ([scripts/casmi_metric.py](../scripts/casmi_metric.py)) for dedup and for CV labels.

## 7. Recommended preprocessing defaults
1. Recompute neutral mass from precursor_mz & adduct; correct enveda positive-mode electron offset; drop rows with \|ppm\|>10 after adduct repair (fix formate convention first).
2. Keep only the 10 test adducts for training a test-like model (keep others for library coverage).
3. Remove peaks > precursor+2 Da (mirrors test cleaning) and the precursor peak itself for similarity.
4. Relative intensity floor ~0.5–1% for timsTOF (dense noise), top-N ≈ 128–150 or 6 peaks / 50 Da windows; sqrt intensity.
5. Deisotope (+1.00336 Da) for fragment-formula work.
6. Merge per-molecule spectra across CEs per adduct for library search; keep per-spectrum for neural scorers then aggregate scores (mean of z-scores / max).
7. Dedupe exact-duplicate spectra; recompute IK14 with the metric's canonicalizer.
