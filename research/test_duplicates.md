# Test spectra have exact copies in the training library (2026-11-15)

## How it was found
v13a (class-3 detector) scored LB 0.356, 0.010 below v12. The diagnostic re-run (kernel v14) dumped the detector inputs
(`kaggle_pkg/out_v14/class3_feats.parquet`). I compared them with the holdout inputs
(`data/holdout_lenient/gate2/class3_feats_holdout.parquet`):

| feature | holdout | test | cause |
|---|---|---|---|
| m_hitmax / L1_an_top_mcos (best analog cosine) | 0.87 mean, 17 % ≥ 0.99 | 0.999 mean, **98.8 % ≥ 0.99** | exact duplicate spectra (below) |
| s0, gap13, gap15, m_margin | s0 1.89 | s0 −0.17 | holdout uses OOF fold rankers, test uses the full ranker, so the score scale differs |
| lead_co / lead_lo (COCONUT / LOTUS lead) | 0.44 / 0.30 | 0.002 / 0.002 | real population shift: test compounds are synthetic drug-like screening compounds, not natural products |

The detector was trained where these features mean something else, so on test it is effectively random. **Do not ship
gen_tier3 without refitting on shift-free features.**

## The duplicates
Probe script: `dup_scan.py` (scratchpad), output `data/holdout_lenient/gate2/test_dup_scan.parquet`.

- 396/400 test molecules have a training-library spectrum with plain cosine ≥ 0.999. It has the same precursor mass
  and 3–64 matched peaks (median 18). For 378 of them it is a single structure.
- Test spectra are 100 % timsTOF with a median of 230 raw peaks. Training spectra have a median of 42.
- In the v13a submission that structure was at rank 1 for 173 molecules and rank 2 for 109. The rest were lower.
- The rankers never saw this case: holdout queries have no identical library spectrum.

Open question: are the duplicates' training labels the true answers, or decoys? If they were all true, almost every
test molecule would be class 1, which conflicts with the 0.28 / 0.20 / 0.52 class weights. Only the LB can tell.

## v15 probe
`scripts/baseline/dup_lib.py` with `run_pipeline --dup-lib`. It puts the exact-duplicate structure(s) at rank 1 and
leaves the rest of the v12 list unchanged. Rank 1 changes for about 223 molecules.

Pre-registered: if the labels are true, LB ≫ 0.37 (> 0.45). If they are decoys, LB < 0.366.

**Result: LB 0.366, the same as v12.** The training labels are not the hidden answers in general. If they were, the
score would have jumped. Promoting them is neutral on the public part: about as many molecules gain as lose. Exact
duplicates carry no usable signal beyond what the rankers already use. Do not use dup_lib (and do not let analog
features near 1.0 drive anything on test).
