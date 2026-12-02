# Overnight runbook (started 2026-11-09 17:50)

Watcher: `scripts/watch_kaggle.sh` polls Kaggle every 5 min and exits on the first terminal state (COMPLETE / ERROR / CANCEL / API error), which ends the watch so the result can be handled. After handling, re-arm it for the jobs still running.

| Kaggle job | Expected | On COMPLETE | On ERROR / CANCEL |
|---|---|---|---|
| `casmi26-train-fpnet2` (GPU, PeakFormer, 30 epochs) | ~6.4 h → ~00:00 | download `fpnet2.pt`, log; evaluate on the honest holdout (Kaggle CPU eval notebook, MODEL_TYPE=2) vs v3 (FP epoch-3) | read log; if time/infra failure → re-push with `RESUME=True` attaching the last `ckpt.pt` (notebook output) |
| `casmi26-data-build` (CPU, internet ON: PubChem full + COCONUT + LOTUS) | ~1–3 h | push `holdout-eval` notebook (agent) with `--ppm 5 --prefilter fp --max-pubchem 4000 --fp-workers 4` | read log; fix (download/disk/output-size) and re-push |
| `casmi26-train-fpnet2-tpu` (TPU dry run) | ~15–30 min | read speed; decide full TPU run (second seed) | read log; drop TPU if the port is unstable and use spare GPU hours |
| `holdout-eval` (CPU, after data build) | ~2–4 h | compare per-class MRR vs local v3 (0.256 weighted, class 2 0.131) | read log; fix and re-push |

Decision gates
- New model is adopted only if the honest-holdout weighted MRR improves by ≥ 0.01 with a paired 95% CI above 0 and class 1 does not drop by more than its SE.
- A new submission is prepared (not submitted) when a model passes the gate; the user submits / approves.
- Never submit, change the repo's visibility or delete anything without the user.

## Night 2026-11-10 — user granted permission to submit
Submit a new version only if ALL hold: (1) honest-holdout paired gain over the current best with 95% CI > 0 (official scorer); (2) its Kaggle notebook ran on the visible test with "stage 2 (...)" in the log, no "WARNING: stage 2 failed", 400 molecules × 25 guesses; (3) at most 2 submissions tonight. Candidates: v6 = PeakFormer (seed 0) + refitted rankers + stage 2; v7 = seed 0 + seed 1 ensemble. Record pre-registered LB prediction in the submission message.

### 2026-11-10 07:27 — seed 1 done
- `casmi26-train-fpnet2-s1` COMPLETE (time guard at step 83525/84300, epoch 29.7); best val Tanimoto 0.4095 (seed 0: 0.409). Output in `kaggle_pkg/out_fpnet2_s1/`.
- Weights added to `casmi26-baseline-artifacts` as `fpnet2_s1.pt`.
- Pushed `casmi26-holdout-eval-pf2` v1 (MODEL_FILE `fpnet2.pt,fpnet2_s1.pt`, types 2,2, equal weights; else identical to the v6 eval). Gate: paired vs `out_holdout_eval_pf/oof_stage2_frag_analog.csv` (v6, 0.390) with 95% CI > 0.
- 10:11 `holdout-eval-pf2` COMPLETE (151 min). Two-seed PeakFormer average + stage 2 (frag_analog): weighted 0.3917
  (c1 0.845 / c2 0.669 / c3 0.041) vs v6 0.3902. Paired bootstrap (2000, class-weighted): delta +0.0015,
  95% CI [-0.0048, +0.0077], P(>0)=0.67. **Gate failed -> v7 NOT submitted.** v6 stays the best (LB 0.342).
  Lesson: a second seed of the same model adds ~nothing; gains must come from new information (class-3 candidates,
  forward-model features, a stronger encoder), not from averaging.

### 2026-11-10 day
- v7 (two-seed average, rankers refit on pf2 features; user asked to submit despite the tie) -> public LB **0.349** (v6 0.342; within noise).
- v8 = v6 + class-3 generated tier (`scripts/baseline/gen_tier.py`, `run_pipeline --gen-tier`): kernel v8 clean, gen 285 s for 400 molecules, 0 failures; submitted.
- Isomer (same-formula) stage-2 features (`stage2.add_iso`, variant `frag_analog_iso`), local 5-fold CV on the
  holdout-eval-pf2 cache: weighted -0.0017, 95% CI [-0.0057, +0.0022] vs `frag_analog` (c1 -0.006, c2 +0.000).
  Reason: within a molecule's top-300 almost every candidate has the same formula (median formula-group size 287
  of 300), so "within formula group" ranks duplicate the existing within-molecule ranks. NOT adopted.
  Isomer separation needs better evidence (spectrum-structure models), not re-centred features.
- v9 = v7 + external MassBank/GNPS rank-1 rule (kernel v9, clean): 5 molecules pass cos>=0.85/peaks>=6, all blocked by
  the own-library guard (lib_max >= 0.90) -> 0 changes, submission identical to v7 -> NOT submitted.
  External library = no test value for us (train already contains MassBank/GNPS; 0 test hits on the 1,413 new structures).

### 2026-11-12
- v10 = v7 + ICEBERG/GLACIER forward-model stage-2 features (kernel v10, T4 GPU, 3126 s total; fwd iceberg 1214 s, glacier 861 s;
  molecule coverage 93.3% / 92.0%; 0 warnings; 400 x 25). Holdout 5-fold CV (production code path) 0.3677 vs 0.3598 base:
  delta +0.0079, 95% CI [+0.0034, +0.0127] (c1 +0.012, c2 +0.022); answer-not-in-MSG delta +0.011 (not memorisation).
  67 molecules changed top-1 vs v7. Submitted.
- 11-11/12: three parallel agents (popularity prior, class-2 recall, safer class-3 gate) hit the 5-hour usage limit at ~18:00; work saved, to be resumed.
- v10 public LB **0.356** (pre-registered 0.355). New best.
- v11 = v10 + PubChem popularity prior (stage-2 `pop` feature; table homeshwarrao/casmi26-pubchem-pop): kernel v11 clean (3736 s;
  pop found for 75,890 of 120,000 test candidate rows), 50 top-1 changes vs v10. Holdout 3-seed CV +0.0102 [+0.0062, +0.0146]. Submitted.
- Class-2 recall agent: no fix helps (77% of misses not in PubChem at all); keep --ppm 5 --max-pubchem 4000.
- Class-3 gate agent: SAFE rule (lib_s >= 0.8, steps <= 1) +0.0056 strict / +0.0108 medium, c1/c2 -0.0005/-0.0011; scripts/baseline/gen_tier2.py. Candidate for v12.
