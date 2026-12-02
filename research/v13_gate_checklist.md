# v13 gate checklist (3-seed PeakFormer + forward models on top 150)

v13 = v12 + `fpnet2_s2.pt` (third seed) + FWD_TOPK 60 -> 150. Kernel: `kaggle_pkg/kernel_v13/` (not pushed yet).

## Before pushing
- [ ] `fpnet2_s2.pt` (from kernel `casmi26-train-fpnet2-s2`) is in the artifacts dataset.
- [ ] New first-stage ranker and stage-2 model (placeholders in the kernel: `ranker_s3.txt`,
      `stage2_frag_analog_fwd150_pop_s3.txt`) are in the artifacts dataset and the names match `RANKER_FILE` /
      `STAGE2_MODEL` in `kernel_v13/casmi26-baseline.py` (rename the constants if the eval kernel emits other names).
- [ ] The ranker/stage-2 were fitted on 3-seed OOF features and fwd top-150 (holdout run `casmi26-fwd-holdout-150`).
- [ ] Artifacts dataset code/ synced (nothing in run_pipeline.py / stage2.py changed since v12; if so, copy it).

## Holdout gate
- [ ] Paired 95% CI of the weighted MRR@25 difference, v13 vs v12 stage-2 on the 1,750-molecule holdout, is > 0.
- [ ] Class 1 and 2 deltas not negative beyond noise (v12: c1 -0.0005, c2 -0.0011).
- [ ] Pre-registered prediction written into the submission message (LB vs v12 0.366, with holdout delta and CI).

## Kaggle log (as for v12)
- [ ] Run COMPLETE, total time about 2 h (v12: 61 min; forward models about 2.5x, third fp model +4 min). Limit 9 h.
- [ ] `forward models done in ...s: [fwd_iceberg.parquet, fwd_glacier.parquet]` (both models, no "forward model ... failed").
- [ ] `popularity prior: ... of ... candidate rows in the table` present.
- [ ] `stage 2 (...fwd150_pop_s3.txt, 57 features): ... top-300 candidates, 400 molecules` and `stage 2 done`.
- [ ] `[gen_tier2] profile SAFE: inserted ... into ... /400 molecules` (v12: 260 into 104).
- [ ] No `WARNING` (stage 2 failed / gen tier failed / forward model failed), no Traceback.
- [ ] `wrote ...: 400 molecules, guesses per molecule median 25, placeholder rows 0`.
- [ ] Compare with v12: top-1 changes counted and plausible (expect some; v11->v12 had 0).

## Submit
`kaggle competitions submit -c enveda-CASMI26-molecule-id-mass-spectra -k homeshwarrao/casmi26-baseline-v1 -v <ver> -f submission.csv -m "..."`
