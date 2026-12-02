# Ablation B: candidate-contrastive retrieval loss for the PeakFormer fingerprint model

Result: **negative.** BCE + retrieval CE (K=63 same-mass training-structure negatives, weight 1:1) is clearly WORSE than
the BCE-only model on honest-holdout retrieval. Do not replace `fpnet2*.pt` with it.

## Setup (clean ablation)
- Code: `scripts/baseline/fp_model3.py` (trainer), `scripts/baseline/ret_eval.py` (eval hook); Kaggle kernels
  `casmi26-train-fpnet-ret` (GPU T4, train + eval), `casmi26-ret-eval-base` (CPU, baseline seeds). Outputs:
  `kaggle_pkg/out_ablation_b/{ret,base}/`. Weights in the kernel output only: `fpnet3_ret.pt` (best val retrieval top-1),
  `fpnet3_ret_last.pt`, `fpnet3_ret_tani.pt` (best val Tanimoto).
- Identical to `fpnet2.pt` (seed 0): architecture (dim 384, 6 layers), data pipeline, holdout-excluded library, same
  train/val split (same RNG call sequence), AdamW 5e-4 cosine, bs 512, cap 8, augmentation.
- Only change: loss = BCE + 1.0 * CE over [true + 63 negatives], score = fp . z (identical in ranking to fp_ll since
  sum softplus(z) is candidate independent). Negatives: training structures only (val structures excluded), formula mass
  within +-10 ppm (nearest +-63 mass neighbours if sparse), fresh each step, identical-fingerprint negatives masked.
- Deviation: the 7.2 h training budget was hit at step 80,333 of 84,300 (28.6 of 30 epochs; cosine LR ~0 but not
  finished). Throughput 3.5 it/s = same as baseline, i.e. the loss costs no speed. Wall time 7.18 h training,
  7.56 h incl. eval.
- Eval (one code path for all models): 1,738 holdout molecules (those with usable spectra), pool = full PubChem within
  +-10 ppm of the median neutral mass (median 7,110 candidates; much harder than the public 95-candidate figure), salts
  removed, candidate_exclude + class-3 Tc<0.7 filter as in the pipeline, true structure added. Rank of true structure,
  ties half. Score `ll` = pipeline fingerprint log-likelihood of mean probabilities; `dot` = fp . mean logit.

## Holdout retrieval (all molecules)
| model | score | MRR@25 | top1 | top5 | top25 |
|---|---|---|---|---|---|
| fpnet2 (BCE, seed 0) | ll | 0.4208 | 0.309 | 0.565 | 0.712 |
| fpnet2_s1 | ll | 0.4122 | 0.302 | 0.551 | 0.714 |
| fpnet2_s2 | ll | 0.4082 | 0.300 | 0.540 | 0.708 |
| 3-seed ensemble | ll | 0.4302 | 0.319 | 0.567 | 0.733 |
| **fpnet3_ret (retrieval loss)** | ll | 0.2838 | 0.174 | 0.406 | 0.695 |
| fpnet3_ret | dot | 0.2932 | 0.178 | 0.422 | 0.703 |
| fpnet3 last epoch | dot | 0.2827 | 0.164 | 0.418 | 0.699 |

Paired bootstrap (2000 resamples over molecules) new minus fpnet2: MRR@25 -0.137 [-0.156, -0.118] (ll),
-0.128 [-0.147, -0.110] (dot); top1 -0.135 [-0.158, -0.111]. Seed-to-seed spread of the baseline is only ~0.01 MRR, so
the drop is far outside noise. Per source (ll MRR@25, fpnet2 -> fpnet3_ret): e180 0.481 -> 0.308, np_ex 0.349 -> 0.174,
public 0.384 -> 0.297. Full per-source/per-class tables: `kaggle_pkg/out_ablation_b/{base,ret}/retrieval_summary.md`.

## Training curves (log in `out_ablation_b/ret/casmi26-train-fpnet-ret.log`)
Val retrieval proxy (true vs 63 same-mass library structures) rose to 0.697 top-1 by epoch 14 and then plateaued, while
the val retrieval CE rose steadily from 1.35 (epoch 6) to 2.07 (train CE fell to 0.25): overfitting to the training
structure set. Crucially the BCE side collapsed: val BCE 0.169 and Tanimoto 0.198 at the end versus 0.0545 / 0.413 for the
baseline. With raw dot-product scores the CE can be minimised by logits that are badly calibrated per bit; the mean-over-bits
BCE (weight 1, ~0.04 scale) is far too weak to anchor them. The fingerprint is therefore a worse description of the
spectrum, and that hurts retrieval against PubChem isomers.

## Why it likely failed / what to try (not run)
1. BCE weight far too small relative to CE (BCE is a mean over 2048 bits). Try w_bce 20-100 (or sum over bits), or CE
   weight 0.05-0.1; check val BCE/Tanimoto stay near 0.055 / 0.41 while retrieval improves.
2. Negatives are training structures only: the net learns to tell training-style structures from the test-like ones and
   memorises (val CE rising). Use PubChem / COCONUT / LOTUS same-mass negatives (excluding holdout ik14) so negatives
   resemble the eval pool; this needs a precomputed fingerprint bank (data-build kernel output).
3. Cheaper than a full retrain: fine-tune `fpnet2.pt` for a few epochs with a small CE weight and a low LR, evaluating
   with `ret_eval.py` after each epoch (add `--init` to fp_model3.py).
4. Possibly a learnable temperature / L2-normalised logits for the CE.
Only after a variant beats fpnet2 on `ret_eval.py` (paired CI > 0) is the pipeline follow-up worth doing (replace
`fpnet2*.pt` in first stage, refit ranker/stage2). Until then no pipeline change is justified.
