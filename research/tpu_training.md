# PeakFormer on Kaggle TPU (second model in parallel with the GPU run)

Status 2026-11-09: TPU trainer written and pushed as a DRY_RUN kernel; results below.

## What Kaggle offers (checked 2026-11-09)

* Accelerator: **TPU v5e-8** (8 chips x 16 GB HBM, ~197 bf16 TFLOP/s per chip).
  `kernel-metadata.json`: `"enable_tpu": true, "enable_gpu": false, "machine_shape": "TpuV5E8"`.
  (The kagglesdk docstring still lists `Tpu1VmV38`, but every recently-run public TPU kernel that was checked
  reports `TpuV5E8`, e.g. artgor/torchtpu-tetraminx-transformer-training, lomnafsk/ntl-tpu-probe-5.)
* Image `gcr.io/kaggle-private-byod/python-tpuvm`: ships torch + **torch_xla**, jax and libtpu. Google's newer
  TorchTPU backend (`torch_tpu`) is pip-installed (it needs internet, which this kernel does not have).
* Quota: 20 h/week of TPU (separate from the 30 h of GPU); session limit 9 h. TPU kernels can sit in QUEUED a while.

## Framework path: PyTorch/XLA (torch_xla), not JAX

torch_xla is preinstalled, so the existing PeakFormer module is reused. No JAX rewrite and no weight conversion
step: the TPU model *is* a PeakFormer (subclass), so the state_dict keys are the same by construction and
`fp_model2.load_model2('fpnet2_tpu.pt')` loads the weights on CPU unchanged.

Files:
* `scripts/baseline/fp_model2_tpu.py` (also in dataset `homeshwarrao/casmi26-baseline-artifacts` `code/`)
* `kaggle_pkg/train_tpu/train-fpnet2-tpu.py` + `kernel-metadata.json` -> kernel `homeshwarrao/casmi26-train-fpnet2-tpu`
  (private, TPU v5e-8, internet off, same datasets + competition as the GPU kernel)
* `fp_model2.py` and `kaggle_pkg/train_gpu/` were not modified.

XLA-specific changes vs fp_model2.py (the training recipe is otherwise identical: data, cap 8, augmentation, BCE,
warm-up 1000 + cosine, clip 1.0, AdamW wd 0.01, val split logic, virtual epochs, time guard):

| GPU trainer | TPU trainer | why |
|---|---|---|
| nn.TransformerEncoder forward with src_key_padding_mask | `PeakFormerTPU.forward`: same parameters, explicit attention (in_proj -> softmax(QK^T/sqrt(d)+mask) -> out_proj), norm-first block maths | avoids the fast path / nested tensors / MHA dispatch under XLA; mask is an additive -1e9 bias (CLS never masked) |
| last partial batch of a pass | full batches only (remainder dropped, reshuffled every pass) | static shapes -> one compiled graph |
| permutation on GPU, sliced each step | permutation on host, the [bs] int32 index vector is sent per step | slicing a device tensor at varying offsets would recompile |
| torch.optim.AdamW + GradScaler, fp16 autocast | `AdamWX` (identical maths) with [lr, bias corrections] passed as one device tensor; bf16 autocast, no scaler | per-step Python lr values would risk recompiles; bf16 needs no loss scaling |
| validation on GPU in 2048 chunks (last chunk ragged) | fixed 2048-row chunks (padded), metrics on CPU | static shapes |
| ckpt.pt | ckpt_tpu.pt (incl. AdamWX state and XLA RNG) | never confused with the GPU run's checkpoint |
| seed 0 | seed 1 | second, decorrelated ensemble member |
| — | `--spmd 1`: data parallel over all 8 chips (torch_xla SPMD, batch sharded on dim 0; `--bs` is global) | optional |

Local CPU equivalence checks (small config): PeakFormerTPU vs PeakFormer forward max |diff| 3.6e-7 (eval and
train mode with dropout off); AdamWX vs torch.optim.AdamW after 3 steps max param |diff| 2e-6.

The dry run additionally checks on the TPU: (a) sinusoidal m/z features computed by the TPU vs CPU (TPU `sin` of
large arguments -- the 1 mDa wavelength band reaches ~1e7 rad -- could have different range reduction), and
(b) predictions of the saved dry-run weights reloaded with `fp_model2.load_model2` on CPU vs TPU predictions.

## Dry-run results

**Not measured yet.** Version 1 (DRY_RUN=True) was pushed at 17:39 local time. It was still `QUEUED` at 18:17,
waiting for a free v5e-8, and never started inside the 30-minute monitoring window. It was left in the queue and
will run when a TPU frees up (about 25-35 min of TPU quota). To read the results:

```
kaggle kernels status homeshwarrao/casmi26-train-fpnet2-tpu
kaggle kernels output homeshwarrao/casmi26-train-fpnet2-tpu -p kaggle_pkg/out_tpu_dry
grep -E "versions|torch_xla|first step|DRY RUN|DRYRUN_RESULT|CHECK|Traceback|Error" kaggle_pkg/out_tpu_dry/*.log
```

The dry run times 3 configs, each in its own process, at 200 steps after a 20-step warm-up/compile:
(1 chip, bs 512), (SPMD 8 chips, bs 512), (SPMD 8 chips, bs 2048, lr 1e-3). Lines to check:
* `compiles before timing X, after Y`: X must equal Y. Otherwise something recompiles every step and the
  speed figure is meaningless.
* `DRY RUN: ... ms/step`: compare with the T4's 266 ms/step at bs 512 (12.5 min per pass at bs 512).
* `CHECK sinus`: should be about 1e-6 in every band. A large error in the shortest-wavelength bands means the
  TPU's sin range reduction differs from the CPU's. In that case the TPU-trained weights would see
  different features at CPU inference.
* `CHECK load_model2`: with bf16 on the TPU and fp32 on the CPU, mean |dp| should be about 1e-3 and bit
  agreement at least 0.99.

Expected (unverified) speed: one v5e chip has about 3x the bf16 matmul throughput of a T4 at fp16. A 13M-param
model at bs 512 with 65 tokens is small for a TPU, so per-step overhead (host->device index transfer, graph
dispatch) may dominate. SPMD over 8 chips only pays off with a larger global batch.

## Recommendation for the full run (to confirm against the dry-run numbers)

1. If the dry run shows no recompiles and the CHECK lines pass, pick the fastest config whose projected epoch time
   lets 30 epochs (or the most epochs that fit) finish in the 7.3 h budget:
   * 1-chip bs 512 is the lowest-risk choice (same recipe as the GPU run). Use it if it is at least as fast as the T4.
   * Otherwise use SPMD bs 2048, lr 1e-3. Each epoch is then 4x fewer steps. Keep `--epochs 30` and compare
     val Tanimoto with the GPU run's epochs.
2. Set `DRY_RUN = False` and TRAIN_ARGS to the chosen config (keep `--seed 1`). Push, then resume with RESUME=True by
   attaching the previous version's output (`ckpt_tpu.pt`) if 30 epochs do not fit in one session.
3. Output `/kaggle/working/fpnet2_tpu.pt`: `fp_model2.load_model2` loads it directly, and it can be averaged with
   the GPU model's probabilities in fp_features.py.

Fallbacks if torch_xla misbehaves: run with `--bf16 0` (fp32; XLA's default matmul precision on TPU is bf16
anyway), or `--spmd 0`. A JAX rewrite is not needed unless torch_xla is missing from the image. jax is
also present, but the converter would then need to map Flax params onto the PeakFormer keys listed above.
