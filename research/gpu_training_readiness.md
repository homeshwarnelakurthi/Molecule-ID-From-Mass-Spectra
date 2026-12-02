# GPU training readiness: PeakFormer (fp_model2) on Kaggle T4

Date: 2026-11-09. Status: **ready to launch**. Only the dry run was executed; the full run has NOT been started.

## 1. Code changes

### `scripts/baseline/fp_model2.py` (copied to `kaggle_pkg/artifacts/code/`, dataset version published, 20,656 B)
The architecture, `load_model2` and `predict_spectra` are unchanged. The only model-side edit is
`nn.TransformerEncoder(..., enable_nested_tensor=False)`. It removes the norm_first warning and does not
change the state_dict. Old `fpnet2.pt` files still load (verified with `data/work/smoke/fpnet2.pt`).

| feature | flag | notes |
|---|---|---|
| progress log | `--log-every 100` (also at steps 1/10/50) | step, epoch fraction, loss, lr, it/s, epoch ETA, run ETA, elapsed; flushed. Loss is accumulated on the GPU, with no `.item()` sync per step |
| dry run | `--dry-run N` | trains N steps and drops the first ~20 as warm-up. Prints it/s, ms/step, samples/s, peak GPU memory, validation and checkpoint cost, pass/epoch/full-run projection, how many steps fit in `--max-hours`, and a single `DRYRUN_RESULT` line, then exits. It writes no fpnet2 weights |
| virtual epochs | `--epoch-steps N` | validation, `fpnet2_last.pt`/`fpnet2.pt` and ckpt every N steps. `--epochs` counts these units. Data streams as consecutive passes (cap-resampled, shuffled) |
| checkpoint | `--ckpt-minutes 20` | `<out>/ckpt.pt` (atomic write) holds model, AdamW, GradScaler, numpy/torch/CUDA RNG, step, pass number, position within the pass permutation, best, total and args. Written periodically, at each epoch end and when the time guard fires. `ckpt.pt` also loads with `load_model2` |
| resume | `--resume <file\|dir\|auto>` | a directory is searched for `ckpt.pt`; `auto` uses `<out>/ckpt.pt` if it exists. The architecture is taken from the checkpoint |
| time guard | `--max-hours`, `--reserve-min 3` | checked after every step. On stop it validates the partial epoch (so best can update), saves last/best and writes the checkpoint |
| speed | | batches are pure GPU gathers from GPU-resident tensors. cudnn.benchmark and TF32 flags are set (TF32 is a no-op on a T4; fp16 autocast and GradScaler are used as before) |

### `kaggle_pkg/train_gpu/train-fpnet2.py`
- These constants sit at the top:
  - `DRY_RUN` (currently **True**)
  - `RESUME`
  - `TRAIN_ARGS` (full-run config)
  - `TRAIN_HOURS=7.3`
  - `SESSION_HOURS=8.6`
  - `DRY_CONFIGS`
  - `DRY_STEPS=200`
- Dry mode times every config in `DRY_CONFIGS`.
- Full mode with `RESUME=True` searches `/kaggle/input/**/ckpt.pt`, copies the first hit to `/kaggle/working/ckpt.pt` and runs with `--resume`. All outputs (`ckpt.pt`, `fpnet2.pt`, `fpnet2_last.pt`) go to `/kaggle/working`.
- `--max-hours` = min(7.3, 8.6 minus the time the runner has already used).
- The runner also prints `nvidia-smi`.
- To resume in a new session, attach the previous output (as a dataset made from the kernel output, or as a kernel source) and push again.

## 2. Local CPU smoke test (tag `data/work/smoke_fp2`: 12k spectra sampled read-only from holdout2)
- `--limit 2000 --dim 64 --layers 1 --bs 64 --dry-run 20`: OK (3.8 it/s on CPU).
- Run A ran 6 epochs × 15 steps without interruption. Run B used the same settings but was stopped by the time guard at step 65, then resumed with `--resume <dir>` and ran to step 90.
- **The final weights of A and B are bit-identical (max abs diff 0.0).** Periodic, epoch and time-guard checkpoints all worked.
- Total CPU used was about 3 min, with 2 threads.

## 3. Kaggle dry run (kernel version 2, Tesla T4, 2,145,214 spectra / 262,207 structures)
Setup before the first training step:
- RDKit install plus `build_library.py`: 99 s.
- `build_arrays` + `struct_fps` + GPU upload: about 70–80 s.

One data pass at cap 8 is 1,438,626 samples, which is 2,810 steps at bs 512.

| config | params | it/s | ms/step | samples/s | peak mem | 1 pass | 30 passes |
|---|---:|---:|---:|---:|---:|---:|---:|
| d384 L6 bs512 (current) | 12.97 M | **3.76** | 266 | 1,923 | 5.2 GiB | **12.5 min** | **6.26 h** |
| d384 L6 bs1024 | 12.97 M | 1.83 | 545 | 1,878 | 8.6 GiB | 12.8 min | 6.41 h |
| d256 L4 bs512 | 4.58 M | 8.40 | 119 | 4,299 | 3.3 GiB | 5.6 min | 2.80 h |

- Validation (20k spectra) takes 3 s and a checkpoint takes 0.2 s, so both are negligible.
- bs 1024 gives no throughput gain because the T4 is already compute-bound.
- At this speed an epoch should take 12.5 min. The cancelled run that logged nothing for 55 min was therefore not simply slow per step. It probably used the older code: the version on Kaggle predated the step logging, and its first log needed 100 steps. With the new code, progress shows up within about 2 minutes.
- The Kaggle machine reports **2× T4**. Only one GPU is used. DDP/DataParallel could roughly halve the wall time, but it is not implemented.

## 4. Recommended full run
Keep the model: **d=384, layers=6, bs=512, cap=8, lr 5e-4, `--epochs 30` (full passes, epoch-steps 0), `--ckpt-minutes 20`.** This is the current `TRAIN_ARGS`.

| item | time |
|---|---|
| projected training (30 passes, about 43 M samples) | 6.26 h |
| setup | about 3 min |
| total | **about 6.4 h** |
| margin before the 7.3 h guard | about 0.9 h |
| margin before the 9 h session limit | about 2.5 h |

- This is 30 effective epochs, well above the 15–20 target. The cosine schedule completes inside the budget.
- If the T4 runs about 15 % slower, the time guard stops the run cleanly at about 26 passes, saves best/last weights and leaves a checkpoint for resuming.
- Validation per pass is already every 12.5 min, so `--epoch-steps` is not needed. To get finer best-model selection, use `--epoch-steps 1405 --epochs 60` (same total steps and schedule).
- No shrinking is needed. d256/L4 (2.8 h for 30 passes, or about 75 passes in 7 h) is a fallback if the GPU quota gets tight or for a quick ablation.

To launch: in `kaggle_pkg/train_gpu/train-fpnet2.py` set `DRY_RUN = False`, then from that folder run
`kaggle kernels push -p .` **without `--timeout 600`**, because that flag caps the kernel at 10 minutes.
