# casmi26-fwd-models (team homi, private)

Offline forward-model runner for the CASMI 2026 re-ranker: ICEBERG 2.1 with the official MassSpecGym `msg_all`
weights (and the official MassSpecGym GLACIER checkpoint, not wired up yet). Positive mode, [M+H]+ / [M+Na]+.

* `fwd_predict.py` - `bootstrap()` + `predict(jobs) -> [(mz, inten), ...]`, and a resumable, time-budgeted CLI.
* `src/ms_pred` - unmodified ms-pred source (MIT), commit in MANIFEST.json.
* `shim/` - our own pure-PyTorch replacements for the parts of dgl / torch_scatter / pygmtools that inference uses
  (MIT, written from scratch; identical predictions to real dgl 2.2.1 on 60 test molecules).
* `ckpt/` - official checkpoints, byte-identical to the Dropbox downloads (URLs + sha256 in MANIFEST.json).
* `wheels/*.whl.fwd` - RDKit 2025.03.6 (+ anything the Kaggle image lacks) for `pip install --no-index --target`.
* `msg_ik14.txt` - InChIKey first blocks of all MassSpecGym 1.5 structures (msg_all saw all of them in training).
* `scripts/fwd_features.py` - copy of scripts/baseline/fwd_features.py (feature builder).

RDKit is pinned to 2025.03.6 because the fragment engine's kekulisation changed in later versions; the runner
installs it into its own `--target` directory and runs in a subprocess, so the caller keeps RDKit 2026.03.
