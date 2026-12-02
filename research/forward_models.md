# Forward spectrum models (structure → MS/MS) for isomer re-ranking

Date: 2026-11-09. This is desk research only: nothing was trained, pushed or committed.

**Tags.** **[V]** means verified this session from a primary source (repo README, paper, or the Kaggle dataset files). **[S]** means secondary or aggregator source. **[U]** means unverified: memory, inference, or my own estimate.

**Host rules that apply** (see discussion_synthesis.md §1.2):
- NIST, and anything trained on NIST, is banned. So are SIRIUS/CSI:FingerID and GrAFF-MS.
- Allowed: MassSpecGym (MSG) and models trained on it. ICEBERG-MSG and GLACIER-MSG are explicitly allowed [#749217], as is CFM-ID 4 [#743774].
- Prize winners need an OSS licence plus reproducible training code on permitted data for every weight.

---

## 1. Comparison table

| Model | Repo / licence | Released weights → training data | Training code | Adducts / polarity | CE handling | Speed | Published accuracy | Offline Kaggle install |
|---|---|---|---|---|---|---|---|---|
| **ICEBERG 2.1** (ms-pred) | [coleygroup/ms-pred](https://github.com/coleygroup/ms-pred), MIT [V] | `msg_all` and `msg_simulation` ckpts (Dropbox) are "open-source MassSpecGym-trained weights" [V]. NIST'20/23/26 ckpts are only sent on "email … with a proof of license" [V]. `msg_all` = "All source entries", so it **probably includes the MSG test fold** [U, inferred from README "full dataset"] | Yes: `run_scripts/iceberg/msg_all/run_all.sh`, `train_gen.py`. "Two GPUs with at least 24GB" [V] | Architecture supports [M+H]+, [M+Na]+, [M+K]+, [M−H2O+H]+, [M−2H2O+H]+, [M+NH3+H]+, [M−H]−, [M+Cl]−, [M−H2O−H]−, [M−CO2−H]− (bioRxiv 2025.05.28, NIST-trained version) [V]. That is **9 of our 10 test adducts; formate is missing**. The MSG ckpt only knows **[M+H]+ / [M+Na]+** because MSG contains only those [V via casmi26 README] | eV, 64-d sinusoidal encoding [V]. MSG missing CE stays "nan" [V] | T4 ~25–32 pred/s estimated; 79/s measured on an RTX 5090 [S: casmi26-iceberg README]. FIORA paper: 0.64 s per spectrum on CPU [V] | NIST'20 version: 46.0% MSG top-1 retrieval [V, bioRxiv]. MSG ckpt: 36.2% top-1 (lit. survey, "MSG in the Wild") [S] | Two ckpts (14.6 + 13.8 MB). DGL/torch_scatter replaced by pure-torch shims. Needs RDKit 2025.03.6 exactly [V] |
| **GLACIER** (ms-pred) | ms-pred MIT [V]. Paper arXiv [2606.29161](https://arxiv.org/abs/2606.29161) is CC BY-NC-ND (paper only) [V] | "We provide a checkpoint of GLACIER trained on the MassSpecGym dataset" [V]. NIST ckpts are on licence proof only [V] | Yes: `run_scripts/glacier/`. 2×24 GB GPUs [V] | MSG ckpt: [M+H]+ / [M+Na]+ positive [V via casmi26 README]. Whether the code supports wider adducts on retraining is [U] | CE input, 5 eV buckets in the casmi26 runner [S] | "~8-fold faster than" the two-stage model [V, abstract] | MSG top-1 retrieval 69.7% (70.0% with contrastive FT) vs prior SOTA 64.0% [V, abstract]. Likely a different and easier protocol than the 39.5% in our lit. survey; treat as not comparable [U] | 60.5 MB ckpt plus a LinSATNet shim [V] |
| **SCARF** (ms-pred) | MIT [V] | NPLIB1 support is "retiring" (legacy `iceberg_1.0` branch) [V]. No MSG ckpt is listed [V] | Yes [V] | [M+H]+ [U] | none/limited [U] | fast (formula-level) [U] | formula-level; below ICEBERG [S] | Easy, but no useful ckpt |
| **MARASON** (ms-pred) | MIT [V] | README: "trains … MARASON on NIST'20 and MassSpecGym" [V]. No public MSG ckpt is listed [V]. Retrieval-augmented: needs a reference library (pairs can be precomputed, `save-reference`) [V] | Yes: `run_scripts/marason/` [V] | as ICEBERG [U] | as ICEBERG [U] | slower than ICEBERG (adds retrieval) [U] | 28% vs 19% top-1 (NIST setting) [V, abstract] | No MSG ckpt, so retraining is required |
| **FIORA** | [BAMeScience/fiora](https://github.com/BAMeScience/fiora), MIT [V] | Paper: default model "trained on NIST'17 and MS-DIAL merged" (banned). **FIORA-OS trained on 80% of MSnLib, weights on GitHub** [V, Nat. Commun. 2025]. CLI: "By default, an open-source model is selected automatically" [V] | Yes: `fiora-train`; MSnLib download/preprocess scripts reproduce v1.0 [V] | [M+H]+, [M−H]−, [M]+, [M]− (OS). "Other adducts, such as [M+Na]+, are not supported" [V] | continuous eV 0–100. Stepped CE is predicted per step and merged [V] | **0.03 s/spectrum on A100, 0.92 s on CPU** [V] | Median cosine on its test split 0.81 (+) / 0.79 (−). CASMI16 0.77 vs ICEBERG 0.71 vs CFM-ID 0.70. CASMI22 0.29 vs 0.36 vs 0.38 [V; NIST-trained model, OS is "slightly" lower] | Python 3.10, pip with constraints. Small GNN [V]. Easy |
| **CFM-ID 4.x** | SourceForge, C++. Licence LGPL per host thread [S #741912]; not re-checked [U] | Pretrained ESI ± params. Host: trained on METLIN, ruled OK [S #743774] | Yes (C++ EM training), but slow [U] | [M+H]+, [M−H]− (separate models) [U] | low/med/high (10/20/40 eV) triplet [U] | **3.43 s/spectrum CPU** [V, FIORA paper] | below FIORA/ICEBERG except CASMI22 [V] | Docker or C++ build: hard offline. Precomputed spectra are possible |
| **3DMolMS** | [JosieHong/3DMolMS](https://github.com/JosieHong/3DMolMS). **CC BY-NC-SA 4.0** [V] (not OSI) | Docs: data = "Agilent DPCL…, NIST20…, MoNA…, Waters QTOF" [S, readthedocs] → banned | Yes: `molnet_engine.train()` [V] | [M+H]+, [M−H]−, [M+H−H2O]+, [M+Na]+, [M+2H]2+ [V] | numeric CE input [V] | fast (point cloud) [U] | cosine ~0.6–0.7 (NIST) [S] | `pip molnetpack`. Easy, but a 3D conformer is needed per candidate |
| **MassFormer** | [Roestlab/massformer](https://github.com/Roestlab/massformer), BSD-2 [V] | "All models except CFM were trained on NIST 2020"; only `demo.pkl` (MoNA, InChIKey split) is public [V] | Yes: `run_train_eval.py` [V] | [M+H]+, [M+H−H2O]+, [M+H−2H2O]+, [M+2H]2+, [M+H−NH3]+, [M+Na]+ [V] | NCE input, normalized [V] | fast (binned output) [U] | FlexMS on MSG: cosine 0.357 (best predictor) [V, arXiv 2602.22822] | Py3.8 / torch 1.12 / DGL+PyG. Painful [V] |
| **NEIMS** | google/deep-molecular-massspec, Apache [U] | Original: NIST EI (not MS/MS), so irrelevant. ms-pred ships a NEIMS FFN/GNN **baseline** retrainable on any data [V] | Yes, in ms-pred [V] | any (retrain) | covariate | very fast (FFN on fingerprint) [U] | FlexMS MSG cosine 0.354 [V] | trivial |
| **GrAFF-MS** | – | NIST-20 → **banned by host** [S #744343] | in ms-pred as a baseline [V] | – | none [V] | – | – | – |
| **FraGNNet** (TMLR 2025) | No public repo found (Roestlab/fragnnet → 404) [V] | [U] (likely NIST) | – | – | – | – | MSG simulation leaderboard: cosine 0.52, hit@1 46.6% [S, hyper.ai] | not usable |
| **2026 newcomers** | FlexMS (benchmark, not a model); SPARC "reference-guided test-time specialization" (arXiv 2609.35649); GLACIER (above) | SPARC: weights/licence not checked (429) [U] | – | – | – | – | – | – |

### Kaggle-hosted weights
`ahmedberatozer/casmi26-iceberg` and `casmi26-glacier` (Kaggle licence field: "other") [V, files read via kaggle CLI]:
- **Contents.** The packages contain:
  - an ms-pred subset at commit 708148c2a8eb, with the MIT LICENSE included;
  - re-saved checkpoints, "tensors bit-identical": ICEBERG `msg_all` gen.pt/inten.pt, and GLACIER `best.ckpt` (sha256 5a47cecca707d3ab…);
  - PyPI wheels: RDKit 2025.3.6 BSD, Lightning Apache, einops MIT;
  - pure-torch DGL / torch_scatter / LinSATNet shims, labelled "own code" but carrying **no licence**.
- **Provenance.** It traces cleanly to the official MSG weights, so the weights themselves are eligible.
- **The risk is the unlicensed shim/runner code**, which is an open question in thread #753662.
- **Mitigation.** Use the weights from the Dropbox link (or verify the sha256 against it) and write our own MIT runner/shims. That is ~300–500 lines [U].
- Their score definition is a mean entropy similarity over covered spectra, then `z(ranker)+0.5 z(ice)+0.5 z(gl)` on same-formula groups, top-N 60.

---

## 2. Eligibility verdicts

| Model | Verdict | Note |
|---|---|---|
| ICEBERG 2.1 MSG ckpt | **Eligible as-is** | host ruling #749217. Training code is in ms-pred and MSG is public. Positive mode [M+H]+/[M+Na]+ only |
| GLACIER MSG ckpt | **Eligible as-is** | same ruling. Same coverage limit |
| FIORA-OS (MSnLib-trained) | **Eligible as-is** [U: confirm the packaged default file is the OS model via `fiora-model-info`] | MIT; MSnLib is public; `fiora-train` reproduces it. The host lists "FIORA-OS" as allowed [S #751373]. The default NIST'17 model is **not** eligible |
| CFM-ID 4 | **Eligible as-is** (host ruling) | weak and slow. Public notebooks measured 0 to −0.018 |
| ICEBERG / GLACIER / MARASON retrained on train.parquet | **Eligible if retrained** | MARASON has no MSG ckpt; its reference library would be train.parquet |
| NEIMS-FFN / MassFormer arch retrained on train.parquet | **Eligible if retrained** | the MassFormer `demo.pkl` (MoNA) is technically eligible but weak |
| SCARF | Eligible if retrained (no current ckpt) | low value |
| 3DMolMS | **Not eligible** as released (NIST20). If retrained, the code is CC BY-NC-SA, which conflicts with the OSS winner licence [U: ask the host] | skip |
| MassFormer paper ckpts, FIORA default, ICEBERG/GLACIER NIST ckpts, GrAFF-MS, NEIMS-EI | **Not eligible** | NIST |
| FraGNNet | Not usable (no code found) | – |

---

## 3. Recommendation

### Step 1, now (≈1 day of work): our own MIT runner for the MSG ICEBERG + GLACIER weights, maximal coverage
- **Why first.**
  - These are the only forward scores with measured public-LB gains: +0.016 ICE, +0.009 GL, and +0.008 per coverage step [public_notebooks_analysis.md].
  - They are already allowed.
  - Re-implementing the runner removes the unlicensed-shim risk.
- **Coverage tricks.**
  - Relabel [M+NH4]+ and [M−H2O+H]+ spectra as [M+H]+ proxies (N1 proxy, +0.008).
  - Prioritize molecules without library matches.
- **Cost.**
  - ICEBERG: 400 mol × N=60 → ~786 condition groups × ≤60 = ~47k predictions, about **25–30 min on a T4** [S].
  - GLACIER: about the same or less [U].
  - Combined, budget ~45–60 min with N=60. A public run took 2h38m for the whole pipeline [S].
- **Caveat.** There is memorization risk: about 0 gain on non-MSG structures [#748524]. Validate on `msg_clean_proxy`.

### Step 2 (main investment): retrain ICEBERG 2.1 on train.parquet with the test adducts and negative mode
- **Why.** About 98% of wrong winners are same-formula isomers. Today the forward models are blind to every negative-mode spectrum and to [M+K]+/[M−2H2O+H]+. ICEBERG 2.1's code already handles 9 of the 10 test adducts [V]. Training also on timsTOF enveda-180 / np-examples teaches dense-spectrum, timsTOF-CE behaviour. MSG memorization also disappears as a confounder, because we control the split.
- **Data.**
  - Filter train.parquet to the 10 test adducts. Formate is unsupported, so either map it to [M−H]− for prediction or skip it.
  - Use the `|ppm|≤10` and dedup filters (eda_report §7), CE in eV, and hold out by IK14 the same way as `data/holdout/`.
  - Cap at ~4 spectra per (IK14, adduct, CE bucket).
- **Cost [U, my estimate].**
  - The NIST'20 reference point: ICEBERG-Score took 9.2 h on one A5000 for 25.5k molecules / 530k spectra [V].
  - Train.parquet has ~276k IK14. Subsample to ~60–80k NP-like plus all enveda structures.
  - The CPU fragment-DAG preprocessing takes "several hours, even parallelized" [V].
  - Gen + intensity models: ~25–40 T4-hours, i.e. 4–5 Kaggle sessions of 8.6 h with resume. Use T4×2 because the README asks for 2×24 GB; a T4 has 16 GB, so use a smaller batch with gradient accumulation [U].
  - Inference stays ~30 min / 400 mol × 60 candidates per model.
- **Alternative if GPU quota is tight: retrain FIORA on train.parquet** (`fiora-train`, single GPU, small GNN; probably ≤8 T4-h [U]). FIORA is also the fastest at inference (0.03 s/spectrum on GPU, so 400×60×~3 spectra ≈ 2 min on a T4 [U]). Two limits apply:
  - FIORA-OS supports only [M+H]+/[M−H]−/[M]±, and adding adduct types needs code changes [U].
  - Public notebooks saw FIORA-OS lose (negative-mode blend −0.014), though that was the off-the-shelf MSnLib model.

  **Cheap first probe:** run FIORA-OS as-is on [M−H]− only, as a ranker feature rather than a blend, on the holdout.

### Integration sketch (ranker features, never a raw blend that moves rank 1 alone)
```
for each test molecule m, candidate c in same-formula group (top-K=60 of current ranker):
    for each observed spectrum s of m (adduct a, CE e, polarity p):
        if model supports a (or proxy mapping a→[M+H]+ / [M-H]-):
            P = predict(c, a, bucket(e))          # cache by (c, a, ebucket); dedupe across spectra
            sim[s] = cosine_sqrt(P, s_clean)      # also entropy similarity; drop precursor ±1 Da, peaks > prec+2
    feats(c) = {fwd_<model>_mean, _max, _n_covered, _rank_in_group, _z_in_group,
                fwd_pos_mean, fwd_neg_mean, explained_intensity_frac}
→ add as LambdaRank features; missing = NaN + coverage flag.
```
- **Stage A.** Precompute nothing offline for test. Batch-predict unique (SMILES, adduct, CE bucket) jobs on the GPU in a subprocess with a time budget and per-chunk checkpointed output. Run molecules in priority order: no library hit first.
- **Stage B.** Use z-scores within the formula group, so the features are comparable across molecules.
- **Stage C.** Train the ranker on holdout molecules **not in MSG** for MSG weights, or on our own held-out IK14 for retrained weights, so that memorization does not inflate the feature's importance.

## Sources
- ms-pred README: https://github.com/coleygroup/ms-pred
- GLACIER arXiv: https://arxiv.org/abs/2606.29161
- ICEBERG 2.x (bioRxiv): https://www.biorxiv.org/content/10.1101/2025.05.28.656653v2.full
- FIORA paper: https://pmc.ncbi.nlm.nih.gov/articles/PMC11889238/
- FIORA repo: https://github.com/BAMeScience/fiora
- 3DMolMS: https://github.com/JosieHong/3DMolMS and https://3dmolms.readthedocs.io/en/stable/usage/msms_training.html
- MassFormer: https://github.com/Roestlab/massformer
- FlexMS: https://arxiv.org/html/2602.22822
- MARASON: https://arxiv.org/abs/2502.17874
- FraGNNet: https://arxiv.org/abs/2404.02360v2
- MSG simulation leaderboard (aggregator): https://hyper.ai/cn/sota/tasks/ms-ms-spectrum-simulation/benchmark/ms-ms-spectrum-simulation-on-massspecgym
- Kaggle `ahmedberatozer/casmi26-iceberg`, `casmi26-glacier` (LICENSE-NOTICE.txt and README.md fetched with the kaggle CLI)
