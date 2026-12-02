# Ablation C status log (scorer kit, leak-free cross-eval)

- 18:40 Kit pulled to `kit_src/` (sha256 of all .py/config match the kit's sha256.json; code read: no network, no external data, `external_paths: []`). v80 wrapper pulled to `v80_src/` (52 lines: alias patch + epochs 80).
- Local pandas is broken, so all data work (incl. evaluation) runs in Kaggle kernels.
- 18:45 Private dataset `homeshwarrao/casmi26-ablation-c-input` created (cand_top300 + mol_fold from ablation A, per_molecule.csv, s2_oof_scores.parquet, unmodified kit code).
- 18:50 Smoke test pushed: `homeshwarrao/casmi26-ablation-c-kit16` v1 (SMOKE=3).
- 18:57 Smoke v1 COMPLETE (9 min): strict overlap checks all 0; real variant keeps class-1 identities only (class-2/3 overlap 0); parity vs kit `Scorer` max |diff| 2e-6. Holdout kit-key == metric ik14 for only 95.8% of holdout SMILES (tautomer canonicalisation), so both keys are blocked. Featurisation ~90 SMILES/s on 4 CPUs.
- 19:05 Full runs pushed in parallel (no other kernels running): `casmi26-ablation-c-kit16` v2 (16 ep, budgets 1.0/1.0 h) and `casmi26-ablation-c-kit80` v1 (80 ep, patience 4, budgets 2.0/1.5 h, session guard 11 h). Both: variants strict (primary) + real.
- 11-25 Both full runs COMPLETE. kit16 2.7 h, kit80 3.7 h (featurising 731k SMILES took ~1.6 h each). Strict: all overlap counts 0 (train and kit-validation, by metric ik14, kit key and exclude_ik14_full). Kit diag MRR@25 (kit val): kit16 0.505, kit80 0.702 (best epoch 72, early stop at 76). Quick wMRR on the top-300 lists: model_score 0.333, kit16 0.082, kit80 0.129.
- Eval kernel `casmi26-ablation-c-eval` v1 pushed (CPU).
- 11-25 Eval v1 COMPLETE. NEGATIVE: kit16 0.082, kit80 0.129, ensemble 0.121 vs model_score 0.333 / final_score 0.380 on the top-300 lists. Best fusion vs final_score is the public leader-safe RRF at -0.003 [-0.005, -0.001]; z(ms)+0.5z(kit) +0.001 [-0.002, +0.005]. Report: research/ablation_scorer_kit_crosseval.md. No GPU kernels running.
