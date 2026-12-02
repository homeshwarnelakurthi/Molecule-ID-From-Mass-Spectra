ik14 keys (one per line) of the holdout stage-2 top-300 candidates plus the holdout answers.
Built from kaggle_pkg/out_holdout_eval_pf2/stage2_feats_top300.parquet and data/holdout/solution_meta.csv
(see research/popularity_prior.md). Only used by homeshwarrao/casmi26-pubchem-pop to export the exact PubChem
counts for these keys (pubchem_pop_keys.parquet) for the local popularity-prior CV; not a pipeline input.
