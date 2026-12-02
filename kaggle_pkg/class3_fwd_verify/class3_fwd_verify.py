"""Score the fixed class-3 holdout shortlist with official MassSpecGym checkpoints."""

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd


VARIANTS = ("strict", "medium", "all")
IDENTITY = ["molecule_id", "ik14"]
PAIR_KEYS = IDENTITY + ["spectrum_id"]
EXPECTED_ROSTER_SHA256 = "71469fb7330ec6638dffce35bab5288bdfbe5133be2d91ccc5c687bbcc437fae"


def aggregate_generated(generated, metadata):
    """Reproduce gate2_prep's generation score without using answer labels."""
    novelty = generated.molecule_id.map(metadata.sim_class)
    if novelty.isna().any():
        raise ValueError("Generator output contains IDs outside the holdout")
    generated = generated.loc[(novelty == 3) | (generated.variant == "lenient")].copy()
    generated.loc[novelty != 3, "variant"] = "all"
    generated["steps"] = generated["mod"].str.count(r"[+-]")
    generated["lib_s"] = np.where(generated.kind == "lib", generated.seed_score, 0.0)
    pool = generated.groupby(IDENTITY[:1] + ["variant", "ik14"], as_index=False).agg(
        smiles=("smiles", "first"), fp_ll=("fp_ll", "max"), n_seed=("seed", "nunique"),
        lib_s=("lib_s", "max"), steps=("steps", "min"),
    )
    pool["gen_score"] = pool.fp_ll + 20 * np.log1p(pool.n_seed) + 120 * pool.lib_s - 10 * (pool.steps - 1)
    return pool


def shortlist(pool):
    roster = pool.loc[pool.variant.isin(VARIANTS)].sort_values(
        ["variant", "molecule_id", "gen_score", "ik14"], ascending=[True, True, False, True]
    )
    roster = roster.groupby(["variant", "molecule_id"], sort=False).head(12).copy()
    roster["gen_rank"] = roster.groupby(["variant", "molecule_id"], sort=False).cumcount() + 1
    return roster[["variant", "molecule_id", "ik14", "smiles", "gen_rank"]].reset_index(drop=True)


def roster_hash(roster):
    csv = roster.to_csv(index=False, lineterminator="\n")
    return hashlib.sha256(csv.encode("utf-8")).hexdigest()


def mounted(root, package, relative):
    name = Path(relative).name
    suffix = tuple(Path(relative).parts)
    matches = [
        p for p in root.rglob(name)
        if package in p.parts and p.parts[-len(suffix):] == suffix and p.is_file()
    ]
    if len(matches) != 1:
        raise FileNotFoundError(f"Expected one {package}/{relative} under {root}, found {matches}")
    return matches[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("/kaggle/input"))
    parser.add_argument("--output", type=Path, default=Path("/kaggle/working"))
    parser.add_argument("--work", type=Path, default=Path("/tmp/class3-fwd-verify"))
    parser.add_argument("--project", type=Path, help="Use local project inputs, only with --prepare-only")
    parser.add_argument("--prepare-only", action="store_true", help="Build the candidate and job lists on CPU")
    args = parser.parse_args()
    if args.project and not args.prepare_only:
        parser.error("Use Kaggle GPU for model prediction")
    args.output.mkdir(parents=True, exist_ok=True)

    if args.project:
        root = args.project
        holdout = root / "data/holdout"
        generated_path = root / "kaggle_pkg_analog/out_v2/gen_all.parquet"
        fwd = root / "kaggle_pkg/fwd_models"
        baseline = root / "scripts/baseline"
    else:
        holdout = mounted(args.input, "casmi26-holdout", "solution_meta.csv").parent
        generated_path = mounted(args.input, "casmi26-analog-holdout", "gen_all.parquet")
        fwd = mounted(args.input, "casmi26-fwd-models", "fwd_predict.py").parent
        baseline = mounted(args.input, "casmi26-baseline-artifacts", "code/features.py").parent
        os.environ["CASMI_ROOT"] = str(args.work / "project")

    sys.path[:0] = [str(fwd / "scripts"), str(baseline)]
    from fwd_features import build_jobs, build_queries, run_predictions, score

    metadata = pd.read_csv(holdout / "solution_meta.csv", usecols=["molecule_id", "sim_class"]).set_index("molecule_id")
    generated = pd.read_parquet(generated_path, columns=[
        "molecule_id", "variant", "ik14", "smiles", "fp_ll", "mod", "kind", "seed_score", "seed",
    ])
    roster = shortlist(aggregate_generated(generated, metadata))
    if roster.empty or roster.smiles.isna().any() or set(roster.variant) != set(VARIANTS):
        raise ValueError("Expected nonempty strict, medium, and control shortlists")
    fingerprint = roster_hash(roster)
    if fingerprint != EXPECTED_ROSTER_SHA256:
        raise ValueError(f"Candidate roster drifted from the frozen study: {fingerprint}")
    candidates = roster.drop_duplicates(IDENTITY).rename(columns={"gen_rank": "first_rank"})

    queries = build_queries(
        pd.read_parquet(holdout / "test.parquet"), candidates.molecule_id.unique(), True, 35.0
    )
    # Both official checkpoints cover direct [M+H]+. GLACIER lacks native [M+Na]+.
    queries = queries.loc[~queries.proxy & ~queries.ce_missing & (queries.p_adduct == "[M+H]+")]
    jobs, count = build_jobs(candidates, queries, candidates.molecule_id.drop_duplicates().tolist())
    if not len(jobs):
        raise ValueError("No native shared-adduct jobs")
    receipt = {
        "roster_sha256": fingerprint,
        "rows_by_variant": roster.groupby("variant").size().to_dict(),
        "unique_candidates": len(candidates),
        "covered_molecules": int(queries.molecule_id.nunique()),
        "jobs": len(jobs),
        "candidate_conditions_before_dedup": count,
        "prepare_only": args.prepare_only,
    }
    print(json.dumps(receipt, indent=2), flush=True)
    if args.prepare_only:
        return

    frames = []
    for model in ("iceberg", "glacier"):
        options = SimpleNamespace(
            work=args.work / model, fwd_pkg=fwd, python=sys.executable, site=str(args.work / "site"),
            budget=4500, chunk=2000, bs=64, device="cuda", any_rdkit=False, model=model,
        )
        predicted, stats = run_predictions(jobs, options)
        if len(predicted) != len(jobs) or set(predicted.job_id) != set(jobs.job_id):
            raise RuntimeError(f"{model}: incomplete prediction run ({len(predicted)}/{len(jobs)})")
        pairs = score(candidates, queries, jobs, predicted)
        if pairs.empty:
            raise RuntimeError(f"{model}: no candidates scored")
        frames.append(pairs[PAIR_KEYS + ["fwd_cos"]].rename(columns={"fwd_cos": model}))
        receipt[model] = {"scored_pairs": len(pairs), "runtime": stats}

    shared = frames[0].merge(frames[1], on=PAIR_KEYS, how="inner", validate="one_to_one")
    if shared.empty:
        raise RuntimeError("The checkpoints returned no shared scored spectra")
    shared.to_parquet(args.output / "class3_fwd_scores.parquet", index=False)
    receipt["shared_scored_pairs"] = len(shared)
    (args.output / "class3_fwd_run.json").write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    print(json.dumps(receipt, indent=2), flush=True)


if __name__ == "__main__":
    main()
