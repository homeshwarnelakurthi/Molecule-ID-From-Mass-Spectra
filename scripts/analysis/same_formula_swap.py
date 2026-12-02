"""Replay same-formula rank-1 swaps against the saved s3 out-of-fold ranking."""

import argparse
import json
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, rdBase
from rdkit.Chem.rdMolDescriptors import CalcMolFormula
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


SUFFIX = "stage2_frag_analog_fwd_pop_s3"
KEY_COLUMNS = ["molecule_id", "ik14"]
EVIDENCE = (
    "frag_ei", "frag_top10", "frag_score", "an_tc_w", "lib_max",
    "fp_ll", "model_score", "abs_ppm",
)
THRESHOLDS = (0.0, 0.025, 0.05, 0.10, 0.15, 0.20)


def load_tables(root):
    evaluation = root / "kaggle_pkg/out_holdout_eval_s3"
    ranking = pd.read_csv(evaluation / f"oof_{SUFFIX}.csv").set_index("molecule_id")
    metadata = pd.read_csv(evaluation / f"per_molecule_{SUFFIX}.csv").set_index("molecule_id")
    solution = pd.read_csv(root / "data/holdout/solution.csv").set_index("molecule_id")
    if (not metadata.index.is_unique or not ranking.index.is_unique
            or set(metadata.index) != set(ranking.index)):
        raise ValueError("Expected exactly one baseline list per validation molecule")
    if metadata["ik14"].duplicated().any():
        raise ValueError("Expected one draw per validation structure")

    features = pd.read_parquet(
        evaluation / "stage2_feats_top300.parquet", columns=KEY_COLUMNS + list(EVIDENCE[:4])
    )
    first = pd.read_parquet(
        evaluation / "feats_holdout_pc_fp_oof.parquet",
        columns=KEY_COLUMNS + list(EVIDENCE[4:]) + ["mol_lib_best"],
    )
    first = first.sort_values("model_score", ascending=False).drop_duplicates(KEY_COLUMNS)
    features = features.drop_duplicates(KEY_COLUMNS).merge(
        first, on=KEY_COLUMNS, how="outer", validate="one_to_one"
    ).set_index(KEY_COLUMNS).sort_index()
    return ranking, metadata, solution, features


def direct_scores(root):
    directory = root / "kaggle_pkg/out_fwd_holdout_150"
    keys = KEY_COLUMNS + ["spectrum_id"]
    frames = []
    for name, column in (
        ("fwd_holdout_top150_pairs.parquet", "ice"),
        ("fwd_gl_holdout_top150_pairs.parquet", "glacier"),
    ):
        frame = pd.read_parquet(
            directory / name, columns=keys + ["proxy", "ce_missing", "fwd_cos"]
        )
        frame = frame.loc[~frame.proxy & ~frame.ce_missing, keys + ["fwd_cos"]].dropna()
        frames.append(frame.groupby(keys).fwd_cos.mean().rename(column))
    return pd.concat(frames, axis=1, join="inner").sort_index()


def build_pairs(ranking, metadata, solution, features, direct, official_key):
    keys = lru_cache(maxsize=None)(official_key)

    @lru_cache(maxsize=None)
    def formula(smiles):
        mol = Chem.MolFromSmiles(smiles)
        return CalcMolFormula(mol) if mol is not None else None

    rows = []
    covered_molecules = set(direct.index.get_level_values("molecule_id"))
    for mid, prediction in ranking.smiles.items():
        if mid not in covered_molecules:
            continue
        candidates = prediction.split(";")[:5]
        leader_formula = formula(candidates[0])
        if not leader_formula:
            continue
        challenger_ranks = [
            rank for rank in range(2, len(candidates) + 1)
            if formula(candidates[rank - 1]) == leader_formula
        ]
        if not challenger_ranks:
            continue
        leader = keys(candidates[0])
        if not leader or (mid, leader) not in direct.index:
            continue

        leader_scores = direct.loc[(mid, leader), :]
        accepted = {keys(smiles) for smiles in solution.at[mid, "smiles"].split(",")}
        accepted.discard(None)
        baseline_rr = metadata.at[mid, "rr"]
        baseline_rank = round(1 / baseline_rr) if baseline_rr else None
        leader_correct = leader in accepted
        if leader_correct != (baseline_rank == 1):
            raise ValueError(f"Official identity disagrees with baseline at {mid}")
        leader_features = features.loc[(mid, leader), :] if (mid, leader) in features.index else {}
        for rank in challenger_ranks:
            challenger = keys(candidates[rank - 1])
            if not challenger or challenger == leader or (mid, challenger) not in direct.index:
                continue
            shared = leader_scores.add_suffix("_leader").join(
                direct.loc[(mid, challenger), :].add_suffix("_challenger"), how="inner"
            )
            if shared.empty:
                continue
            challenger_correct = challenger in accepted
            if challenger_correct and (baseline_rank is None or baseline_rank > rank):
                raise ValueError(f"Official identity disagrees with baseline at {mid} rank {rank}")

            swapped_rank = baseline_rank
            if challenger_correct:
                swapped_rank = 1
            elif leader_correct:
                swapped_rank = next(
                    (position for position in range(2, rank)
                     if keys(candidates[position - 1]) in accepted),
                    rank,
                )
            delta = (1 / swapped_rank if swapped_rank else 0) - baseline_rr
            row = {
                "molecule_id": mid,
                "rank": rank,
                "delta": delta,
                "promoted": challenger_correct and not leader_correct,
                "displaced": leader_correct and not challenger_correct,
                "outcome": int(challenger_correct) if challenger_correct != leader_correct else 2,
                "matched_spectra": len(shared),
                "rank_distance": 1 - 1 / rank,
                "leader_library": leader_features.get("lib_max", np.nan),
                "leader_library_best": leader_features.get("mol_lib_best", np.nan),
            }
            for model in ("ice", "glacier"):
                diff = shared[f"{model}_challenger"] - shared[f"{model}_leader"]
                row[f"{model}_median_delta"] = float(diff.median())
                row[f"{model}_positive_fraction"] = float((diff > 0).mean())
            challenger_features = (
                features.loc[(mid, challenger), :] if (mid, challenger) in features.index else {}
            )
            for column in EVIDENCE:
                row[f"delta_{column}"] = (
                    challenger_features.get(column, np.nan) - leader_features.get(column, np.nan)
                )
            rows.append(row)
    if not rows:
        raise ValueError("No pairs have shared direct forward scores")
    return pd.DataFrame(rows)


def pick(pairs, value, threshold):
    return (
        pairs.loc[pairs[value] >= threshold]
        .sort_values([value, "rank"], ascending=[False, True], kind="stable")
        .drop_duplicates("molecule_id")
        .set_index("molecule_id")
    )


def expected_gain(training, evaluation, columns):
    model = make_pipeline(
        SimpleImputer(strategy="median", add_indicator=True),
        StandardScaler(),
        LogisticRegression(C=0.2, max_iter=1000),
    )
    weight = 1.0 / training.groupby("molecule_id").rank_distance.transform("size")
    model.fit(training[columns], training.outcome, logisticregression__sample_weight=weight)
    probabilities = pd.DataFrame(model.predict_proba(evaluation[columns]), columns=model.classes_)
    return evaluation.assign(
        expected_gain=(probabilities[1] - probabilities[0]).to_numpy() * evaluation.rank_distance
    )


def attached_deltas(metadata, swaps):
    return metadata[["sim_class", "source", "rr"]].join(swaps.delta).fillna({"delta": 0.0})


def weighted(table, weights, column="delta"):
    return float(sum(weights[c] * table.loc[table.sim_class == c, column].mean() for c in weights))


def train_policy(pairs, metadata, weights):
    dev = metadata.loc[metadata.split == "dev"]
    lockbox = metadata.loc[metadata.split == "lockbox"]
    development_pairs = pairs.loc[pairs.molecule_id.isin(dev.index)]
    lockbox_pairs = pairs.loc[pairs.molecule_id.isin(lockbox.index)]
    excluded = {"molecule_id", "rank", "delta", "promoted", "displaced", "outcome"}
    columns = [c for c in pairs.columns if c not in excluded]
    predictions = []
    for fold in sorted(dev.fold.unique()):
        held = development_pairs.molecule_id.isin(dev.index[dev.fold == fold])
        if held.any():
            predictions.append(expected_gain(development_pairs.loc[~held], development_pairs.loc[held], columns))
    development_predictions = pd.concat(predictions)
    thresholds = []
    for threshold in THRESHOLDS:
        swaps = pick(development_predictions, "expected_gain", threshold)
        deltas = attached_deltas(dev, swaps)
        np_delta = weighted(deltas.loc[deltas.source == "np_ex"], weights)
        if len(swaps) >= 10 and np_delta >= 0:
            thresholds.append((weighted(deltas, weights), threshold))
    if not thresholds:
        return None, pick(development_predictions, "expected_gain", float("inf"))
    _, threshold = max(thresholds)
    held_predictions = expected_gain(development_pairs, lockbox_pairs, columns)
    return threshold, pd.concat([
        pick(development_predictions, "expected_gain", threshold),
        pick(held_predictions, "expected_gain", threshold),
    ])


def summarize(metadata, swaps, weights, bootstrap):
    table = attached_deltas(metadata, swaps)
    rng = np.random.default_rng(20261202)
    draws = np.zeros(bootstrap)
    for sim_class, weight in weights.items():
        values = table.loc[table.sim_class == sim_class, "delta"].to_numpy()
        draws += weight * rng.choice(values, size=(bootstrap, len(values))).mean(axis=1)
    lower, upper = np.quantile(draws, [0.025, 0.975])
    selected = swaps.loc[swaps.index.intersection(metadata.index)]
    return {
        "n": len(table),
        "baseline_weighted_mrr": weighted(table, weights, "rr"),
        "swaps": len(selected),
        "correct_promotions": int(selected.promoted.sum()),
        "correct_leaders_displaced": int(selected.displaced.sum()),
        "weighted_delta": weighted(table, weights),
        "paired_95_ci": [float(lower), float(upper)],
        "np_example_weighted_delta": weighted(table.loc[table.source == "np_ex"], weights),
        "per_class_delta": table.groupby("sim_class").delta.mean().to_dict(),
    }


def opportunity(metadata, pairs, weights):
    candidates = pairs.loc[pairs.molecule_id.isin(metadata.index)]
    best = pick(candidates.loc[candidates.delta > 0], "delta", 0.0)
    return {
        "eligible_molecules": int(candidates.molecule_id.nunique()),
        "correct_leaders_at_risk": int(candidates.loc[candidates.displaced, "molecule_id"].nunique()),
        "correct_challengers_available": len(best),
        "oracle_weighted_delta": weighted(attached_deltas(metadata, best), weights),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("--bootstrap", type=int, default=5000)
    args = parser.parse_args()
    if rdBase.rdkitVersion != "2026.03.3":
        raise RuntimeError(f"Use metric RDKit 2026.03.3, found {rdBase.rdkitVersion}")
    sys.path.insert(0, str(args.project / "scripts/baseline"))
    from dedup_study import W, key

    ranking, metadata, solution, features = load_tables(args.project)
    direct = direct_scores(args.project)
    print("Preparing shared-spectrum pairs", file=sys.stderr, flush=True)
    pairs = build_pairs(ranking, metadata, solution, features, direct, key)
    print(f"Prepared {len(pairs)} pairs from {pairs.molecule_id.nunique()} molecules", file=sys.stderr, flush=True)
    pairs["agreement"] = pairs[["ice_median_delta", "glacier_median_delta"]].min(axis=1)
    agreement = pick(pairs, "agreement", 0.03)
    threshold, learned = train_policy(pairs, metadata, W)
    report = {
        "eligible_pairs": len(pairs),
        "eligible_molecules": int(pairs.molecule_id.nunique()),
        "agreement_threshold": 0.03,
        "learned_threshold": threshold,
        "opportunity": {
            split: opportunity(
                metadata if split == "full" else metadata.loc[metadata.split == split], pairs, W
            )
            for split in ("dev", "lockbox", "full")
        },
    }
    for label, swaps in (("agreement", agreement), ("learned", learned)):
        report[label] = {
            split: summarize(
                metadata if split == "full" else metadata.loc[metadata.split == split],
                swaps, W, args.bootstrap,
            )
            for split in ("dev", "lockbox", "full")
        }
        full, lockbox = report[label]["full"], report[label]["lockbox"]
        report[label]["passed_advance_gate"] = bool(
            full["paired_95_ci"][0] > 0
            and full["np_example_weighted_delta"] >= 0
            and lockbox["weighted_delta"] > 0
        )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
