"""Replay Engine 2 reciprocal rank fusion using saved holdout lists. Local CPU only."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import os
import pickle
import sys
from pathlib import Path

for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np
import pandas as pd


SHARES = {1: 0.28, 2: 0.20, 3: 0.52}
SUFFIX = "stage2_frag_analog_fwd_pop_s3"


def init_worker(project):
    global metric
    sys.path.insert(0, str(project / "scripts"))
    import casmi_metric as metric
    metric.install_dependencies()


def canonical_batch(smiles):
    return [(text, metric.canonicalize_smiles_to_ik14(text)) for text in smiles]


def get_keys(project, reference, engine2, truth, metadata, workers):
    with (project / "data/holdout_lenient/gate2/match_cache.pkl").open("rb") as stream:
        cached = pickle.load(stream)
    keys = cached["canon"].copy()
    known = {}
    ambiguous = set()
    for row in engine2.values():
        for smiles, key in zip(row["smiles"], row["keys"], strict=True):
            if smiles in known and known[smiles] != key:
                ambiguous.add(smiles)
            known[smiles] = key
    keys.update({s: k for s, k in known.items() if s not in ambiguous and s not in keys})
    init_worker(project)
    # The fixed rank-1 candidate always keeps its score. A complete miss can
    # only change if Engine 2 supplies an accepted structure somewhere in its list.
    scoring_ids = []
    accepted = {}
    for mid, row in engine2.items():
        before = metadata.at[mid, "rr"]
        if before == 1:
            continue
        accepted[mid] = {keys[s] if s in keys else metric.canonicalize_smiles_to_ik14(s)
                         for s in truth[mid]} - {None}
        if before > 0 or accepted[mid].intersection(row["keys"]):
            scoring_ids.append(mid)
    needed = {s for mid in scoring_ids for s in reference[mid]}
    missing = sorted(needed.difference(keys))
    print(f"{len(scoring_ids)} score-sensitive lists; canonicalizing {len(missing)} uncached structures on {workers} CPU workers", file=sys.stderr, flush=True)
    if missing:
        blocks = [missing[i:i + 120] for i in range(0, len(missing), 120)]
        with ProcessPoolExecutor(max_workers=workers, initializer=init_worker, initargs=(project,)) as pool:
            for block in pool.map(canonical_batch, blocks):
                keys.update(block)
    return keys, scoring_ids, accepted


def ranks(scores):
    return {key: i for i, key in enumerate(scores, 1)}


def blend(anchor, other, weight):
    if not anchor:
        return other[:25]
    a, b = ranks(anchor), ranks(other)
    leader = anchor[0]

    def score(key):
        return (1 / (3 + a[key]) if key in a else 0) + (weight / (3 + b[key]) if key in b else 0)

    tail = dict.fromkeys(anchor[1:] + other)
    tail.pop(leader, None)
    return [leader] + sorted(tail, key=score, reverse=True)[:24]


def rr(order, accepted):
    return next((1 / i for i, key in enumerate(order, 1) if key in accepted), 0.0)


def weighted(panel, col):
    means = panel.groupby("sim_class")[col].mean()
    return float(sum(SHARES[c] * means[c] for c in SHARES))


def report(panel, name, bootstraps):
    rng = np.random.default_rng(20261202)
    draws = np.zeros(bootstraps)
    for c, weight in SHARES.items():
        values = panel.loc[panel.sim_class == c, name].to_numpy()
        draws += weight * rng.choice(values, size=(bootstraps, len(values))).mean(axis=1)
    return {
        "n": len(panel),
        "delta": weighted(panel, name),
        "paired_95_ci": np.quantile(draws, [.025, .975]).tolist(),
        "per_class_delta": panel.groupby("sim_class")[name].mean().to_dict(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("engine2", type=Path, help="lists_ours.json from an Engine 2 holdout run")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    eval_path = args.project / "kaggle_pkg/out_holdout_eval_s3"
    ref = pd.read_csv(eval_path / f"oof_{SUFFIX}.csv").set_index("molecule_id").smiles
    reference = ref.str.split(";").to_dict()
    meta = pd.read_csv(eval_path / f"per_molecule_{SUFFIX}.csv").set_index("molecule_id")
    truth = pd.read_csv(args.project / "data/holdout/solution.csv").set_index("molecule_id").smiles.str.split(",").to_dict()
    requested = set(meta.index[meta.sim_class.isin([1, 2])])
    engine2 = json.loads(args.engine2.read_text(encoding="utf-8"))
    if not engine2 or not set(engine2) <= requested:
        raise ValueError("Expected validation predictions on class-1 and class-2 holdout IDs")
    keys, scoring_ids, accepted_keys = get_keys(args.project, reference, engine2, truth, meta, args.workers)
    meta["anchor_dedup"] = meta.rr
    examples = []
    for mid in scoring_ids:
        payload = engine2[mid]
        candidates = [keys[s] for s in reference[mid]]
        accepted = accepted_keys[mid]
        raw_rr = rr(candidates, accepted)
        if not np.isclose(raw_rr, meta.at[mid, "rr"]):
            raise ValueError(f"Cached reference score failed replay for {mid}: {raw_rr} vs {meta.at[mid, 'rr']}")
        anchor = list(dict.fromkeys(key for key in candidates if key))
        alt = list(dict.fromkeys(payload["keys"]))
        base = rr(anchor, accepted)
        meta.at[mid, "anchor_dedup"] = base
        for weight in (0.6, 0.25):
            updated = blend(anchor, alt, weight)
            if anchor and updated[0] != anchor[0]:
                raise AssertionError("Rank 1 changed")
            score = rr(updated, accepted)
            examples.append({
                "molecule_id": mid,
                "weight": str(weight),
                "delta": score - base,
                "correct_entries_added": int(score > 0 and base == 0),
                "correct_entries_lost": int(score == 0 and base > 0),
                "correct_candidates_available_from_e2": int(not base and bool(accepted.intersection(alt))),
            })

    scores = pd.DataFrame(examples)
    print(json.dumps({
        "e2_lists": len(engine2),
        "score_sensitive_lists": len(scoring_ids),
        "class_1_2_holdout_size": len(requested),
        "reference_weighted_mrr": weighted(meta, "rr"),
        "reference_dedup_weighted_mrr": weighted(meta, "anchor_dedup"),
    }, indent=2))
    for w, rows in scores.groupby("weight"):
        panel = meta.join(rows.set_index("molecule_id").drop(columns="weight")).fillna({"delta": 0.0})
        full = report(panel, "delta", 4000)
        held = report(panel[panel.split == "lockbox"], "delta", 4000)
        np_holdout = report(panel[panel.source == "np_ex"], "delta", 4000)
        counts = rows[["correct_entries_added", "correct_entries_lost", "correct_candidates_available_from_e2"]].sum().to_dict()
        print(json.dumps({
            "e2_weight": w, "full": full, "lockbox": held, "np_examples": np_holdout,
            "coverage": counts,
            "advance": bool(full["paired_95_ci"][0] > 0 and held["delta"] > 0 and np_holdout["delta"] >= 0),
        }, indent=2))


if __name__ == "__main__":
    main()
