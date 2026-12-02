"""Evaluate the pre-registered class-3 forward verifier on the local CPU."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from class3_fwd_verify import IDENTITY, PAIR_KEYS, roster_hash, shortlist


MODELS = ["iceberg", "glacier"]
MIN_LIFT = 0.03
ADAPTIVE_FOLDS = ((0.7, 8), (0.6, 5), (0.7, 5), (0.6, 5), (0.6, 3))
SAFE = dict(a=0.8, z=-99, smax=1, khi=3, klo=2, g=3)


def adaptive_thresholds(probability):
    """Recover the frozen thresholds from next_policy_ext.log's tolerance -0.002 run."""
    panel = probability.loc[probability.index.get_level_values(1).isin(["all", "medium"])]
    return {q: float(panel.quantile(q)) for q in (0.6, 0.7)}


def frozen_list(unit, head_count, selected):
    head = unit.base[:head_count]
    placed = set(head)
    inserted = []
    for j in selected:
        key = unit.ik[j]
        if key not in placed:
            inserted.append(key)
            placed.add(key)
    order = (head + inserted + [key for key in unit.base[head_count:] if key not in placed])[:25]
    slots = list(range(len(head), min(len(head) + len(inserted), len(order))))
    return order, slots


def reciprocal_rank(order, accepted):
    return next((1 / rank for rank, key in enumerate(order, 1) if key in accepted), 0.0)


def verify_order(mid, order, slots, candidates, scores):
    if not slots or not candidates:
        return order
    leader = order[slots[0]]
    if leader not in candidates or (mid, leader) not in scores.index:
        return order
    leader_scores = scores.loc[(mid, leader), :]
    database = {key for i, key in enumerate(order) if i not in slots}
    winner, best_lift = None, MIN_LIFT
    for key in candidates:
        if key == leader or key in database or (mid, key) not in scores.index:
            continue
        challenger = scores.loc[(mid, key), :]
        common = leader_scores.index.intersection(challenger.index)
        if len(common):
            lift = float((challenger.loc[common] - leader_scores.loc[common]).median().min())
            if lift >= MIN_LIFT and (winner is None or lift > best_lift):
                winner, best_lift = key, lift
    if winner is None:
        return order
    updated = order.copy()
    if winner in updated:
        updated[updated.index(winner)] = leader
    updated[slots[0]] = winner
    return updated


def evaluate(units, probabilities, sol, by_roster, scores, gate):
    thresholds = adaptive_thresholds(probabilities)
    rows = []
    for (mid, variant), unit in units.items():
        if variant not in ("strict", "medium", "all"):
            continue
        row = sol.loc[mid]
        quantile, count = ADAPTIVE_FOLDS[int(row.fold)]
        if probabilities.loc[(mid, variant)] >= thresholds[quantile] and len(unit.ik):
            head, selected = 2, range(min(count, len(unit.ik)))
        else:
            head = SAFE["khi"] if unit.conf else SAFE["klo"]
            selected = gate.rule_select(unit, SAFE)
        baseline, slots = frozen_list(unit, head, selected)
        order = verify_order(mid, baseline, slots, by_roster.get((mid, variant), ()), scores)
        if (order[:1] != baseline[:1] or len(order) != len(baseline)
                or len(set(order)) != len(order)
                or any(order[i] != key for i, key in enumerate(baseline) if i not in slots)):
            raise AssertionError(f"Rank-1, database slot, or dedup invariant failed for {mid}/{variant}")
        accepted = unit.aik | {key for key, truth in zip(unit.ik, unit.ans) if truth}
        old, new = reciprocal_rank(baseline, accepted), reciprocal_rank(order, accepted)
        if not np.isclose(old, gate.merged_rr(unit, head, list(selected))[0]):
            raise AssertionError(f"Frozen ranking differs from the existing gate for {mid}/{variant}")
        rows.append({
            "molecule_id": mid, "variant": variant, "sim_class": int(unit.cls), "source": row.source,
            "split": row.split, "baseline_rr": old, "delta": new - old, "changed": order != baseline,
            "new_correct_entry": bool(new and not old), "correct_removed": bool(old and not new),
            "entries": len(set(order) - set(baseline)), "removals": len(set(baseline) - set(order)),
        })
    return pd.DataFrame(rows)


def estimate(panel, weights, bootstraps):
    def weighted(data, column):
        means = data.groupby("sim_class")[column].mean()
        if not set(weights) <= set(means.index):
            raise ValueError("An evaluation panel is missing a novelty class")
        return float(sum(weights[k] * means[k] for k in weights))

    rng = np.random.default_rng(20261202)
    draws = np.zeros(bootstraps)
    for cls, weight in weights.items():
        values = panel.loc[panel.sim_class == cls, "delta"].to_numpy()
        draws += weight * rng.choice(values, size=(bootstraps, len(values))).mean(axis=1)
    return {
        "n": len(panel),
        "weighted_baseline": weighted(panel, "baseline_rr"),
        "weighted_delta": weighted(panel, "delta"),
        "paired_95_ci": np.quantile(draws, [0.025, 0.975]).tolist(),
        "np_example_weighted_delta": weighted(panel.loc[panel.source == "np_ex"], "delta"),
        "class_delta": panel.groupby("sim_class").delta.mean().to_dict(),
        **{c: int(panel[c].sum()) for c in ("changed", "new_correct_entry", "correct_removed", "entries", "removals")},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", required=True, type=Path)
    parser.add_argument("--scores", required=True, type=Path)
    parser.add_argument("--bootstrap", default=5000, type=int)
    args = parser.parse_args()
    sys.path.insert(0, str(args.project / "scripts/class3"))
    import gate_sim2 as gate

    work = args.project / "data/holdout_lenient/gate2"
    sol, database, pool, first, identity, rr, hits = gate.load(work)
    roster = shortlist(pool)
    receipt = json.loads(args.scores.with_name("class3_fwd_run.json").read_text(encoding="utf-8"))
    if receipt["roster_sha256"] != roster_hash(roster) or receipt["prepare_only"]:
        raise ValueError("GPU and local candidate rosters differ, or no prediction was performed")
    score_rows = pd.read_parquet(args.scores, columns=PAIR_KEYS + MODELS)
    if len(score_rows) != receipt["shared_scored_pairs"] or score_rows[MODELS].isna().any().any():
        raise ValueError("Incomplete forward score table")
    if not pd.MultiIndex.from_frame(score_rows[IDENTITY]).isin(pd.MultiIndex.from_frame(roster[IDENTITY])).all():
        raise ValueError("Forward score table has keys outside the fixed shortlist")
    scores = score_rows.set_index(PAIR_KEYS, verify_integrity=True).sort_index()
    probabilities = pd.read_parquet(work / "next_mol_p_ext.parquet", columns=["p"]).p
    by_roster = {
        (mid, variant): rows.ik14.tolist()
        for (mid, variant), rows in roster.groupby(["molecule_id", "variant"], sort=False)
    }
    prepared, static, accepted, features, _ = gate.build_units(sol, database, pool, first, identity, rr, hits)
    units = gate.make_units(sol, static, accepted, features, prepared)
    rows = evaluate(units, probabilities, sol, by_roster, scores, gate)

    label = {}
    for variant in ("strict", "medium"):
        panel = rows.loc[rows.variant.isin(["all", variant])]
        if not panel.molecule_id.is_unique or len(panel) != len(sol):
            raise AssertionError(f"Expected one result per holdout molecule for {variant}")
        full = estimate(panel, gate.SH, args.bootstrap)
        lockbox = estimate(panel.loc[panel.split == "lockbox"], gate.SH, args.bootstrap)
        label[variant] = {
            "full": full,
            "lockbox": lockbox,
            "passes_gate": bool(
                full["paired_95_ci"][0] > 0 and full["np_example_weighted_delta"] >= 0
                and lockbox["weighted_delta"] > 0
            ),
        }
    print(json.dumps(label, indent=2))


if __name__ == "__main__":
    main()
