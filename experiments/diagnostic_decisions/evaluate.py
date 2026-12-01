"""Score locked release policies without revealing benchmark keys to the participant app."""
from argparse import ArgumentParser
from itertools import product
import json
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.diagnostic_decisions.grid import DOMAINS
from experiments.diagnostic_decisions.policy import (
    FAMILIES, candidate_ids, choices, counterfactual_family, signed_family, utility, violates,
)
from experiments.encoder_signal_next.statistics import expect_grid, subsets

POLICIES = (*FAMILIES, "signed", "counterfactual", "uniform-family", "all-families",
            "protected-retraining", "no-update", "full-update")


def vertex_means(frame, values):
    counts = np.array(list(product(range(len(DOMAINS)), repeat=len(DOMAINS))))
    multiplicities = np.column_stack([(counts == d).sum(axis=1) for d in range(len(DOMAINS))])
    old = np.array([DOMAINS.index(name) for name in frame.O])
    new = np.array([DOMAINS.index(name) for name in frame.N])
    weights = multiplicities[:, old] * multiplicities[:, new]
    valid = weights.sum(axis=1) > 0
    return (weights[valid] @ values) / weights[valid].sum(axis=1, keepdims=True)


def metric(metrics, action, oracle):
    row = metrics[action]
    used = action != "keep"
    breach = violates(row)
    return {"utility": utility(row), "new_gain": row["new_gain"], "old_loss": row["old_loss"],
            "flips": row["flips"], "violations": int(breach), "release": int(used),
            "safe_gain": 0. if breach else row["new_gain"],
            "regret": None if action == "protected-retraining" else oracle - utility(row)}


def evaluate(cases):
    rows = []
    for case in cases:
        cal, test = case["cal"], case["test"]
        available = set().union(*(candidate_ids(f) for f in FAMILIES))
        oracle = max(utility(test[key]) for key in available)
        chosen = choices(cal)
        outcome = {name: metric(test, action, oracle) for name, action in chosen.items()}
        outcome["protected-retraining"]["regret"] = None
        outcome["uniform-family"] = {key: sum(outcome[f][key] for f in FAMILIES) / len(FAMILIES)
                                     for key in outcome["shared"]}
        signed, cf = signed_family(cal), counterfactual_family(cal)
        best = max(outcome[f]["utility"] for f in FAMILIES)
        row = {key: case[key] for key in ("id", "O", "N", "seed")}
        row.update({"signed_family": signed, "counterfactual_family": cf, "signed_hindsight_best": outcome[signed]["utility"] >= best - 1e-10,
                    "counterfactual_hindsight_best": outcome[cf]["utility"] >= best - 1e-10,
                    "signed_pp": cal["vision-only"]["old_loss"] - cal["text-only"]["old_loss"],
                    **{f"{policy}_action": action for policy, action in chosen.items()}})
        for policy, data in outcome.items():
            row.update({f"{policy}_{key}": value for key, value in data.items()})
        rows.append(row)
    frame = pd.DataFrame(rows)
    expect_grid(frame, DOMAINS)
    differences = np.column_stack([frame[f"counterfactual_utility"] - frame[f"{f}_utility"] for f in FAMILIES])
    signed_diffs = np.column_stack([frame["signed_utility"] - frame[f"{f}_utility"] for f in FAMILIES])
    joint = vertex_means(frame, np.column_stack((differences, signed_diffs)))
    pooled = {policy: float(frame[f"{policy}_utility"].mean()) for policy in POLICIES}
    best = max(FAMILIES, key=pooled.get)
    lower = float(np.quantile(joint[:, :len(FAMILIES)].min(axis=1), .05))
    min_delete = {d: float(differences[(frame.O != d) & (frame.N != d)].mean(axis=0).min()) for d in DOMAINS}
    min_gain = float(differences.mean(axis=0).min())
    checks = {"mean_gain_above_one": min_gain > 1., "grouped_lower_above_zero": lower > 0.,
              "no_more_violations_than_best_fixed": bool(frame.counterfactual_violations.sum() <= frame[f"{best}_violations"].sum()),
              "positive_after_deleting_each_domain": min(min_delete.values()) > 0.}
    cohorts = {}
    for label, part in subsets(frame, DOMAINS):
        cohorts[label] = {}
        for name in POLICIES:
            cohorts[label][name] = {
                key: float(part[f"{name}_{key}"].mean()) for key in
                ("utility", "new_gain", "old_loss", "flips", "violations", "release", "safe_gain")
            }
            if name != "protected-retraining":
                cohorts[label][name]["regret"] = float(part[f"{name}_regret"].mean())
    return {"n": len(frame), "cohorts": cohorts, "decision": {
        "qualified": all(checks.values()), "checks": checks, "best_fixed": best, "min_gain_pp": min_gain,
        "grouped_lower_pp": lower, "resamples": len(joint), "delete_vertex_min_gain": min_delete,
        "counterfactual_controls": {name: {"mean": float(differences[:, i].mean()),
                                        "fifth": float(np.quantile(joint[:, i], .05))}
                                     for i, name in enumerate(FAMILIES)},
        "signed_controls": {name: {"mean": float(signed_diffs[:, i].mean()),
                                  "fifth": float(np.quantile(joint[:, i + len(FAMILIES)], .05))}
                            for i, name in enumerate(FAMILIES)},
        "signed_family_best": int(frame.signed_hindsight_best.sum()),
        "counterfactual_family_best": int(frame.counterfactual_hindsight_best.sum()),
        "positive_signs": int((frame.signed_pp > 1e-10).sum()),
        "negative_signs": int((frame.signed_pp < -1e-10).sum()),
    }}


def load_cases(path):
    return [json.loads(p.read_text()) for p in sorted(path.glob("case-*.json"))]


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    result = evaluate(load_cases(args.run))
    with args.output.open("x") as handle:
        json.dump(result, handle, indent=2, allow_nan=False)
        handle.write("\n")


if __name__ == "__main__":
    main()
