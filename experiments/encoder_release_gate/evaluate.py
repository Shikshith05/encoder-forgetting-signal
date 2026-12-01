"""Score locked release choices on independent old-task and new-task test rows."""
from argparse import ArgumentParser
import json
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.encoder_release_gate.grid import DOMAINS
from experiments.encoder_release_gate.policy import (
    BUDGET_PP, COEFFICIENTS, COMMON, ENDPOINTS, FULL, SOURCE, choose,
)
from experiments.encoder_signal_next.statistics import expect_grid, subsets, vertex_draws

POLICIES = ("separate", "common", "discrete", "source", "full")


def read(run):
    rows = []
    for path in sorted(run.glob("pair-*.json")):
        pair = json.loads(path.read_text())
        decisions = pair["policies"]
        scores = {tuple(entry["weights"]): entry for entry in pair["calibration"]}
        if len(scores) != len(pair["calibration"]) or set(scores) != set(COEFFICIENTS):
            raise ValueError(f"Incomplete calibration in {path}.")
        locked = (choose(scores), choose(scores, COMMON), choose(scores, ENDPOINTS), SOURCE, FULL)
        for name, key in zip(POLICIES, locked, strict=True):
            if tuple(decisions[name]["weights"]) != key:
                raise ValueError(f"Release choice in {path} does not follow the protocol.")
        old_ref = decisions["source"]["old_correct"]
        new_ref = decisions["source"]["new_correct"]
        full_old = decisions["full"]["old_correct"]
        full_new = decisions["full"]["new_correct"]
        row = {key: pair[key] for key in ("O", "N", "seed")}
        vision, text = pair["old_shapley_reserve_pp"]
        row["shapley_delta"] = vision - text
        for name in POLICIES:
            decision = decisions[name]
            if not 0 <= decision["old_correct"] <= pair["old_n"] == 384:
                raise ValueError(f"Invalid old-task test count in {path}.")
            if not 0 <= decision["new_correct"] <= pair["new_n"] == 384:
                raise ValueError(f"Invalid new-task test count in {path}.")
            old_loss = 100 * (old_ref - decision["old_correct"]) / pair["old_n"]
            new_gain = 100 * (decision["new_correct"] - new_ref) / pair["new_n"]
            row.update({f"{name}_coef": tuple(decision["weights"]), f"{name}_old": old_loss,
                        f"{name}_new": new_gain, f"{name}_utility": new_gain - max(0, old_loss - BUDGET_PP),
                        f"{name}_old_recovered": 100 * (decision["old_correct"] - full_old) / pair["old_n"],
                        f"{name}_new_vs_full": 100 * (decision["new_correct"] - full_new) / pair["new_n"]})
        rows.append(row)
    frame = pd.DataFrame(rows, columns=None if rows else ["O", "N", "seed"])
    expect_grid(frame, DOMAINS)
    return frame


def summarize(frame):
    return {name: {"old_loss_pp": float(frame[f"{name}_old"].mean()),
                   "new_gain_pp": float(frame[f"{name}_new"].mean()),
                   "old_recovered_pp": float(frame[f"{name}_old_recovered"].mean()),
                   "new_vs_full_pp": float(frame[f"{name}_new_vs_full"].mean()),
                   "utility_pp": float(frame[f"{name}_utility"].mean()),
                   "violations": int((frame[f"{name}_old"] > BUDGET_PP).sum()),
                   "actions": {str(key): int(count) for key, count in
                               frame[f"{name}_coef"].value_counts().items()}}
            for name in POLICIES}


def analyse(frame):
    metrics = {name: summarize(part) for name, part in subsets(frame, DOMAINS)}
    diff = frame.separate_utility - frame.common_utility
    draws = vertex_draws(frame, diff.to_numpy()[:, None], DOMAINS)
    delete_gain = {name: float(diff[(frame.O != name) & (frame.N != name)].mean()) for name in DOMAINS}
    lcb = float(np.quantile(draws[:, 0], .05))
    asymmetry = frame.separate_coef.map(lambda key: np.sign(key[1] - key[0]))
    pairs = len(frame.loc[asymmetry != 0, ["O", "N"]].drop_duplicates())
    comparable = (asymmetry != 0) & (frame.shapley_delta != 0)
    pooled = metrics["pooled"]
    checks = {"gain_above_half_point": bool(diff.mean() > .5), "positive_grouped_lower": bool(lcb > 0),
              "no_more_violations": pooled["separate"]["violations"] <= pooled["common"]["violations"],
              "positive_each_dataset_deletion": min(delete_gain.values()) > 0,
              "at_least_three_asymmetric_pairs": pairs >= 3}
    return {"n": len(frame), "metrics": metrics,
            "decision": {"qualified": all(checks.values()), "checks": checks,
                         "gain_pp": float(diff.mean()), "fifth_percentile_pp": lcb,
                         "draws": len(draws), "delete_dataset_gain_pp": delete_gain,
                         "asymmetric_pairs": pairs, "asymmetric_runs": int((asymmetry != 0).sum()),
                         "shapley_agreement": int(((np.sign(frame.shapley_delta) == asymmetry) & comparable).sum()),
                         "shapley_agreement_n": int(comparable.sum())}}


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = analyse(read(args.run))
    with args.output.open("x") as handle:
        json.dump(result, handle, indent=2, allow_nan=False)
        handle.write("\n")


if __name__ == "__main__":
    main()
