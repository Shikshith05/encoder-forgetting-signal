"""Compare disagreement-only and uniform annotation on the same fixed pools."""
from argparse import ArgumentParser
import json
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.disagreement_audit.audit import estimate, plan
from experiments.encoder_release_gate.grid import DOMAINS
from experiments.encoder_signal_next.statistics import expect_grid, subsets, vertex_draws

BUDGET = 64


def rmse(values, budget):
    """Exact RMSE of a mean under simple random sampling without replacement."""
    if len(values) <= budget:
        return 0.0
    return float(np.sqrt((1 - budget / len(values)) * values.var(ddof=1) / budget))


def score(pair):
    record = pair["disagreement_audit"]
    pf, fp, labels = (np.asarray(record[key]) for key in ("pf", "fp", "label"))
    if not pf.shape == fp.shape == labels.shape == (384,):
        raise ValueError("Expected predictions aligned to the locked 384-image pool.")
    values = (pf == labels).astype(int) - (fp == labels).astype(int)
    disagreement = pf != fp
    expected = 100 * values.mean()
    exact_plan = plan(pf, fp, len(pf))
    exact = estimate(exact_plan, labels[exact_plan.indices])
    limited_plan = plan(pf, fp, BUDGET)
    limited = estimate(limited_plan, labels[limited_plan.indices])
    truth = "vision" if expected > 0 else "text" if expected < 0 else "tie"
    exact_matches = bool(np.isclose(exact["signed_pp"], expected, rtol=0, atol=1e-12)
                         and exact["verdict"] == truth)
    return {**{k: pair[k] for k in ("O", "N", "seed")}, "truth": truth, "signed_pp": expected,
            "labels": exact["labels"], "savings": 1 - disagreement.mean(), "exact": exact_matches,
            "uniform_rmse_pp": 100 * rmse(values, BUDGET),
            "audit_rmse_pp": 100 * disagreement.mean() * rmse(values[disagreement], BUDGET),
            "draw_labels": limited["labels"], "draw_estimate_pp": limited["signed_pp"],
            "lower_pp": limited["lower_pp"], "upper_pp": limited["upper_pp"],
            "covered": limited["lower_pp"] - 1e-12 <= expected <= limited["upper_pp"] + 1e-12,
            "verdict": limited["verdict"]}


def summary(frame):
    judged = frame.verdict != "inconclusive"
    return {"runs": len(frame), "exact": int(frame.exact.sum()),
            "mean_savings": float(frame.savings.mean()), "min_savings": float(frame.savings.min()),
            "mean_exact_labels": float(frame.labels.mean()), "max_exact_labels": int(frame.labels.max()),
            "mean_partial_labels": float(frame.draw_labels.mean()),
            "uniform_rmse_pp": float(frame.uniform_rmse_pp.mean()),
            "audit_rmse_pp": float(frame.audit_rmse_pp.mean()),
            "coverage_n": int(frame.covered.sum()),
            "correct_calls": int((judged & (frame.verdict == frame.truth)).sum()),
            "wrong_calls": int((judged & (frame.verdict != frame.truth)).sum()),
            "inconclusive": int((~judged).sum()), "truth": frame.truth.value_counts().to_dict()}


def analyse(frame):
    expect_grid(frame, DOMAINS)
    summaries = {name: summary(block) for name, block in subsets(frame, DOMAINS)}
    lower = float(np.quantile(vertex_draws(frame, frame.savings.to_numpy()[:, None], DOMAINS)[:, 0], .05))
    gains = {group: row["uniform_rmse_pp"] - row["audit_rmse_pp"] for group, row in summaries.items()}
    checks = {"all_exact": bool(frame.exact.all()), "mean_savings_at_least_half": bool(frame.savings.mean() >= .5),
              "group_lower_at_least_one_quarter": lower >= .25,
              "rmse_gain_pooled_and_each_dataset_delete": min(gains[k] for k in gains
                                                              if k == "pooled" or k.startswith("without:")) > 0}
    return {"metrics": summaries, "decision": {"qualified": all(checks.values()), "checks": checks,
                                               "savings_fifth_percentile": lower, "rmse_gains_pp": gains},
            "cases": frame.to_dict(orient="records")}


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rows = [score(json.loads(path.read_text())) for path in sorted(args.run.glob("pair-*.json"))]
    if not rows:
        raise ValueError("No pair records found.")
    report = analyse(pd.DataFrame(rows))
    with args.output.open("x") as handle:
        json.dump(report, handle, indent=2, allow_nan=False)
        handle.write("\n")


if __name__ == "__main__":
    main()
