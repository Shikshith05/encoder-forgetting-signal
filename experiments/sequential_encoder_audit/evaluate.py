"""Compare staged disagreement labeling to an exact census and uniform staged sampling."""
from argparse import ArgumentParser
import json
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.encoder_signal_next.statistics import expect_grid, subsets, vertex_draws
from experiments.sequential_encoder_audit.grid import DOMAINS
from experiments.sequential_encoder_audit.sequence import replay

LABEL_SEEDS = range(1729, 1745)


def score_pair(pair):
    predictions = pair["disagreement_audit"]
    pf, fp, labels = (np.asarray(predictions[key]) for key in ("pf", "fp", "label"))
    if not pf.shape == fp.shape == labels.shape == (384,):
        raise ValueError("Expected aligned mixed predictions and labels for the locked pool.")
    values = (pf == labels).astype(int) - (fp == labels).astype(int)
    different = pf != fp
    census_cost = int(different.sum())
    total = int(values.sum())
    truth = "vision" if total > 0 else "text" if total < 0 else "tie"
    exact_pp = 100 * total / len(values)
    runs = []
    for seed in LABEL_SEEDS:
        order = np.random.default_rng(seed).permutation(len(values))
        disagreement_order = order[different[order]]
        runs.append((replay(values[disagreement_order], len(values)), replay(values[order], len(values))))
    audit, uniform = zip(*runs, strict=True)
    row = {**{key: pair[key] for key in ("O", "N", "seed")},
           "truth": truth, "exact_pp": exact_pp, "census_cost": census_cost}
    for name, method in (("audit", audit), ("uniform", uniform)):
        row.update({f"{name}_labels": float(np.mean([r["labels"] for r in method])),
                    f"{name}_censuses": sum(r["census"] for r in method),
                    f"{name}_errors": sum(r["verdict"] != truth for r in method),
                    f"{name}_coverage": sum(r["lower_pp"] - 1e-12 <= exact_pp <= r["upper_pp"] + 1e-12 for r in method),
                    f"{name}_mae_pp": float(np.mean([abs(r["signed_pp"] - exact_pp) for r in method])),
                    f"{name}_interval_width_pp": float(np.mean([r["upper_pp"] - r["lower_pp"] for r in method]))})
    row["example"] = {"audit": audit[0], "uniform": uniform[0]}
    return row


def summary(frame):
    exact = float(frame.census_cost.mean())
    audit = float(frame.audit_labels.mean())
    uniform = float(frame.uniform_labels.mean())
    return {"cases": len(frame), "label_orders": len(frame) * len(LABEL_SEEDS), "exact_labels": exact,
            "audit_labels": audit, "uniform_labels": uniform,
            "relative_exact_savings": 1 - audit / exact if exact else None,
            "uniform_gain": uniform - audit,
            "audit_censuses": int(frame.audit_censuses.sum()), "uniform_censuses": int(frame.uniform_censuses.sum()),
            "audit_errors": int(frame.audit_errors.sum()), "uniform_errors": int(frame.uniform_errors.sum()),
            "audit_coverage": int(frame.audit_coverage.sum()), "uniform_coverage": int(frame.uniform_coverage.sum()),
            "audit_mae_pp": float(frame.audit_mae_pp.mean()), "uniform_mae_pp": float(frame.uniform_mae_pp.mean()),
            "audit_interval_width_pp": float(frame.audit_interval_width_pp.mean()),
            "uniform_interval_width_pp": float(frame.uniform_interval_width_pp.mean()),
            "true_signs": frame.truth.value_counts().to_dict()}


def analyse(frame):
    expect_grid(frame, DOMAINS)
    metrics = {name: summary(part) for name, part in subsets(frame, DOMAINS)}
    draws = vertex_draws(frame, frame[["census_cost", "audit_labels", "uniform_labels"]].to_numpy(), DOMAINS)
    nonzero = draws[:, 0] != 0
    lower_ratio = float(np.quantile(1 - draws[nonzero, 1] / draws[nonzero, 0], .05)) if nonzero.any() else None
    lower_uniform = float(np.quantile(draws[:, 2] - draws[:, 1], .05))
    pooled = metrics["pooled"]
    smallest_delete_gain = min(metrics[f"without:{domain}"]["uniform_gain"] for domain in DOMAINS)
    checks = {
        "half_fewer_labels_than_disagreement_census": (pooled["relative_exact_savings"] or 0) >= 0.5,
        "grouped_lower_at_least_one_quarter": (lower_ratio or 0) >= .25,
        "uniform_savings_pooled_and_each_dataset_delete": min(pooled["uniform_gain"], smallest_delete_gain) > 0,
        "error_rate_at_most_one_percent": pooled["audit_errors"] / pooled["label_orders"] <= .01,
    }
    return {"metrics": metrics, "decision": {"qualified": all(checks.values()), "checks": checks,
                                           "savings_fifth_percentile": lower_ratio, "draws": len(draws),
                                           "uniform_gain_fifth_percentile": lower_uniform},
            "cases": frame.to_dict(orient="records")}


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    data = [score_pair(json.loads(path.read_text())) for path in sorted(args.run.glob("pair-*.json"))]
    if not data:
        raise ValueError("No pair records found.")
    result = analyse(pd.DataFrame(data))
    with args.output.open("x") as handle:
        json.dump(result, handle, indent=2, allow_nan=False)
        handle.write("\n")


if __name__ == "__main__":
    main()
