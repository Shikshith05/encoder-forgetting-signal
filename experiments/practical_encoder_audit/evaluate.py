"""Evaluate labels spent to classify the signed Shapley difference by practical size."""
from argparse import ArgumentParser
import json
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.encoder_signal_next.statistics import expect_grid, subsets, vertex_draws
from experiments.practical_encoder_audit.grid import DOMAINS
from experiments.practical_encoder_audit.sequence import classify, DEFAULT_MARGIN_PP, replay
from experiments.sequential_encoder_audit.evaluate import LABEL_SEEDS


def score_pair(pair):
    record = pair["disagreement_audit"]
    pf, fp, labels = (np.asarray(record[name]) for name in ("pf", "fp", "label"))
    if not pf.shape == fp.shape == labels.shape == (384,):
        raise ValueError("Expected aligned mixed predictions for all 384 test images.")
    values = (pf == labels).astype(int) - (fp == labels).astype(int)
    mask = pf != fp
    exact_pp = 100 * int(values.sum()) / len(values)
    truth = classify(exact_pp, exact_pp, DEFAULT_MARGIN_PP)
    pairs = []
    for seed in LABEL_SEEDS:
        order = np.random.default_rng(seed).permutation(len(values))
        pairs.append((replay(values[order[mask[order]]], len(values)), replay(values[order], len(values))))
    audit, uniform = zip(*pairs, strict=True)
    row = {**{name: pair[name] for name in ("O", "N", "seed")},
           "truth": truth, "exact_pp": exact_pp, "census_labels": int(mask.sum())}
    for name, outcomes in (("audit", audit), ("uniform", uniform)):
        magnitude = [abs(r["signed_pp"] - exact_pp) for r in outcomes if r["signed_pp"] is not None]
        row.update({f"{name}_labels": float(np.mean([r["labels"] for r in outcomes])),
                    f"{name}_max_labels": max(r["labels"] for r in outcomes),
                    f"{name}_censuses": sum(r["census"] for r in outcomes),
                    f"{name}_zero": sum(r["labels"] == 0 for r in outcomes),
                    f"{name}_errors": sum(r["verdict"] != truth for r in outcomes),
                    f"{name}_coverage": sum(r["lower_pp"] - 1e-12 <= exact_pp <= r["upper_pp"] + 1e-12 for r in outcomes),
                    f"{name}_absolute_error": sum(magnitude),
                    f"{name}_with_point": len(magnitude),
                    f"{name}_width": float(np.mean([r["upper_pp"] - r["lower_pp"] for r in outcomes]))})
    row["example"] = {"audit": audit[0], "uniform": uniform[0]}
    return row


def aggregate(frame):
    baseline = float(frame.uniform_labels.mean())
    cost = float(frame.audit_labels.mean())
    census = float(frame.census_labels.mean())
    summary = {"cases": len(frame), "label_orders": len(frame) * len(LABEL_SEEDS),
               "census_labels": census, "audit_labels": cost, "uniform_labels": baseline,
               "uniform_gain": baseline - cost, "relative_uniform_savings": 1 - cost / baseline if baseline else None,
               "relative_exact_savings": 1 - cost / census if census else None,
               "truth": frame.truth.value_counts().to_dict()}
    for name in ("audit", "uniform"):
        point_count = int(frame[f"{name}_with_point"].sum())
        summary.update({f"{name}_mae_pp": float(frame[f"{name}_absolute_error"].sum() / point_count) if point_count else None,
                        f"{name}_mean_width_pp": float(frame[f"{name}_width"].mean()),
                        **{f"{name}_{key}": int(frame[f"{name}_{key}"].sum())
                           for key in ("errors", "coverage", "censuses", "zero", "with_point")}})
    return summary


def analyse(frame):
    expect_grid(frame, DOMAINS)
    metrics = {name: aggregate(block) for name, block in subsets(frame, DOMAINS)}
    diff = (frame.uniform_labels - frame.audit_labels).to_numpy()
    draw = vertex_draws(frame, diff[:, None], DOMAINS)[:, 0]
    lower = float(np.quantile(draw, .05))
    pooled = metrics["pooled"]
    checks = {
        "at_least_twenty_pct_fewer_than_uniform": (pooled["relative_uniform_savings"] or 0) >= .20,
        "positive_grouped_fifth_percentile": lower > 0,
        "positive_gain_after_each_dataset_delete": min(metrics[f"without:{d}"]["uniform_gain"] for d in DOMAINS) > 0,
        "at_most_one_percent_wrong": pooled["audit_errors"] / pooled["label_orders"] <= .01,
        "never_exceeds_exact_disagreement_count": bool((frame.audit_max_labels <= frame.census_labels).all()),
    }
    return {"decision": {"qualified": all(checks.values()), "checks": checks,
                         "grouped_fifth_percentile": lower, "draws": len(draw)},
            "metrics": metrics, "cases": frame.to_dict(orient="records")}


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rows = [score_pair(json.loads(path.read_text())) for path in sorted(args.run.glob("pair-*.json"))]
    if not rows:
        raise ValueError("No pair records found.")
    output = analyse(pd.DataFrame(rows))
    with args.output.open("x") as handle:
        json.dump(output, handle, indent=2, allow_nan=False)
        handle.write("\n")


if __name__ == "__main__":
    main()
