"""Test the post-training reserve diagnostic against locked lower-cost controls."""
from argparse import ArgumentParser
import json
from pathlib import Path

import numpy as np

from experiments.encoder_signal_next.evaluate import load, metric, METHODS
from experiments.encoder_signal_next.statistics import both_signs_in_seeds, subsets, vertex_draws

DOMAINS = ("STL10", "EMNISTLetters", "Caltech101", "PACSPhoto")
CONTROLS = ("majority", "gap", "iimm", "loss_response", "margin_probe")


def balanced_metric(frame, name):
    basic = metric(frame, name)
    truth = np.sign(frame.delta.to_numpy())
    pred = np.sign(frame[name].to_numpy())
    if any(np.all(truth != sign) for sign in (-1, 1)):
        basic["balanced_accuracy"] = None
    else:
        basic["balanced_accuracy"] = float(np.mean(
            [(pred[truth == sign] == sign).mean() for sign in (-1, 1)]
        ))
    return basic


def main(domains=DOMAINS, balanced_gate=False):
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--development", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    frame, constants = load(args.run, args.development, domains)
    if not np.isfinite(frame.reserve_delta).all():
        raise ValueError("Missing reserve diagnostic results.")
    truth = frame.loc[frame.delta != 0, "delta"]
    oracle = float(max((truth > 0).mean(), (truth < 0).mean())) if len(truth) else None
    measure = balanced_metric if balanced_gate else metric
    output = {"metrics": {subset: {name: measure(block, name) for name in (*METHODS, "reserve_delta")}
                          for subset, block in subsets(frame, domains)},
              "vision": int((truth > 0).sum()), "text": int((truth < 0).sum()),
              "heldout_constant_majority": oracle, "development_constants": constants}
    reserve_error = (frame.reserve_delta - frame.delta).abs()
    differences = np.column_stack([(frame[name].fillna(0) - frame.delta).abs() - reserve_error
                                   for name in CONTROLS])
    draws = vertex_draws(frame, differences, domains)
    lower = float(np.quantile(draws.min(axis=1), .05))
    point = differences.mean(axis=0)
    delete_gains = {domain: differences[(frame.O != domain) & (frame.N != domain)].mean(axis=0).tolist()
                    for domain in domains}
    pooled = output["metrics"]["pooled"]
    if balanced_gate:
        balance = pooled["reserve_delta"]["balanced_accuracy"]
        comparison_pass = bool(balance is not None and balance > .5 and
                               all(balance > pooled[name]["balanced_accuracy"] for name in CONTROLS))
    else:
        sign_acc = pooled["reserve_delta"]["sign_accuracy"]
        comparison_pass = bool(sign_acc is not None and sign_acc > oracle)
    output["decision"] = {
        "controls_order": CONTROLS,
        "gain_pp": dict(zip(CONTROLS, point.tolist(), strict=True)),
        "lower_pp": lower, "bootstrap_n": len(draws), "delete_dataset_gain": delete_gains,
        "qualified": bool(lower > 0 and min(point) > 1 and all(min(row) > 0 for row in delete_gains.values())
                          and both_signs_in_seeds(frame) and comparison_pass),
    }
    with args.output.open("x") as handle:
        json.dump(output, handle, indent=2, allow_nan=False)
        handle.write("\n")


if __name__ == "__main__":
    main()
