"""Score the frozen IIMM comparison without fitting or tuning on the new grid."""
from argparse import ArgumentParser
from hashlib import file_digest
import json
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.iimm_formula_comparison.evaluate import INPUTS, MODELS, TARGETS, metrics, predict
from experiments.iimm_formula_next.statistics import DOMAINS, SEEDS, both_signs_in_seeds, expect_grid, subsets, vertex_draws

KEYS = ["O", "N", "seed"]
SHA256 = "d4760e7fcfc44a6d3373567bc88997c4c592e0ba305fdac101a077f944e058a7"


def tables(source, domains=DOMAINS):
    inputs = pd.concat([pd.read_json(source / f"inputs-{seed}.json")[KEYS + INPUTS] for seed in SEEDS])
    targets = pd.DataFrame([json.loads(path.read_text()) for path in sorted(source.glob("pair-*.json"))])
    targets = targets[KEYS + ["total", "F_V", "F_L"]]
    expect_grid(inputs, domains)
    expect_grid(targets, domains)
    frame = inputs.merge(targets, on=KEYS, validate="one_to_one")
    if not np.isfinite(frame.drop(columns=KEYS)).all().all():
        raise ValueError("Nonfinite registered input or target.")
    if not np.allclose(frame.total, frame.F_V + frame.F_L, atol=1e-6):
        raise ValueError("Invalid Shapley sums.")
    if not np.allclose(frame.pre_IIMM_B, (frame.pre_S_inter_B + frame.pre_S_intra_B) / 2):
        raise ValueError("Published IIMM and component values are inconsistent.")
    return frame.assign(delta=frame.F_V - frame.F_L, encoder_difference=frame.F_V - frame.F_L)


def gate(frame, predictions, target, domains=DOMAINS, candidate="iimm_cms"):
    errors = (predictions.sub(frame[target], axis=0)).abs()
    difference = (errors.iimm - errors[candidate]).to_numpy()
    draws = vertex_draws(frame, difference[:, None], domains).ravel()
    deletion = {d: float(difference[(frame.O != d) & (frame.N != d)].mean()) for d in domains}
    seeds = {s: float(difference[frame.seed == s].mean()) for s in SEEDS}
    lower = float(np.quantile(draws, .025))
    mean_errors = errors.mean()
    qualifies = bool(difference.mean() >= 1 and lower > 0 and min(deletion.values()) > 0
                     and min(seeds.values()) > 0 and mean_errors[candidate] < mean_errors["mean"]
                     and mean_errors[candidate] < mean_errors.zero_shot
                     and (target == "total" or both_signs_in_seeds(frame)))
    return {"gain_pp": float(difference.mean()), "lower_pp": lower, "bootstrap_n": len(draws),
            "delete_dataset_gain": deletion, "seed_gain": seeds, "qualified": qualifies}


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--locked", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    with args.locked.open("rb") as handle:
        if file_digest(handle, "sha256").hexdigest() != SHA256:
            raise ValueError("This comparison requires the exact frozen development coefficients.")
    coefficients = json.loads(args.locked.read_text())
    frame = tables(args.source)
    args.output.mkdir(parents=True, exist_ok=False)
    output = {}
    for target in TARGETS:
        predictions = pd.DataFrame({name: predict(frame, coefficients[target][name]) for name in MODELS},
                                   index=frame.index)
        output[target] = {"metrics": {
            split: {name: metrics(pd.DataFrame({"actual": cohort[target],
                                               "prediction": predictions.loc[cohort.index, name]}), target)
                    for name in MODELS}
            for split, cohort in subsets(frame)}, "decision": gate(frame, predictions, target)}
        pd.concat([frame[KEYS + [target]], predictions], axis=1).to_csv(
            args.output / f"{target}_predictions.csv", index=False)
    with (args.output / "analysis.json").open("x") as handle:
        json.dump(output, handle, indent=2, allow_nan=False)
        handle.write("\n")


if __name__ == "__main__":
    main()
