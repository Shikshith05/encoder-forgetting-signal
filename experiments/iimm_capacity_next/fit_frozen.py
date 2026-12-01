"""Fit only on the completed first short-update grid and freeze the candidate."""
from argparse import ArgumentParser
import json
from pathlib import Path

from experiments.iimm_formula_comparison.evaluate import TARGETS, fit
from experiments.iimm_formula_next.evaluate import tables

MODELS = {
    "mean": ([], 0.0), "iimm": (["pre_IIMM_B"], 0.0),
    "zero_shot": (["pre_zs_acc_B_train"], 0.0),
    "iimm_capacity": (["pre_IIMM_B", "pre_old_accuracy"], 1.0),
}


def capacity(frame):
    old = frame[["O", "N", "seed", "pre_zs_acc_B_train"]].rename(columns={
        "O": "N", "N": "O", "pre_zs_acc_B_train": "pre_old_accuracy"})
    return frame.merge(old, on=["O", "N", "seed"], validate="one_to_one")


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--development", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    frame = capacity(tables(args.development))
    locked = {target: {name: fit(frame, target, columns, alpha) for name, (columns, alpha) in MODELS.items()}
              for target in TARGETS}
    with args.output.open("x") as handle:
        json.dump(locked, handle, indent=2, allow_nan=False)
        handle.write("\n")


if __name__ == "__main__":
    main()
