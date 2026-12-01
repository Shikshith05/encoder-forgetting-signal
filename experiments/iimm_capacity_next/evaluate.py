"""Score the frozen source-headroom formula on the second fresh dataset block."""
from argparse import ArgumentParser
from hashlib import file_digest
import json
from pathlib import Path

import pandas as pd

from experiments.iimm_formula_comparison.evaluate import TARGETS, metrics, predict
from experiments.iimm_formula_next.evaluate import gate, tables
from experiments.iimm_formula_next.statistics import subsets
from experiments.iimm_capacity_next.fit_frozen import MODELS, capacity

DOMAINS = ("STL10", "EMNISTLetters", "Caltech101", "PACSPhoto")
SHA256 = "92bce4191da9a9c05923341bd3de7ffa5c1e3a5218f2a7b94a1a554a9620f39c"


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--locked", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    with args.locked.open("rb") as handle:
        if file_digest(handle, "sha256").hexdigest() != SHA256:
            raise ValueError("Unexpected frozen headroom coefficients.")
    locked = json.loads(args.locked.read_text())
    frame = capacity(tables(args.source, DOMAINS))
    args.output.mkdir(parents=True, exist_ok=False)
    output = {}
    for target in TARGETS:
        predictions = pd.DataFrame({name: predict(frame, locked[target][name]) for name in MODELS},
                                   index=frame.index)
        output[target] = {"metrics": {
            subset: {name: metrics(pd.DataFrame({"actual": cohort[target],
                                                "prediction": predictions.loc[cohort.index, name]}), target)
                     for name in MODELS}
            for subset, cohort in subsets(frame, DOMAINS)
        }, "decision": gate(frame, predictions, target, DOMAINS, "iimm_capacity")}
        pd.concat([frame[["O", "N", "seed", target]], predictions], axis=1).to_csv(
            args.output / f"{target}_predictions.csv", index=False)
    with (args.output / "analysis.json").open("x") as handle:
        json.dump(output, handle, indent=2, allow_nan=False)
        handle.write("\n")


if __name__ == "__main__":
    main()
