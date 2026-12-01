"""Reproduce descriptive checks discussed after the locked decision analysis."""
from argparse import ArgumentParser
from collections import Counter
import json
from pathlib import Path

import numpy as np

from experiments.diagnostic_decisions.evaluate import load_cases
from experiments.diagnostic_decisions.policy import (
    CORNERS, POINTS, choices, counterfactual_family, signed_family, weights,
)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    cases = load_cases(args.run)
    errors = {field: [] for field in ("new_gain", "old_loss", "flips")}
    switches = Counter()
    for case in cases:
        cal = case["cal"]
        for candidate, point in POINTS.items():
            if candidate in CORNERS:
                continue
            for field, rows in errors.items():
                forecast = np.dot(weights(point), [cal[corner][field] for corner in CORNERS])
                rows.append(abs(cal[candidate][field] - forecast))
        selected = choices(cal)
        switches["signed_vs_counterfactual_family"] += signed_family(cal) != counterfactual_family(cal)
        switches["signed_vs_fixed_text_action"] += selected["signed"] != selected["text-damped"]
        switches["counterfactual_vs_fixed_text_action"] += selected["counterfactual"] != selected["text-damped"]
    print(json.dumps({"cases": len(cases), "mean_absolute_proxy_error": {k: float(np.mean(v)) for k, v in errors.items()},
                      "switches": dict(switches)}, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
