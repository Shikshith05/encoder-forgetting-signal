"""Common release utility, scoped candidate budget, and locked decision rules."""
from itertools import product

import numpy as np

FAMILIES = ("shared", "vision-damped", "text-damped")
ALPHAS = (.2, .4, .6, .8)
KEEP = "keep"
FULL = "full"
CORNERS = ("keep", "text-only", "vision-only", "full")
POINTS = dict(zip(CORNERS, product((0., 1.), repeat=2), strict=True))
for family in FAMILIES:
    for i, a in enumerate(ALPHAS, start=1):
        POINTS[f"{family}-{i}"] = {
            "shared": (a, a), "vision-damped": (a ** 2, a), "text-damped": (a, a ** 2),
        }[family]

LOSS_BUDGET = 5.
FLIP_BUDGET = 10.
TOL = 1e-10


def candidate_ids(family):
    return (KEEP, FULL, *(f"{family}-{i}" for i in range(1, len(ALPHAS) + 1)))


def utility(metrics):
    return metrics["new_gain"] - max(0., metrics["old_loss"] - LOSS_BUDGET) - max(0., metrics["flips"] - FLIP_BUDGET)


def violates(metrics):
    return (metrics["old_loss"] > LOSS_BUDGET + TOL or
            metrics["flips"] > FLIP_BUDGET + TOL)


def select(metrics, allowed):
    eligible = [key for key in allowed if key != KEEP and not violates(metrics[key])
                and metrics[key]["new_gain"] > TOL]
    return min(eligible, key=lambda key: (-metrics[key]["new_gain"], metrics[key]["old_loss"],
                                         metrics[key]["flips"], allowed.index(key)), default=KEEP)


def signed_family(calibration):
    signed = calibration["vision-only"]["old_loss"] - calibration["text-only"]["old_loss"]
    return "vision-damped" if signed > TOL else "text-damped" if signed < -TOL else "shared"


def weights(pair):
    v, t = pair
    return ((1 - v) * (1 - t), (1 - v) * t, v * (1 - t), v * t)


def counterfactual_family(calibration):
    predictions = []
    for index, family in enumerate(FAMILIES):
        for key in candidate_ids(family)[2:]:
            coeffs = weights(POINTS[key])
            predicted = {field: float(np.dot(coeffs, [calibration[corner][field] for corner in CORNERS]))
                         for field in ("old_loss", "new_gain", "flips")}
            excess = max(0., predicted["old_loss"] - LOSS_BUDGET) + max(0., predicted["flips"] - FLIP_BUDGET)
            eligible = not violates(predicted) and predicted["new_gain"] > TOL
            predictions.append((not eligible, excess if not eligible else 0., -predicted["new_gain"], index, family))
    return min(predictions)[-1]


def choices(calibration):
    result = {family: select(calibration, candidate_ids(family)) for family in FAMILIES}
    result["signed"] = result[signed_family(calibration)]
    result["counterfactual"] = result[counterfactual_family(calibration)]
    all_candidates = (KEEP, FULL, *(key for key in POINTS if key not in CORNERS))
    result["all-families"] = select(calibration, all_candidates)
    result["no-update"] = KEEP
    result["full-update"] = FULL
    result["protected-retraining"] = select(calibration, (KEEP, "protected-retraining"))
    return result
