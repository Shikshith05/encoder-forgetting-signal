"""Select a CLIP checkpoint with paired old-task accuracy bounds."""
from itertools import product

import numpy as np
from scipy.stats import beta

COEFFICIENTS = tuple(product((0.0, 0.5, 1.0), repeat=2))
SOURCE = (0.0, 0.0)
FULL = (1.0, 1.0)
COMMON = tuple(key for key in COEFFICIENTS if key[0] == key[1])
ENDPOINTS = tuple(key for key in COEFFICIENTS if 0.5 not in key)
BUDGET_PP = 5.0
TAIL = 0.05 / (2 * (len(COEFFICIENTS) - 1))


def paired_loss(reference, candidate):
    """Return point and simultaneous-policy upper bounds in percentage points."""
    n = len(reference)
    lost = np.count_nonzero(reference & ~candidate)
    regained = np.count_nonzero(~reference & candidate)
    upper_lost = 1.0 if lost == n else beta.isf(TAIL, lost + 1, n - lost)
    lower_regained = 0.0 if regained == 0 else beta.ppf(TAIL, regained, n - regained + 1)
    return 100 * (lost - regained) / n, 100 * (upper_lost - lower_regained)


def score_candidates(old, new):
    """Score fixed candidates using held-aside old and new calibration outcomes."""
    scores = {}
    for key in COEFFICIENTS:
        loss, upper = (0.0, 0.0) if key == SOURCE else paired_loss(old[SOURCE], old[key])
        scores[key] = {"old_loss_pp": loss, "old_upper_pp": upper,
                       "new_accuracy": int(np.count_nonzero(new[key]))}
    return scores


def choose(scores, allowed=COEFFICIENTS):
    """Use the new-task objective within the prespecified old-task loss budget."""
    eligible = (key for key in allowed if scores[key]["old_upper_pp"] <= BUDGET_PP)
    return min(eligible, key=lambda key: (-scores[key]["new_accuracy"],
                                         scores[key]["old_loss_pp"], key != SOURCE, key))
