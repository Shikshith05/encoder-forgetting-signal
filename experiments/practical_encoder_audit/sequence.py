"""Decide whether the signed encoder difference exceeds a practical margin."""
from functools import lru_cache
from math import isfinite

import numpy as np
from scipy.stats import hypergeom

LOOKS = (16, 32, 64, 128, 256)
TAIL = 0.05 / (2 * len(LOOKS))
DEFAULT_MARGIN_PP = 5.0


def look_sizes(size):
    return tuple(k for k in (0, *LOOKS) if k < size) + (size,)


def classify(lower, upper, margin):
    if lower > margin:
        return "vision"
    if upper < -margin:
        return "text"
    if lower >= -margin and upper <= margin:
        return "practical tie"
    return "inconclusive"


def lower_sum(plus, minus, labeled, stratum_size):
    """Invert the worst feasible null tail for the signed finite-population sum."""
    informative = plus + minus
    signed = plus - minus
    remaining = stratum_size - labeled
    lo, hi = signed - remaining, signed + remaining
    if plus == 0 or remaining == 0:
        return lo
    totals = np.arange(informative, informative + remaining + 1)
    while lo < hi:
        bound = (lo + hi) // 2
        max_plus = np.minimum(totals, (totals + bound) // 2)
        feasible = max_plus >= plus
        tail = hypergeom.sf(plus - 1, totals[feasible], max_plus[feasible], informative)
        if tail.size and tail.max() > TAIL:
            hi = bound
        else:
            lo = bound + 1
    return lo


@lru_cache(maxsize=16384)
def paired_interval(plus, minus, labeled, size):
    """Give lower and upper bounds for the signed total in the chosen stratum."""
    lower = lower_sum(plus, minus, labeled, size)
    upper = -lower_sum(minus, plus, labeled, size)
    if lower > upper:
        # A disjoint inversion gives no usable interval. Retain the deterministic bounds.
        remaining = size - labeled
        return plus - minus - remaining, plus - minus + remaining
    return lower, upper


def inspect(scores, stratum_size, pool_size, margin=DEFAULT_MARGIN_PP):
    values = np.asarray(scores)
    if not 0 <= stratum_size <= pool_size or pool_size < 1 or values.ndim != 1:
        raise ValueError("Supply a valid pool and one-dimensional correctness scores.")
    if not isfinite(margin) or not 0 <= margin <= 100:
        raise ValueError("Use a practical margin from 0 to 100 percentage points.")
    looks = look_sizes(stratum_size)
    labeled = len(values)
    if labeled not in looks or not np.isin(values, (-1, 0, 1)).all():
        raise ValueError("Supply signed correctness scores at a scheduled labeling count.")
    plus = int(np.count_nonzero(values == 1))
    minus = int(np.count_nonzero(values == -1))
    low, high = paired_interval(plus, minus, labeled, stratum_size)
    low_pp, high_pp = 100 * low / pool_size, 100 * high / pool_size
    verdict = classify(low_pp, high_pp, margin)
    next_batch = None
    if verdict == "inconclusive":
        next_batch = looks[looks.index(labeled) + 1] - labeled
    point = None
    if labeled:
        point = 100 * (plus - minus) * stratum_size / (pool_size * labeled)
    elif not stratum_size:
        point = 0.0
    return {"signed_pp": point, "lower_pp": low_pp, "upper_pp": high_pp,
            "labels": labeled, "verdict": verdict, "next_batch": next_batch,
            "census": labeled == stratum_size, "margin_pp": margin}


def replay(ordered_scores, pool_size, margin=DEFAULT_MARGIN_PP):
    for count in look_sizes(len(ordered_scores)):
        outcome = inspect(ordered_scores[:count], len(ordered_scores), pool_size, margin)
        if outcome["next_batch"] is None:
            return outcome
