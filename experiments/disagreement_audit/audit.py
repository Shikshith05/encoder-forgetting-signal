"""Estimate signed encoder dominance from labeled disagreements."""
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from scipy.stats import hypergeom


@dataclass(frozen=True)
class AuditPlan:
    pool_size: int
    disagreements: int
    indices: np.ndarray
    pf: np.ndarray
    fp: np.ndarray


def plan(pf, fp, budget, seed=1729):
    """Select examples to label using only the two mixed predictions."""
    pf, fp = np.asarray(pf), np.asarray(fp)
    if pf.ndim != 1 or pf.shape != fp.shape or not len(pf):
        raise ValueError("Provide two nonempty, aligned one-dimensional prediction arrays.")
    if not isinstance(budget, (int, np.integer)) or budget < 1:
        raise ValueError("Provide a positive integer annotation budget.")
    eligible = np.flatnonzero(pf != fp)
    selected = eligible
    if budget < len(eligible):
        selected = np.sort(np.random.default_rng(seed).choice(eligible, size=budget, replace=False))
    return AuditPlan(len(pf), len(eligible), selected, pf[selected], fp[selected])


@lru_cache(maxsize=16384)
def count_interval(population, sample_size, observed, tail=0.0125):
    """Invert both hypergeometric tails for a fixed unknown success count."""
    lo, hi = observed, population - sample_size + observed
    left, right = lo, hi
    while left < right:
        mid = (left + right) // 2
        if hypergeom.sf(observed - 1, population, mid, sample_size) > tail:
            right = mid
        else:
            left = mid + 1
    lower = left
    left, right = lo, hi
    while left < right:
        mid = (left + right + 1) // 2
        if hypergeom.cdf(observed, population, mid, sample_size) > tail:
            left = mid
        else:
            right = mid - 1
    return lower, left


def estimate(audit_plan, selected_labels):
    """Score just the requested labels, in the order returned by the plan."""
    labels = np.asarray(selected_labels)
    if labels.shape != audit_plan.indices.shape:
        raise ValueError("Supply exactly the requested labels in the plan order.")
    plus = int(np.count_nonzero(audit_plan.pf == labels))
    minus = int(np.count_nonzero(audit_plan.fp == labels))
    return estimate_counts(audit_plan.pool_size, audit_plan.disagreements, len(labels), plus, minus)


def estimate_counts(pool_size, count, observed, plus, minus, tail=0.0125):
    """Bound a signed mean using counts in a known stratum."""
    scale = 100 / pool_size
    if observed == count:
        signed = (plus - minus) * scale
        lower, upper = signed, signed
    else:
        signed = count * (plus - minus) / observed * scale
        low_plus, high_plus = count_interval(count, observed, plus, tail)
        low_minus, high_minus = count_interval(count, observed, minus, tail)
        remaining = count - observed
        lower = max(plus - minus - remaining, low_plus - high_minus) * scale
        upper = min(plus - minus + remaining, high_plus - low_minus) * scale
    verdict = "vision" if lower > 0 else "text" if upper < 0 else "tie" if lower == upper == 0 else "inconclusive"
    return {"signed_pp": signed, "lower_pp": lower, "upper_pp": upper,
            "labels": observed, "verdict": verdict}
