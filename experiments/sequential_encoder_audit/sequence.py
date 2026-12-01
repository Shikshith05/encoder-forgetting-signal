"""Plan annotation batches and stop when signed encoder dominance is resolved."""
import numpy as np

from experiments.disagreement_audit.audit import estimate_counts

LOOKS = (32, 64, 128, 256)
TAIL = 0.05 / (4 * len(LOOKS))


def look_sizes(stratum_size):
    return tuple(count for count in LOOKS if count < stratum_size) + (stratum_size,)


def decision(scores, stratum_size, pool_size):
    """Return the current signed estimate and the next useful batch size."""
    scores = np.asarray(scores)
    if not 0 <= stratum_size <= pool_size or pool_size < 1 or scores.ndim != 1:
        raise ValueError("Supply one-dimensional scores and a valid audit pool.")
    looks = look_sizes(stratum_size)
    if len(scores) not in looks or not np.isin(scores, (-1, 0, 1)).all():
        raise ValueError("Supply signed correctness scores at a scheduled label count.")
    plus = int(np.count_nonzero(scores == 1))
    minus = int(np.count_nonzero(scores == -1))
    result = estimate_counts(pool_size, stratum_size, len(scores), plus, minus, TAIL)
    next_size = None
    if result["verdict"] == "inconclusive":
        next_size = looks[looks.index(len(scores)) + 1] - len(scores)
    return {**result, "next_batch": next_size, "census": len(scores) == stratum_size}


def replay(ordered_scores, pool_size):
    """Replay scheduled looks against a fixed finite population."""
    for count in look_sizes(len(ordered_scores)):
        result = decision(ordered_scores[:count], len(ordered_scores), pool_size)
        if result["next_batch"] is None:
            return result
