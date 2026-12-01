"""Dataset-vertex resampling for the locked four-domain grid."""
from itertools import product
import numpy as np

DOMAINS = ("CIFAR10", "KMNIST", "USPS", "UCMerced")
SEEDS = (0, 1, 2)


def expect_grid(frame):
    keys = list(zip(frame.O, frame.N, frame.seed))
    expected = {(old, new, seed) for old in DOMAINS for new in DOMAINS
                for seed in SEEDS if old != new}
    if len(keys) != 36 or set(keys) != expected:
        raise ValueError("Expected exactly one row for each of the 36 locked pairs and seeds.")


def subsets(frame):
    yield "pooled", frame
    for domain in DOMAINS:
        yield f"source:{domain}", frame[frame.O == domain]
        yield f"target:{domain}", frame[frame.N == domain]
        yield f"without:{domain}", frame[(frame.O != domain) & (frame.N != domain)]
    for seed in SEEDS:
        yield f"seed:{seed}", frame[frame.seed == seed]


def vertex_draws(frame, difference):
    if not len(frame):
        return np.empty((0, difference.shape[1]))
    index = {name: i for i, name in enumerate(DOMAINS)}
    old = np.array([index[name] for name in frame.O])
    new = np.array([index[name] for name in frame.N])
    counts = np.array([[draw.count(i) for i in range(len(DOMAINS))]
                       for draw in product(range(len(DOMAINS)), repeat=len(DOMAINS))])
    weights = counts[:, old] * counts[:, new]
    support = weights.sum(axis=1) > 0
    weights = weights[support]
    return (weights @ difference) / weights.sum(axis=1, keepdims=True)


def both_signs_in_seeds(frame):
    return all(frame.loc[frame.delta * sign > 0, "seed"].nunique() >= 2 for sign in (-1, 1))
