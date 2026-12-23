"""Swap-probe forecast: predict total and signed encoder forgetting from the first k updates.

With hybrid accuracies A_pp, A_pf, A_fp, A_ff (letter 1 = vision, letter 2 = text):
    F = A_pp - A_ff               total forgetting, pp
    S = F_V - F_L = A_pf - A_fp   signed encoder difference, pp (identity, not an estimate)
The primary forecast has no fitted parameters: it averages F and S over the probe snapshots.
"""
import itertools

import numpy as np
import pandas as pd

PROBE_STEPS = (8, 12, 16)
KEY = ["O", "N", "lr", "seed"]


def targets(A_pp, A_pf, A_fp, A_ff):
    return A_pp - A_ff, A_pf - A_fp


def probe_table(snapshots, steps=PROBE_STEPS):
    """One row per run: mean F and S over the probe snapshots. Every run needs every step."""
    use = snapshots[snapshots.step.isin(steps)].copy()
    counts = use.groupby(KEY).step.nunique()
    if len(counts) != len(snapshots[KEY].drop_duplicates()) or (counts != len(steps)).any():
        raise ValueError("Every run needs every probe snapshot.")
    use["F_hat"], use["S_hat"] = targets(use.A_pp, use.A_pf, use.A_fp, use.A_ff)
    return use.groupby(KEY, as_index=False)[["F_hat", "S_hat"]].mean()


def fit_control(dev, test, feature, target):
    """Least squares on development runs. log(lr) is included so controls also see the recipe."""
    def design(d):
        columns = [np.ones(len(d))]
        if dev.lr.nunique() > 1:
            columns.append(np.log10(d.lr.to_numpy(float)))
        return np.column_stack(columns + [d[f].to_numpy(float) for f in feature])
    coef = np.linalg.lstsq(design(dev), dev[target].to_numpy(float), rcond=None)[0]
    return design(test) @ coef


CONTROLS = {"recipe mean": [], "IIMM": ["iimm_N"], "zero-shot": ["zs_N"], "gaps": ["gap_v", "gap_l"]}


def vertex_bootstrap(frame, gains):
    """Resample DATASETS, not rows: a run's weight is count(old) * count(new).

    gains: [runs, controls]. Returns, per draw, the smallest mean gain over the controls.
    All draws are enumerated up to 6 datasets; beyond that 20,000 are sampled.
    """
    names = sorted(set(frame.O) | set(frame.N))
    n = len(names)
    old = frame.O.map(names.index).to_numpy()
    new = frame.N.map(names.index).to_numpy()
    if n <= 6:
        draws = np.array(list(itertools.product(range(n), repeat=n)))
    else:
        draws = np.random.default_rng(0).integers(n, size=(20000, n))
    counts = np.stack([(draws == i).sum(1) for i in range(n)], axis=1)
    weights = (counts[:, old] * counts[:, new]).astype(float)
    weights = weights[weights.sum(1) > 0]
    return (weights @ np.asarray(gains) / weights.sum(1, keepdims=True)).min(1)


def score(dev, test, margin=3.0, level=2.5):
    """Test the probe against every control for F and for S. Both frames hold one row per run."""
    out = {}
    for target, guess in (("F", "F_hat"), ("S", "S_hat")):
        truth = test[target].to_numpy(float)
        probe = np.abs(test[guess].to_numpy(float) - truth)
        errors = {k: np.abs(fit_control(dev, test, f, target) - truth) for k, f in CONTROLS.items()}
        gains = np.column_stack([e - probe for e in errors.values()])
        low = float(np.percentile(vertex_bootstrap(test, gains), level))
        worst = float(gains.mean(0).min())
        out[target] = {"n": len(test), "probe_mae": float(probe.mean()),
                       "control_mae": {k: float(e.mean()) for k, e in errors.items()},
                       "gain_vs_best_control": worst, "vertex_low": low,
                       "spearman": float(pd.Series(truth).corr(test[guess].reset_index(drop=True),
                                                               method="spearman")),
                       "pass": bool(worst >= margin and low > 0)}
    return out


def lr_response(runs):
    """Same (O, N, seed), two learning rates: does the forecast follow the measured change?

    Any score computed from frozen embeddings alone predicts zero change here.
    """
    wide = runs.pivot_table(index=["O", "N", "seed"], columns="lr", values=["F", "S", "F_hat", "S_hat"])
    lo, hi = sorted(runs.lr.unique())[0], sorted(runs.lr.unique())[-1]
    out = {}
    for t in ("F", "S"):
        real = wide[t][hi] - wide[t][lo]
        guess = wide[t + "_hat"][hi] - wide[t + "_hat"][lo]
        out[t] = {"n": int(real.notna().sum()), "frozen_mae": float(real.abs().mean()),
                  "probe_mae": float((guess - real).abs().mean()), "spearman": float(real.corr(guess, method="spearman"))}
    return out


def decide(F_hat, tolerance, error_bound):
    """Act on total forgetting. error_bound: 90th percentile of development |F_hat - F|."""
    if F_hat + error_bound <= tolerance:
        return "continue"
    if F_hat - error_bound > tolerance:
        return "switch to the protected update"
    return "continue, re-check at the next snapshot"
