"""Compare the locked scores after both independent pair rows are available."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.signal_gap import compute_gap

DOMAINS = {"MNIST", "FashionMNIST"}
SCORES = ("early", "spot", "cka", "gap", "constant_text", "constant_vision")


def rho(pairs):
    if len(pairs) < 2:
        return None
    ranks = pd.DataFrame(pairs, columns=["score", "target"]).rank()
    return float(ranks.score.corr(ranks.target)) if ranks.nunique().gt(1).all() else None


def metrics(rows, score):
    usable = [row for row in rows if row["D"] not in (None, 0)]
    scored = [(row[score], row["D"]) for row in usable if row[score] is not None]
    correct = sum(s != 0 and (s > 0) == (d > 0) for s, d in scored)
    pos = [s for s, d in scored if d > 0]
    neg = [s for s, d in scored if d < 0]
    auc = (sum(float(p > n) + .5 * (p == n) for p in pos for n in neg) / (len(pos) * len(neg))
           if pos and neg else None)
    return {"correct": correct, "support": len(usable), "finite": len(scored),
            "auroc": auc, "spearman": rho(scored)}


def summarize(rows):
    return {score: metrics(rows, score) for score in SCORES}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--development", type=Path, required=True,
                        help="Tracked crossmodal_con/pair_parameters.csv from commit 274f65f")
    args = parser.parse_args()
    rows = json.loads((args.run / "targets_and_scores.json").read_text())
    if len(rows) != 2 or {(row["O"], row["N"]) for row in rows} != {
        (old, new) for old in DOMAINS for new in DOMAINS if old != new
    }:
        raise ValueError("Both registered directions must be present exactly once.")
    reference = pd.read_csv(args.development, usecols=["pre_Gap_V", "pre_Gap_L"])
    if len(reference) != 12 or (reference.mean() <= 0).any():
        raise ValueError("Invalid development-only gap scale.")
    vision_scale, text_scale = reference[["pre_Gap_V", "pre_Gap_L"]].mean()
    with np.load(args.run / "gap_features.npz") as data:
        gap_v = compute_gap(data["i0"], data["i1"])
        gap_l = compute_gap(data["t0"], data["t1"])
    gap_score = float(gap_v / vision_scale - gap_l / text_scale)
    for row in rows:
        row["gap"] = gap_score
    report = {
        "pooled": summarize(rows),
        "by_source": {domain: summarize([row for row in rows if row["O"] == domain])
                      for domain in sorted(DOMAINS)},
        "by_target": {domain: summarize([row for row in rows if row["N"] == domain])
                      for domain in sorted(DOMAINS)},
        "delete_domain": {domain: summarize([row for row in rows if domain not in (row["O"], row["N"])])
                          for domain in sorted(DOMAINS)},
        "tower_drift_spearman": {tower: rho([(row[f"drift_{tower}"], row[f"F_{tower}"])
                                            for row in rows if row[f"drift_{tower}"] is not None])
                                 for tower in ("V", "L")},
        "gap": {"vision": gap_v, "text": gap_l, "vision_scale": float(vision_scale),
                "text_scale": float(text_scale)},
        "pairs": rows,
    }
    out = args.run / "analysis.json"
    with out.open("x") as handle:
        json.dump(report, handle, indent=2, allow_nan=False)
    print(out)


if __name__ == "__main__":
    main()
