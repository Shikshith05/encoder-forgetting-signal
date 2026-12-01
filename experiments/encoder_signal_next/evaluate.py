"""Evaluate locked encoder scores, with dataset-block uncertainty and control comparisons."""
from argparse import ArgumentParser
from hashlib import file_digest
from itertools import combinations
import json
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.encoder_signal_next.statistics import DOMAINS, SEEDS, both_signs_in_seeds, expect_grid, subsets, vertex_draws
from src.signal_gap import fit_gaussian_ledoit_wolf, frechet_distance

METHODS = ("loss_response", "margin_probe", "gap", "majority", "iimm", "drift")
CANDIDATES = ("loss_response", "margin_probe")
CONTROLS = ("majority", "gap", "iimm")
DEVELOPMENT_SHA256 = "34143e12a39387353727e6d193f5114b80f3e58edaf0b92428a51a952a967e0a"


def load(run, development, domains=DOMAINS):
    with development.open("rb") as handle:
        if file_digest(handle, "sha256").hexdigest() != DEVELOPMENT_SHA256:
            raise ValueError("Baseline constants require the registered development export.")
    features = pd.concat([pd.read_json(run / f"inputs-{seed}.json") for seed in SEEDS])
    expect_grid(features, domains)
    scores = pd.DataFrame([json.loads(path.read_text()) for path in sorted(run.glob("pair-*.json"))])
    expect_grid(scores, domains)
    scores = scores.merge(features[["O", "N", "seed", "pre_IIMM_B"]],
                          on=["O", "N", "seed"], validate="one_to_one")
    scores["delta"] = scores.F_V - scores.F_L
    if not np.allclose(scores.total, scores.F_V + scores.F_L, atol=1e-6):
        raise ValueError("Invalid Shapley sums.")
    reference = pd.read_csv(development)
    delta = reference.F_V - reference.F_L
    magnitude = float(delta.abs().mean())
    majority = 1 if (delta > 0).sum() >= (delta < 0).sum() else -1
    x = reference.pre_IIMM_B.to_numpy()
    slope = np.linalg.lstsq((x - x.mean())[:, None], delta.to_numpy() - delta.mean(), rcond=None)[0][0]
    scores["iimm"] = float(delta.mean() - slope * x.mean()) + slope * scores.pre_IIMM_B
    scores["majority"] = majority * magnitude

    scales = reference[["pre_Gap_V", "pre_Gap_L"]].mean().to_numpy()
    gaps = {}
    for seed in SEEDS:
        with np.load(run / f"geometry-{seed}.npz") as geometry:
            gaussians = {field: fit_gaussian_ledoit_wolf(geometry[field])
                         for field in geometry.files}
        for a, b in combinations(domains, 2):
            distances = [frechet_distance(*gaussians[f"{a}_{side}"], *gaussians[f"{b}_{side}"])
                         for side in ("image", "text")]
            v, t = np.array(distances) / scales
            gaps[a, b, seed] = gaps[b, a, seed] = float(np.tanh(v - t) * magnitude)
    scores["gap"] = [gaps[key] for key in zip(scores.O, scores.N, scores.seed)]
    for name in (*CANDIDATES, "drift"):
        scores[name] = scores[name].astype(float) * magnitude
    return scores, {"absolute_delta_mean": magnitude, "majority_sign": majority,
                    "gap_scales": scales.tolist(), "iimm_slope": float(slope),
                    "iimm_intercept": float(delta.mean() - slope * x.mean())}


def metric(frame, name):
    target, pred = frame.delta, frame[name]
    is_binary = target != 0
    good = (np.sign(target) == np.sign(pred)) & is_binary
    scores = pred[pred.notna()]
    actual = target.loc[scores.index]
    ranks = pd.DataFrame({"actual": actual, "score": scores}).rank()
    pos, neg = scores[actual > 0].to_numpy(), scores[actual < 0].to_numpy()
    comparisons = pos[:, None] - neg[None, :]
    return {"n": len(frame), "sign_n": int(is_binary.sum()), "ties": int((~is_binary).sum()),
            "correct": int(good.sum()), "sign_accuracy": float(good.sum() / is_binary.sum())
            if is_binary.any() else None,
            "auroc": float(((comparisons > 0) + .5 * (comparisons == 0)).mean())
            if comparisons.size else None,
            "spearman": float(ranks.actual.corr(ranks.score)) if (ranks.nunique() > 1).all() else None,
            "mae_pp": float((target - pred.fillna(0)).abs().mean()) if len(frame) else None}


def paired(frame, name, heldout_oracle):
    sample = frame[frame.delta != 0]
    truth = np.sign(sample.delta)
    candidate = (np.sign(sample[name]) == truth).to_numpy(float)
    baseline = np.column_stack([(np.sign(sample[key]) == truth).to_numpy(float) for key in CONTROLS])
    differences = candidate[:, None] - baseline
    draws = vertex_draws(sample, differences)
    lower = float(np.quantile(draws.min(axis=1), .025)) if draws.size else None
    per_control = dict(zip(CONTROLS, map(float, differences.mean(axis=0)), strict=True)) if len(sample) else {}
    deletes = {}
    for domain in DOMAINS:
        keep = (sample.O != domain) & (sample.N != domain)
        deletes[domain] = list(map(float, differences[keep].mean(axis=0))) if keep.any() else None
    accuracy = float(candidate.mean()) if len(sample) else None
    qualifies = bool(lower is not None and lower > 0 and both_signs_in_seeds(frame)
                     and accuracy > heldout_oracle
                     and all(row is not None and min(row) > 0 for row in deletes.values()))
    return {"lower": lower, "bootstrap_n": len(draws), "paired_gain": per_control,
            "delete_dataset_gain": deletes, "qualified": qualifies}


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--development", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    frame, constants = load(args.run, args.development)
    truth = frame.loc[frame.delta != 0, "delta"]
    oracle = float(max((truth > 0).mean(), (truth < 0).mean())) if len(truth) else None
    output = {"metrics": {key: {name: metric(block, name) for name in METHODS}
                          for key, block in subsets(frame)},
              "development_constants": constants, "vision": int((truth > 0).sum()),
              "text": int((truth < 0).sum()), "heldout_constant_majority": oracle,
              "decisions": {name: paired(frame, name, oracle) for name in CANDIDATES}}
    with args.output.open("x") as handle:
        json.dump(output, handle, indent=2, allow_nan=False)
        handle.write("\n")


if __name__ == "__main__":
    main()
