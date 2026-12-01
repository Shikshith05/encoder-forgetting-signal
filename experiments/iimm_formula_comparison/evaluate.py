"""Evaluate locked IIMM formulas on dataset-disjoint folds and an optional feasibility block."""
import argparse
from itertools import combinations
import json
from pathlib import Path

import numpy as np
import pandas as pd

DEV = frozenset({"OxfordIIITPet", "Flowers102", "EuroSAT", "DTD"})
FEASIBILITY = frozenset({"MNIST", "FashionMNIST"})
KEYS = ["O", "N"]
TARGETS = ("total", "encoder_difference")
MODELS = {
    "mean": ([], 0.0),
    "iimm": (["pre_IIMM_B"], 0.0),
    "zero_shot": (["pre_zs_acc_B_train"], 0.0),
    "weighted_iimm": (["pre_S_inter_B", "pre_S_intra_B"], 1.0),
    "iimm_cms": (["pre_IIMM_B", "pre_CMS"], 1.0),
}
INPUTS = list(dict.fromkeys(col for columns, _ in MODELS.values() for col in columns))


def validate(features, targets, domains):
    x = features[KEYS + INPUTS].copy()
    y = targets[KEYS + ["total", "F_V", "F_L"]].copy()
    frame = x.merge(y, on=KEYS, how="outer", validate="one_to_one", indicator=True)
    expected = {(a, b) for a in domains for b in domains if a != b}
    if set(zip(frame.O, frame.N)) != expected or not frame["_merge"].eq("both").all():
        raise ValueError("The feature and target tables must cover the registered pairs exactly.")
    if not np.isfinite(frame[INPUTS + ["total", "F_V", "F_L"]].to_numpy(float)).all():
        raise ValueError("All registered input and target values must be finite.")
    if not np.allclose(frame.pre_IIMM_B, (frame.pre_S_inter_B + frame.pre_S_intra_B) / 2, atol=1e-10):
        raise ValueError("The IIMM inputs do not match the two-component definition.")
    if not np.allclose(frame.total, frame.F_V + frame.F_L, atol=1e-6):
        raise ValueError("The Shapley contributions do not add to total forgetting.")
    return frame.assign(encoder_difference=frame.F_V - frame.F_L).drop(columns="_merge")


def fit(frame, target, columns, alpha):
    y = frame[target].to_numpy(float)
    if not columns:
        return {"intercept": float(y.mean()), "slopes": {}}
    x = frame[columns].to_numpy(float)
    means, deviations = x.mean(0), x.std(0)
    deviations = np.where(deviations > 0, deviations, 1)
    standardized = (x - means) / deviations
    response = y - y.mean()
    if alpha:
        standardized_slopes = np.linalg.solve(
            standardized.T @ standardized + alpha * np.eye(len(columns)),
            standardized.T @ response,
        )
    else:
        standardized_slopes = np.linalg.lstsq(standardized, response, rcond=None)[0]
    slopes = standardized_slopes / deviations
    return {"intercept": float(y.mean() - means @ slopes),
            "slopes": dict(zip(columns, map(float, slopes), strict=True))}


def predict(frame, model):
    score = np.full(len(frame), model["intercept"])
    for column, weight in model["slopes"].items():
        score += weight * frame[column].to_numpy(float)
    return score


def metrics(predictions, target):
    actual = predictions.actual
    predicted = predictions.prediction
    ranks = pd.DataFrame({"actual": actual, "prediction": predicted}).rank()
    result = {
        "n": len(actual), "mae_pp": float((actual - predicted).abs().mean()),
        "spearman": float(ranks.actual.corr(ranks.prediction))
        if (ranks.nunique() > 1).all() else None,
    }
    if target == "encoder_difference":
        use = actual != 0
        positives, negatives = predicted[actual > 0].to_numpy(), predicted[actual < 0].to_numpy()
        deltas = positives[:, None] - negatives[None, :]
        result.update(sign_n=int(use.sum()),
                      sign_accuracy=float((np.sign(actual[use]) == np.sign(predicted[use])).mean())
                      if use.any() else None,
                      auroc=float(((deltas > 0) + .5 * (deltas == 0)).mean())
                      if deltas.size else None)
    return result


def score(train, test, fold, fitted=None):
    predictions, fits = [], []
    for target in TARGETS:
        for name, (columns, alpha) in MODELS.items():
            formula = fit(train, target, columns, alpha) if fitted is None else fitted[target][name]
            fits.append({"fold": fold, "target": target, "model": name, "train_n": len(train), **formula})
            out = test[KEYS].copy()
            out["actual"] = test[target]
            out["prediction"] = predict(test, formula)
            out["fold"], out["target"], out["model"] = fold, target, name
            predictions.append(out)
    return pd.concat(predictions, ignore_index=True), fits


def disjoint_scores(frame):
    predictions, fits = [], []
    for pair in combinations(sorted(DEV), 2):
        held = frozenset(pair)
        training = DEV - held
        fit_rows = frame[frame.O.isin(training) & frame.N.isin(training)]
        test_rows = frame[frame.O.isin(held) & frame.N.isin(held)]
        if len(fit_rows) != 2 or len(test_rows) != 2:
            raise ValueError("Unexpected pair counts in strict dataset-disjoint fold.")
        rows, coefficients = score(fit_rows, test_rows, " + ".join(pair))
        predictions.append(rows)
        fits.extend(coefficients)
    return pd.concat(predictions, ignore_index=True), fits


def summarize(predictions, domains):
    output = {"models": {}, "per_fold": {}}
    for (target, name), rows in predictions.groupby(["target", "model"]):
        dropped = {}
        for domain in sorted(domains):
            subset = rows[(rows.O != domain) & (rows.N != domain)]
            dropped[domain] = metrics(subset, target) if len(subset) else None
        output["models"].setdefault(target, {})[name] = {"pooled": metrics(rows, target),
                                                          "delete_domain": dropped}
    for (fold, target, name), rows in predictions.groupby(["fold", "target", "model"]):
        output["per_fold"].setdefault(fold, {}).setdefault(target, {})[name] = metrics(rows, target)
    return output


def write_json(path, payload):
    with path.open("x") as handle:
        json.dump(payload, handle, allow_nan=False, indent=2)
        handle.write("\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--development", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--heldout-features", type=Path)
    parser.add_argument("--heldout-targets", type=Path)
    args = parser.parse_args()
    if bool(args.heldout_features) != bool(args.heldout_targets):
        parser.error("Supply both feasibility input tables together.")
    args.output.mkdir(parents=True, exist_ok=False)
    dev = pd.read_csv(args.development)
    frame = validate(dev, dev, DEV)
    predictions, fits = disjoint_scores(frame)
    predictions.to_csv(args.output / "development_predictions.csv", index=False)
    write_json(args.output / "fold_coefficients.json", fits)
    write_json(args.output / "development_metrics.json", summarize(predictions, DEV))
    frozen = {target: {name: fit(frame, target, cols, alpha) for name, (cols, alpha) in MODELS.items()}
              for target in TARGETS}
    write_json(args.output / "locked_coefficients.json", frozen)
    if args.heldout_features:
        heldout = validate(pd.read_json(args.heldout_features), pd.read_json(args.heldout_targets), FEASIBILITY)
        rows, _ = score(frame, heldout, "independent two-direction feasibility block", frozen)
        rows.to_csv(args.output / "feasibility_predictions.csv", index=False)
        write_json(args.output / "feasibility_metrics.json", summarize(rows, FEASIBILITY))
    print(args.output)


if __name__ == "__main__":
    main()
