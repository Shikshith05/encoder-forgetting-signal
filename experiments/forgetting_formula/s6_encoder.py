"""Step 6: which encoder forgets more? Scores prereg_encoder.md. CPU only.

python s6_encoder.py --freeze   fit on the 12 development pairs and write encoder_frozen.json (done once)
python s6_encoder.py            score the 16 test pairs from pair_parameters_30.csv
"""
from __future__ import annotations
import argparse, io, itertools, json, subprocess
import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr
from common_ff import HERE, OLD, REPO, RES

FROZEN = HERE / "encoder_frozen.json"
DEV_SRC = "origin/cross-modal-implementation:experiments/crossmodal_con/pair_parameters.csv"
SEEN = [("OxfordIIITPet", "CIFAR100"), ("OxfordIIITPet", "SVHN")]
ZS, GAP = "pre_zs_acc_A_train", "pre_Gap_diff"
# predictor -> list of (target, sign, inputs); the prediction of S is the signed sum of the fits
SPEC = {"E0": [("S", 1, [])], "E1": [("S", 1, [ZS])], "E2": [("S", 1, [GAP])], "E3": [("S", 1, [ZS, GAP])],
        "E4": [("F_V", 1, ["pre_Con_TT"]), ("F_L", -1, ["thA_text_overlap"])], "E5": [("S", 1, ["pre_IIMM_B"])]}
CONTROLS = ["E0", "E2", "E5"]


def prepare(df):
    df = df.copy()
    df["S"] = df["F_V"] - df["F_L"]
    df[GAP] = df["pre_Gap_V"] - df["pre_Gap_L"]
    return df


def design(df, cols):
    return np.column_stack([np.ones(len(df))] + [df[c].to_numpy(float) for c in cols])


def fit(dev):
    return {e: [np.linalg.lstsq(design(dev, c), dev[t].to_numpy(float), rcond=None)[0].tolist() for t, _, c in parts]
            for e, parts in SPEC.items()}


def predict(df, e, coef):
    return sum(s * (design(df, c) @ np.array(b)) for (_, s, c), b in zip(SPEC[e], coef[e]))


def auroc(score, pos):
    n = int(pos.sum())
    if n in (0, len(pos)):
        return float("nan")
    r = rankdata(np.round(score, 9))
    return float((r[pos].sum() - n * (n + 1) / 2) / (n * (len(pos) - n)))


def rho(a, b):
    return float(spearmanr(a, b)[0]) if np.std(a) > 1e-9 and np.std(b) > 1e-9 else float("nan")


def source_permutation_p(df, coef):
    """Exact one-sided p: reassign the old-dataset accuracies among the old datasets."""
    val = df.groupby("O")[ZS].first()
    assert df.groupby("O")[ZS].nunique().max() == 1
    stats = []
    for perm in itertools.permutations(val.to_numpy()):
        q = df.assign(**{ZS: df["O"].map(dict(zip(val.index, perm)))})
        stats.append(rho(predict(q, "E1", coef), df["S"]))
    return float(np.mean(np.array(stats) >= stats[0] - 1e-12)), len(stats)   # stats[0] is the identity


def score(test, coef):
    use = ((test["S"] != 0) & (test["total"] > 1)).to_numpy()
    pos = (test["S"] > 0).to_numpy()[use]
    rows = []
    for e in SPEC:
        h = predict(test, e, coef)
        rows.append({"predictor": e, "MAE": float(np.abs(h - test["S"]).mean()),
                     "sign_correct": int(((h[use] > 0) == pos).sum()), "n_sign": int(use.sum()),
                     "AUROC": auroc(h[use], pos), "Spearman": rho(h, test["S"])})
    tab = pd.DataFrame(rows).set_index("predictor")
    p, n = source_permutation_p(test, coef)
    constant = int(max(pos.sum(), (~pos).sum()))
    checks = {"size": bool((tab.loc["E1", "MAE"] < tab.loc[CONTROLS, "MAE"]).all()),
              "direction": bool(tab.loc["E1", "sign_correct"] > constant), "not_chance": bool(p <= 0.05)}
    return tab, {"n_pairs": len(test), "vision_led": int(pos.sum()), "best_constant_correct": constant,
                 "permutation_p": p, "permutations": n, "checks": checks,
                 "verdict": "PASS" if all(checks.values()) else "NOT SHOWN"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--freeze", action="store_true")
    if ap.parse_args().freeze:
        if FROZEN.exists():
            raise SystemExit("encoder_frozen.json already exists; it must not be refitted.")
        txt = subprocess.run(["git", "-C", str(REPO), "show", DEV_SRC], capture_output=True, text=True, check=True).stdout
        dev = prepare(pd.read_csv(io.StringIO(txt)))
        assert len(dev) == 12 and set(dev.O) | set(dev.N) == set(OLD)
        FROZEN.write_text(json.dumps({"fitted_on": "12 grid12 development pairs", "target": "S = F_V - F_L (points)",
                                      "form": {e: [[t, s, ["intercept"] + c] for t, s, c in v] for e, v in SPEC.items()},
                                      "coefficients": fit(dev)}, indent=2))
        print(FROZEN.read_text())
        return
    coef = json.loads(FROZEN.read_text())["coefficients"]
    D = prepare(pd.read_csv(HERE / "pair_parameters_30.csv"))
    seen = np.array([(o, n) in SEEN for o, n in zip(D.O, D.N)])
    test = D[(D.set == "test") & ~seen].reset_index(drop=True)
    assert len(test) == 16 and test["S"].notna().all()
    tab, res = score(test, coef)
    res["E1_without_each_old_dataset"] = {o: {"MAE": float(np.abs(predict(g, "E1", coef) - g["S"]).mean()),
                                              "Spearman": rho(predict(g, "E1", coef), g["S"])}
                                          for o in sorted(test.O.unique()) for g in [test[test.O != o]]}
    pairs = D.loc[D.set == "test", ["O", "N", "total", "F_V", "F_L", "S"]].copy()
    pairs["excluded"] = seen[(D.set == "test").to_numpy()]
    for e in SPEC:
        pairs[e] = predict(D[D.set == "test"], e, coef)
    tab.to_csv(RES / "encoder_table.csv")
    pairs.to_csv(RES / "encoder_predictions.csv", index=False)
    (RES / "encoder_primary.json").write_text(json.dumps(res, indent=2))
    print(tab.round(3).to_string())
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
