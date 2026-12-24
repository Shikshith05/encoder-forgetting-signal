"""Step 4b: every parameter for all 30 pairs (CPU). Logic copied from crossmodal_con/compute_params.py
(branch cross-modal-implementation). Image signals use TRAIN images (zs_acc_B_test uses B's TEST);
A's TEST split is never read. Adds `steps` = ceil(n_train_B / batch) (= len(train loader)).
Output: pair_parameters_30.csv (dev 12 + test 18, with ground truth)."""
from __future__ import annotations
import io, math, subprocess, time
import numpy as np
import pandas as pd
from common_ff import FEAT, G12, HERE, OLD, REPO, RES, all_datasets, new_datasets, log, record_runtime
from src.signal_gap import compute_gap, compute_iimm_score, compute_zeroshot_accuracy

SCALE = 100.0
GT_COLS = ["total", "A_pp", "A_pf", "A_fp", "A_ff", "F_V", "F_L", "interaction", "train_seconds", "batch", "lr"]


def load(model, ds, split):
    z = np.load(FEAT / f"{model}_{ds}_{split}.npz", allow_pickle=False)
    return z["I"].astype(np.float64), z["T"].astype(np.float64), z["labels"]


def mean_pairwise(X):
    n = len(X)
    s = X.sum(0)
    return float((s @ s - (X * X).sum()) / (n * (n - 1)))


def task_stats(I, T, y, tag):
    S = I @ T.T
    n = len(y)
    true = S[np.arange(n), y]
    wrong = S.copy()
    wrong[np.arange(n), y] = -np.inf
    logits = SCALE * S
    logits -= logits.max(1, keepdims=True)
    P = np.exp(logits)
    P /= P.sum(1, keepdims=True)
    iimm = compute_iimm_score(I, T, y)
    return {
        f"S_inter_{tag}": iimm["inter"], f"S_intra_{tag}": iimm["intra"], f"IIMM_{tag}": iimm["iimm"],
        f"zs_acc_{tag}_train": compute_zeroshot_accuracy(I, T, y),
        f"margin_{tag}": float((true - wrong.max(1)).mean()),
        f"maxprob_{tag}": float(P.max(1).mean()),
        f"entropy_{tag}": float((-(P * np.log(np.clip(P, 1e-300, None))).sum(1)).mean()),
    }


def pair_params(model, a, b):
    IA, TA, yA = load(model, a, "train")
    IB, TB, yB = load(model, b, "train")
    IBt, TBt, yBt = load(model, b, "test")
    assert np.allclose(TB, TBt)
    r = {}
    r.update(task_stats(IB, TB, yB, "B"))
    r["zs_acc_B_test"] = compute_zeroshot_accuracy(IBt, TB, yBt)
    r["text_intra_B"] = mean_pairwise(TB)
    r["modality_gap_B"] = float(np.linalg.norm(IB.mean(0) - TB.mean(0)))
    r["n_classes_B"] = int(len(TB))
    sa = task_stats(IA, TA, yA, "A")
    for k in ("S_inter_A", "S_intra_A", "IIMM_A", "zs_acc_A_train", "margin_A"):
        r[k] = sa[k]
    r["Con_II"] = float(IA.mean(0) @ IB.mean(0))
    r["Con_TT"] = float(TA.mean(0) @ TB.mean(0))
    r["Con_IT"] = float(IA.mean(0) @ TB.mean(0))
    r["Con_TI"] = float(TA.mean(0) @ IB.mean(0))
    r["CMS"] = (r["Con_IT"] + r["Con_TI"]) / 2
    r["CMS4"] = (r["Con_II"] + r["Con_TT"] + r["Con_IT"] + r["Con_TI"]) / 4
    SBA = IB @ TA.T
    r["cross_inter"] = float(SBA.mean())
    r["nearest_old_label"] = float(SBA.max(1).mean())
    r["text_overlap"] = float((TA @ TB.T).max(1).mean())
    r["Gap_V"] = compute_gap(IA, IB)
    r["Gap_L"] = compute_gap(TA, TB)
    return r


def main():
    t0 = time.perf_counter()
    ds_all = all_datasets()
    news = new_datasets()
    pairs = [(a, b) for a in ds_all for b in ds_all if a != b]
    rows = []
    for a, b in pairs:
        row = {"O": a, "N": b, "set": "test" if (a in news or b in news) else "dev"}
        for prefix, model in (("pre_", "pre"), ("thA_", f"theta_{a}")):
            row.update({prefix + k: v for k, v in pair_params(model, a, b).items()})
        row["n_train_B"] = len(np.load(FEAT / f"pre_{b}_train.npz")["labels"])
        rows.append(row)
        log(f"params {a}->{b} done")
    P = pd.DataFrame(rows)
    dev = pd.read_csv(G12 / "results" / "grid12_results.csv")
    test = pd.read_csv(RES / "test_pairs_results.csv")
    gt = pd.concat([dev[["O", "N"] + GT_COLS], test[["O", "N"] + GT_COLS + ["steps"]]], ignore_index=True)
    out = P.merge(gt, on=["O", "N"], how="left", validate="one_to_one")
    calc = [math.ceil(n / bt) for n, bt in zip(out["n_train_B"], out["batch"])]
    logged = out["steps"]
    assert all(np.isnan(l) or int(l) == c for l, c in zip(logged, calc)), "steps mismatch"
    out["steps"] = calc
    assert len(out) == 30 and out["total"].notna().all() and (out.set == "dev").sum() == 12
    out.to_csv(HERE / "pair_parameters_30.csv", index=False)
    # sanity: dev rows must reproduce the committed 12-pair pair_parameters.csv
    try:
        txt = subprocess.run(["git", "-C", str(REPO), "show",
                              "origin/cross-modal-implementation:experiments/crossmodal_con/pair_parameters.csv"],
                             capture_output=True, text=True, check=True).stdout
        old = pd.read_csv(io.StringIO(txt))
        m = old.merge(out, on=["O", "N"], suffixes=("_old", ""))
        cols = [c for c in old.columns if (c.startswith("pre_") or c.startswith("thA_")) and c in out.columns]
        diff = max(float(np.nanmax(np.abs(m[c + "_old"].astype(float) - m[c].astype(float)))) for c in cols)
        log(f"sanity: max |diff| vs committed 12-pair parameters over {len(cols)} cols = {diff:.3g}")
    except Exception as e:  # report only
        log(f"sanity check skipped: {e!r}")
    record_runtime("s4_params", time.perf_counter() - t0)


if __name__ == "__main__":
    main()
