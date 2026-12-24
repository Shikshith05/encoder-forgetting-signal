"""Step 5: evaluate exactly as pre-registered (prereg.md). Writes analysis.md + CSVs in results/."""
from __future__ import annotations
import json, time
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from common_ff import HERE, RES, all_datasets, datasets_info, record_runtime

KGRID = 10 ** np.linspace(-3, 3, 6001)
CAVEAT = "Single model (CLIP ViT-B/32), single seed, 6 datasets, pairs share datasets (not independent)."
LIN = {"F1": ["pre_IIMM_B"], "F2": ["pre_zs_acc_B_train"], "F3": ["pre_S_inter_B", "pre_S_intra_B"],
       "F4": ["thA_Con_IT", "thA_Con_TI"], "F8": ["thA_IIMM_B", "thA_CMS"]}
NAMES = {"F0": "dev mean", "F1": "IIMM (paper)", "F2": "pretrained zero-shot acc on B",
         "F3": "weighted IIMM", "F4": "Sekeh & Wisell Thm 4.6", "F5": "PRIMARY Acc_A(1-exp(-k U_B S_intra_A))",
         "F6": "F5 with 1/margin_A", "F7": "F5 x steps/32", "F8": "thA IIMM_B + thA CMS"}
FORMULAS = list(NAMES)


def exp_x(df, f):
    U = 1 - df["thA_zs_acc_B_train"].to_numpy() / 100
    if f == "F5":
        return U * df["thA_S_intra_A"].to_numpy()
    if f == "F6":
        return U / df["thA_margin_A"].to_numpy()
    return U * df["thA_S_intra_A"].to_numpy() * df["steps"].to_numpy() / 32


def fit(df, f):
    y = df["total"].to_numpy()
    if f == "F0":
        return {"mean": float(y.mean())}
    if f in LIN:
        X = np.column_stack([np.ones(len(df))] + [df[c].to_numpy() for c in LIN[f]])
        beta = np.linalg.lstsq(X, y, rcond=None)[0]
        return {"intercept": float(beta[0]), **{c: float(b) for c, b in zip(LIN[f], beta[1:])}}
    acc, x = df["thA_zs_acc_A_train"].to_numpy(), exp_x(df, f)
    pred = acc[None, :] * (1 - np.exp(-KGRID[:, None] * x[None, :]))
    sse = ((pred - y[None, :]) ** 2).sum(1)
    i = int(np.argmin(sse))
    return {"k": float(KGRID[i]), "k_on_grid_edge": bool(i in (0, len(KGRID) - 1))}


def predict(df, f, p):
    if f == "F0":
        return np.full(len(df), p["mean"])
    if f in LIN:
        return p["intercept"] + sum(p[c] * df[c].to_numpy() for c in LIN[f])
    return df["thA_zs_acc_A_train"].to_numpy() * (1 - np.exp(-p["k"] * exp_x(df, f)))


def metrics(y, yhat):
    e = np.abs(y - yhat)
    r2 = 1 - ((y - yhat) ** 2).sum() / ((y - y.mean()) ** 2).sum()
    rho = spearmanr(y, yhat).correlation if np.std(yhat) > 0 else float("nan")
    return float(e.mean()), float(r2), float(rho)


def md_table(df, fmt="{:.3f}"):
    cols = list(df.columns)
    out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        out.append("| " + " | ".join(fmt.format(v) if isinstance(v, (float, np.floating)) else str(v)
                                     for v in r) + " |")
    return "\n".join(out)


def main():
    t0 = time.perf_counter()
    D = pd.read_csv(HERE / "pair_parameters_30.csv")
    dev, test = D[D.set == "dev"].reset_index(drop=True), D[D.set == "test"].reset_index(drop=True)
    assert len(dev) == 12 and len(test) == 18
    y = test["total"].to_numpy()
    params, rows, preds = {}, [], D[["O", "N", "set", "total"]].copy()
    for f in FORMULAS:
        p = fit(dev, f)
        params[f] = p
        yt = predict(test, f, p)
        mae, r2, rho = metrics(y, yt)
        dmae = float(np.abs(dev["total"].to_numpy() - predict(dev, f, p)).mean())
        rows.append({"formula": f, "description": NAMES[f], "test_MAE": mae, "test_R2": r2,
                     "test_Spearman": rho, "dev_MAE": dmae})
        preds[f] = predict(D, f, p)
    tab = pd.DataFrame(rows)
    tab.to_csv(RES / "formula_table.csv", index=False)
    preds.to_csv(RES / "predictions_30.csv", index=False)
    (RES / "fitted_constants.json").write_text(json.dumps(params, indent=2))

    # primary: paired bootstrap of MAE(F1) - MAE(F5)
    e1 = np.abs(y - predict(test, "F1", params["F1"]))
    e5 = np.abs(y - predict(test, "F5", params["F5"]))
    rng = np.random.default_rng(0)
    idx = rng.integers(0, len(y), size=(10000, len(y)))
    diff = e1[idx].mean(1) - e5[idx].mean(1)
    lo, hi = np.percentile(diff, [2.5, 97.5])
    m1, m5 = float(e1.mean()), float(e5.mean())
    win = bool(m5 < m1 and (lo > 0 or hi < 0))
    prim = {"MAE_F1": m1, "MAE_F5": m5, "diff_MAE_F1_minus_F5": m1 - m5, "CI95": [float(lo), float(hi)],
            "WIN": win, "n_test": int(len(y)), "resamples": 10000, "seed": 0}
    (RES / "primary.json").write_text(json.dumps(prim, indent=2))

    # secondary: leave-one-dataset-out over 30 pairs
    lodo = []
    for d in all_datasets():
        held = (D.O == d) | (D.N == d)
        tr, te = D[~held].reset_index(drop=True), D[held].reset_index(drop=True)
        r = {"held_out": d, "n_train": int(len(tr)), "n_test": int(len(te))}
        for f in FORMULAS:
            r[f] = float(np.abs(te["total"].to_numpy() - predict(te, f, fit(tr, f))).mean())
        lodo.append(r)
    L = pd.DataFrame(lodo)
    mean_row = {"held_out": "MEAN of 6 folds", "n_train": "", "n_test": "", **{f: float(L[f].mean()) for f in FORMULAS}}
    L = pd.concat([L, pd.DataFrame([mean_row])], ignore_index=True)
    L.to_csv(RES / "lodo.csv", index=False)

    # IIMM misses
    t = test.copy()
    t["pred_F1"], t["pred_F5"] = predict(test, "F1", params["F1"]), predict(test, "F5", params["F5"])
    t["abs_err_F1"], t["abs_err_F5"] = np.abs(t.total - t.pred_F1), np.abs(t.total - t.pred_F5)
    t["U_B"] = 1 - t["thA_zs_acc_B_train"] / 100
    miss = t.sort_values("abs_err_F1", ascending=False).head(6)[
        ["O", "N", "total", "pred_F1", "abs_err_F1", "pred_F5", "abs_err_F5", "thA_zs_acc_A_train",
         "thA_S_intra_A", "U_B", "pre_IIMM_B"]]
    miss.to_csv(RES / "iimm_worst_misses.csv", index=False)
    beats = tab[(tab.test_MAE < m1) & (tab.formula != "F1")]["formula"].tolist()

    info = datasets_info()
    rt = json.loads((RES / "runtimes.json").read_text()) if (RES / "runtimes.json").exists() else {}
    src = json.loads((RES / "source_runs.json").read_text()) if (RES / "source_runs.json").exists() else {}
    tp = pd.read_csv(RES / "test_pairs_results.csv")
    pp = D.copy()
    for f in FORMULAS:
        pp[f] = preds[f].round(2)
    pp = pp[["O", "N", "set", "total", "steps"] + FORMULAS]

    md = ["# Forgetting formula: results", "", f"Pre-registration: `prereg.md`. Caveat: {CAVEAT}", "",
          "## Primary result (F5 vs F1, 18 test pairs)", "",
          f"- MAE F1 (IIMM) = {m1:.3f}; MAE F5 = {m5:.3f}; MAE(F1) - MAE(F5) = {m1 - m5:.3f}",
          f"- paired bootstrap 95% CI (10,000 resamples, seed 0): [{lo:.3f}, {hi:.3f}]",
          f"- **Verdict: {'WIN' if win else 'NO-WIN'}** (WIN = F5 MAE < F1 MAE and CI excludes 0)", "",
          "## All formulas (constants fitted on the 12 dev pairs)", "", md_table(tab), "",
          "Fitted constants: `results/fitted_constants.json`. "
          + "; ".join(f"{f} k={params[f]['k']:.4g}{' (GRID EDGE)' if params[f]['k_on_grid_edge'] else ''}"
                      for f in ("F5", "F6", "F7")), "",
          f"Formulas with test MAE below F1: {', '.join(beats) if beats else 'none'}.", "",
          "## Leave-one-dataset-out (30 pairs, MAE per held-out dataset)", "", md_table(L), "",
          "## Pairs IIMM (F1) misses most (test)", "", md_table(miss), "",
          f"Mean abs error on these 6 pairs: F1 {miss.abs_err_F1.mean():.3f}, F5 {miss.abs_err_F5.mean():.3f}.", "",
          "## Per-pair predictions (all 30 pairs)", "", md_table(pp, "{:.2f}"), "",
          "## Measured runtimes", ""]
    for k, v in rt.items():
        md.append(f"- {k}: " + ", ".join(f"{x['seconds']:.0f}s (finished {x['finished']})" for x in v))
    for k, v in src.items():
        md.append(f"- source theta_{k}: train {v['train_seconds']:.0f}s, batch {v['batch']}, steps {v['steps']}")
    md.append(f"- 18 test-pair fine-tunes: total {tp.train_seconds.sum():.0f}s train time "
              f"(min {tp.train_seconds.min():.0f}s, max {tp.train_seconds.max():.0f}s)")
    md += ["", "## DEVIATIONS", "", f"- {info['deviation']}" if info.get("deviation") else "- none", "",
           "## Notes", "",
           f"- New datasets: {info['new']}; MD5 records and class-name sources in `results/datasets.json`.",
           "- Ground truth for test pairs: `results/test_pairs_results.csv`; parameters: `pair_parameters_30.csv`."]
    (HERE / "analysis.md").write_text("\n".join(md), encoding="utf-8")
    print(f"PRIMARY: MAE F1={m1:.3f} F5={m5:.3f} CI=[{lo:.3f},{hi:.3f}] -> {'WIN' if win else 'NO-WIN'}")
    print(tab.to_string(index=False))
    record_runtime("s5_analysis", time.perf_counter() - t0)


if __name__ == "__main__":
    main()
