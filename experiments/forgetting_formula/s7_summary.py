"""Step 7: write RESULTS.md and RESULTS.csv from whatever has finished. CPU only, safe to run at any time."""
from __future__ import annotations
import json
import numpy as np
import pandas as pd
from common_ff import HERE, RES, all_datasets, new_datasets
from s6_encoder import SEEN

NAMES = {"E1": "**Old-dataset accuracy (our main signal)**", "E2": "Gap_V - Gap_L (Phase-1 signal)",
         "E5": "IIMM (base paper)", "E0": "Always guess the average", "E3": "Old-dataset accuracy + gap",
         "E4": "Text overlap + text similarity"}
FORMULAS = {"F5": "**Our formula (F5)**", "F1": "IIMM (base paper)", "F0": "Always guess the average",
            "F2": "Zero-shot accuracy on the new dataset", "F3": "Weighted IIMM"}


def load_json(name):
    p = RES / name
    return json.loads(p.read_text()) if p.exists() else None


def encoder(s, total):
    return np.where((s == 0) | (total <= 1), "tie", np.where(s > 0, "vision", "language"))


def build():
    d = pd.read_csv(RES / "test_pairs_results.csv")
    s = d.F_V - d.F_L
    out = pd.DataFrame({
        "old_dataset": d.O, "new_dataset": d.N, "old_accuracy_before": d.A_pp, "old_accuracy_after": d.A_ff,
        "total_forgetting": d.total, "vision_forgetting": d.F_V, "language_forgetting": d.F_L,
        "encoder_that_forgot_more": encoder(s, d.total),
        "in_encoder_test": [(o, n) not in SEEN for o, n in zip(d.O, d.N)],
        "accuracy_new_language_only": d.A_pf, "accuracy_new_vision_only": d.A_fp,
        "train_minutes": d.train_seconds / 60})
    key = ["old_dataset", "new_dataset"]
    complete = len(d) == 18
    if complete and (RES / "encoder_predictions.csv").exists():
        e = pd.read_csv(RES / "encoder_predictions.csv").rename(columns={"O": key[0], "N": key[1]})
        out = out.merge(e[key + ["E1"]].rename(columns={"E1": "predicted_vision_minus_language"}), on=key, how="left")
        out["predicted_encoder"] = np.where(out.predicted_vision_minus_language > 0, "vision", "language")
        out["prediction_correct"] = np.where(out.encoder_that_forgot_more == "tie", "",
                                             (out.predicted_encoder == out.encoder_that_forgot_more).astype(str))
    if complete and (RES / "predictions_30.csv").exists():
        f = pd.read_csv(RES / "predictions_30.csv").rename(columns={"O": key[0], "N": key[1]})
        out = out.merge(f[key + ["F1", "F5"]].rename(columns={"F1": "total_predicted_by_base_paper",
                                                              "F5": "total_predicted_by_our_formula"}), on=key, how="left")
    order = {n: i for i, n in enumerate(all_datasets())}
    return out.sort_values(key, key=lambda c: c.map(order)).round(3).reset_index(drop=True), complete


def table(rows, head):
    return ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)] + ["| " + " | ".join(map(str, r)) + " |" for r in rows]


def num(v, k=2):
    return "-" if v is None or pd.isna(v) else f"{v:.{k}f}"


def markdown(out, complete):
    enc, prim = load_json("encoder_primary.json") if complete else None, load_json("primary.json") if complete else None
    md = ["# Results: predicting forgetting before training", "",
          f"**Status:** {len(out)} of 18 pairs finished." + ("" if complete else " Not complete: no verdict yet."), ""]
    if enc:
        c = enc["checks"]
        t = pd.read_csv(RES / "encoder_table.csv").set_index("predictor")
        md += ["## 1. Can we predict which encoder forgets more?", "", f"**Verdict: {enc['verdict']}** (all three needed)", "",
               f"- Smaller error than the base paper, the gap signal and the average: {'yes' if c['size'] else 'no'}",
               f"- Right encoder more often than always guessing one ({t.loc['E1', 'sign_correct']:.0f} against "
               f"{enc['best_constant_correct']} of {t.loc['E1', 'n_sign']:.0f}): {'yes' if c['direction'] else 'no'}",
               f"- Unlikely to be chance (p = {enc['permutation_p']:.3f}, needs 0.05 or less): {'yes' if c['not_chance'] else 'no'}", ""]
        md += table([[NAMES[e], num(t.loc[e, "MAE"]), f"{t.loc[e, 'sign_correct']:.0f}/{t.loc[e, 'n_sign']:.0f}",
                      num(t.loc[e, "AUROC"], 3), num(t.loc[e, "Spearman"], 3)] for e in NAMES],
                    ["Method", "Error (points)", "Right encoder", "AUROC", "Spearman"])
        md += ["", f"Uses {enc['n_pairs']} pairs. The two Pets pairs were seen before the plan was locked, so they are left out.", ""]
    if prim:
        t = pd.read_csv(RES / "formula_table.csv").set_index("formula")
        lo, hi = prim["CI95"]
        md += ["## 2. Can we predict the total forgetting better than the base paper?", "",
               f"**Verdict: {'WIN' if prim['WIN'] else 'NO-WIN'}** for our formula (F5) against IIMM, on all 18 pairs", "",
               f"- Error: ours {prim['MAE_F5']:.2f}, base paper {prim['MAE_F1']:.2f} points",
               f"- Base paper error minus ours: {prim['diff_MAE_F1_minus_F5']:.2f} (95% interval {lo:.2f} to {hi:.2f}; a win needs all of it above 0)",
               f"- Also better than guessing the average ({t.loc['F0', 'test_MAE']:.2f}): "
               f"{'yes' if prim['MAE_F5'] < t.loc['F0', 'test_MAE'] else 'no'}", ""]
        md += table([[label, num(t.loc[f, "test_MAE"]), num(t.loc[f, "test_R2"], 3), num(t.loc[f, "test_Spearman"], 3)]
                     for f, label in FORMULAS.items()], ["Method", "Error (points)", "R2", "Spearman"]) + [""]
    pred = "predicted_encoder" in out
    md += ["## Every pair" if complete else "## Pairs finished so far", ""]
    md += table([[r.old_dataset, r.new_dataset, num(r.old_accuracy_before), num(r.old_accuracy_after), num(r.total_forgetting),
                  num(r.vision_forgetting), num(r.language_forgetting), r.encoder_that_forgot_more]
                 + ([r.predicted_encoder] if pred else []) for r in out.itertuples()],
                ["Old dataset", "New dataset", "Old accuracy before (%)", "After (%)", "Total lost", "Vision part",
                 "Language part", "Forgot more"] + (["Predicted"] if pred else []))
    md += ["", "Vision part + language part = total lost, in accuracy points. The same table with more columns is in `RESULTS.csv`.",
           "", "## How it was run", ""]
    for s in load_json("environment.json") or []:
        new = [d for d, v in s["source_models"].items() if v != "reused"]
        md.append(f"- {s['started']}: {s['gpu']}, torch {s['torch']}, open_clip {s['open_clip']}; "
                  + ("all source models reused" if not new else "source models trained here: " + ", ".join(new)))
    md += ["- Pets->CIFAR100, Pets->SVHN and the 12 development pairs were run earlier on an NVIDIA T1200 laptop GPU.",
           f"- One model (CLIP ViT-B/32), one seed. New datasets: {', '.join(new_datasets())}. "
           "Rules fixed in advance: `prereg.md`, `prereg_encoder.md`.", ""]
    return "\n".join(md)


def main():
    out, complete = build()
    out.to_csv(HERE / "RESULTS.csv", index=False)
    (HERE / "RESULTS.md").write_text(markdown(out, complete), encoding="utf-8")
    print(f"wrote RESULTS.md and RESULTS.csv ({len(out)} of 18 pairs)")


if __name__ == "__main__":
    main()
