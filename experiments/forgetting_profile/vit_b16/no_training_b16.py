"""No-training version of the forgetting profile (prereg.md, verdicts 3 and 4). Same formula as ../confirm/no_training."""
from __future__ import annotations
import importlib.util, json
from pathlib import Path
import numpy as np
import pandas as pd
from method import COLS   # noqa: F401  (used by run_b16)

CONFIRM = Path(__file__).resolve().parent.parent / "confirm"
_spec = importlib.util.spec_from_file_location("no_training_b32", CONFIRM / "no_training" / "score.py")
old = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(old)
CLASSES = {**old.NC, **{d: len(v["classes"]) for d, v in json.loads((CONFIRM / "datasets.json").read_text()).items()}}


def features(stats):
    F = pd.DataFrame({d: {"zs_acc_train": s["zs_acc_X_train"], "IIMM": s["IIMM_X"], "logC": np.log(CLASSES[d])}
                      for d, s in stats.items()}).T.astype(float)
    return F[old.P]


def fit(known, F):
    """Everything learned from the known runs. F has one row per known dataset."""
    G = F.loc[sorted(set(known.O) | set(known.N))]
    m, s = G.mean(), G.std()
    Z = ((G - m) / s).to_numpy()
    out = {"mean": m.to_dict(), "std": s.to_dict()}
    for y in ("F_V", "F_L"):
        c, a, b = old.effects(known, y)
        out[y] = {"c": c}
        for name, e in (("fragility", a), ("damage", b)):
            e = e[G.index]
            w = np.linalg.solve(Z.T @ Z + old.LAM * np.eye(len(old.P)), Z.T @ (e - e.mean()).to_numpy())
            out[y][name] = {"known": e.to_dict(), "mean": e.mean(), "weights": dict(zip(old.P, w))}
    line = lambda X: np.linalg.lstsq(X, known.total, rcond=None)[0].tolist()
    out["iimm"], out["iimm_info"] = line(np.c_[np.ones(len(known)), known.pre_IIMM_B]), line(old.info(known, F))
    return out


def predict(z, new, F, tests):
    """F has one row per dataset, known and new."""
    t = new.copy()
    t["new_dataset"] = np.where(t.O.isin(tests), t.O, t.N)
    t["partner"] = np.where(t.O.isin(tests), t.N, t.O)
    N = (F.loc[list(tests)] - pd.Series(z["mean"])) / pd.Series(z["std"])
    for y in ("F_V", "F_L"):
        e = {k: {**z[y][k]["known"], **(z[y][k]["mean"] + N[old.P] @ pd.Series(z[y][k]["weights"])).to_dict()}
             for k in ("fragility", "damage")}
        t["p" + y] = (z[y]["c"] + t.O.map(e["fragility"]) + t.N.map(e["damage"])) * t.thA_zs_acc_A_train
    t["ours"] = t.pF_V + t.pF_L
    t["iimm"] = z["iimm"][0] + z["iimm"][1] * t.pre_IIMM_B
    t["iimm_info"] = old.info(t, F) @ np.array(z["iimm_info"])
    return t


def score(t, compare):
    err = {c: (t[c] - t.total).abs().to_numpy() for c in ("ours", "iimm", "iimm_info")}
    clear = t[(t.F_V - t.F_L).abs() > 5]
    vision = (clear.F_V > clear.F_L).to_numpy()
    right = (clear.pF_V > clear.pF_L).to_numpy() == vision
    return {"n": len(t), "error": {c: float(e.mean()) for c, e in err.items()},
            "against_iimm": compare(t, err["iimm"] - err["ours"]), "against_iimm_info": compare(t, err["iimm_info"] - err["ours"]),
            "encoder": {"n": len(clear), "ours": float(right.mean()), "always_vision": float(vision.mean()),
                        **compare(clear, right.astype(float) - vision.astype(float))}}


def report(known, new, stats, rp):
    F = features(stats)
    t = predict(fit(known, F), new, F, rp.NEW)
    res = score(t, rp.compare)
    b32 = json.loads((CONFIRM / "no_training" / "frozen.json").read_text())
    moved = score(predict(b32, new, F, rp.NEW), rp.compare)
    say = lambda c: "PASS" if c["passes"] else "NOT SHOWN"
    rng = lambda c, k=1: f"{c['gain'] * k:.1f} ({c['interval'][0] * k:.1f} to {c['interval'][1] * k:.1f})"
    e = res["encoder"]
    md = ["## No-training version (all 288 runs, no training on the test dataset)", "",
          f"**How much is forgotten, against IIMM: {say(res['against_iimm'])}**", "",
          f"**Which encoder forgets more, against always saying vision: {say(e)}**", ""]
    md += rp.md_table(["Method", "Error (points)", "Our gain (95% interval)"],
                      [["**No-training version**", f"{res['error']['ours']:.2f}", "-"],
                       ["IIMM (base paper)", f"{res['error']['iimm']:.2f}", rng(res["against_iimm"])],
                       ["IIMM given the same extra information", f"{res['error']['iimm_info']:.2f}", rng(res["against_iimm_info"])]])
    md += [f"- Encoder correct: {e['ours']:.0%} against {e['always_vision']:.0%} for always vision ({e['n']} runs); gain in percentage "
           f"points {rng(e, 100)}.",
           f"- No verdict, for information: with the values learned on ViT-B/32 the error is {moved['error']['ours']:.2f} points "
           f"(IIMM fitted on ViT-B/32: {moved['error']['iimm']:.2f}), encoder correct {moved['encoder']['ours']:.0%}.", ""]
    return md, {"learned_on_b16": res, "learned_on_b32_no_verdict": moved}, t
