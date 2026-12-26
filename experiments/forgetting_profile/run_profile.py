"""Test of the forgetting profile on new datasets (prereg.md).

python run_profile.py --check    show what is ready and what is left; trains nothing
python run_profile.py            run everything and write RESULTS.md and RESULTS.csv
python run_profile.py --score    rewrite the results files from the finished runs
Safe to stop: run it again and finished runs are skipped.
"""
from __future__ import annotations
import argparse, json, shutil, sys
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
for p in (HERE, HERE.parent / "forgetting_formula"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
import final_test as engine   # its training loop is reused unchanged; only the run list and folders differ
from common_ff import G12
from method import KNOWN, predict_all

NEW = ["Food101", "STL10", "CIFAR10", "KMNIST", "BloodMNIST"]
REFS = ["MNIST", "Imagenette"]
OUT = HERE / "results"
FULL = 2000
DISK = 30   # free GB needed for a new run
NOTE = ""
NAMES = {"profile": "**Our method (forgetting profile)**", "iimm": "IIMM (base paper)",
         "zero_shot": "Zero-shot accuracy on the new task", "average": "Always guess the average",
         "ref_average": "Average of the reference runs", "no_ref": "Our method without reference runs",
         "iimm_ref": "IIMM corrected by the reference runs"}


def run_list():
    # reference runs first within each source model
    order = REFS + [k for k in KNOWN if k not in REFS]
    return [(k, n, FULL) for k in order for n in NEW] + [(n, k, FULL) for n in NEW for k in order]


def interval(test, gain, draws=10000):
    """95% interval of the mean gain, resampling the new datasets and the partner datasets separately."""
    rng = np.random.default_rng(0)
    w = np.ones((draws, len(test)))
    for col in ("new_dataset", "partner"):
        names = sorted(set(test[col]))
        counts = rng.multinomial(len(names), [1 / len(names)] * len(names), size=draws)
        w *= counts[:, test[col].map({d: i for i, d in enumerate(names)}).to_numpy(int)]
    ok = w.sum(1) > 0
    return np.percentile((w[ok] @ gain) / w[ok].sum(1), [2.5, 97.5]).tolist()


def compare(test, gain):
    lo, hi = interval(test, gain)
    without = {d: float(gain[((test.new_dataset != d) & (test.partner != d)).to_numpy()].mean())
               for d in sorted(set(test.new_dataset) | set(test.partner))}
    return {"gain": float(gain.mean()), "interval": [lo, hi], "above_zero": bool(lo > 0), "without": without,
            "passes": bool(lo > 0 and min(without.values()) > 0)}


def score(known, runs, refs=REFS):
    t = pd.concat([predict_all(known, runs, n, refs) for n in NEW], ignore_index=True)
    y = t.total.to_numpy(float)
    err = {m: np.abs(y - t[m].to_numpy(float)) for m in NAMES}
    res = {"n": len(t), "methods": {}, "against": {}}
    for m in NAMES:
        p = t[m].to_numpy(float)
        res["methods"][m] = {"MAE": float(err[m].mean()), "R2": float(1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum()),
                             "Spearman": float(pd.Series(p).corr(pd.Series(y), method="spearman"))}
        if m != "profile":
            res["against"][m] = compare(t, err[m] - err["profile"])
    res["verdict_total"] = "BEATS THE BASE PAPER" if res["against"]["iimm"]["passes"] else "NOT SHOWN"
    diff = t.F_V - t.F_L
    clear = t[diff.abs() > 5]
    vision = (clear.F_V > clear.F_L).to_numpy()
    right = ((clear.profile_V > clear.profile_L).to_numpy() == vision)
    e = compare(clear, right.astype(float) - vision.astype(float))
    res["encoder"] = {"n": len(clear), "ours": float(right.mean()), "always_vision": float(vision.mean()), **e,
                      "language_led_found": f"{int((right & ~vision).sum())} of {int((~vision).sum())}",
                      "MAE_vision": float((t.F_V - t.profile_V).abs().mean()),
                      "MAE_language": float((t.F_L - t.profile_L).abs().mean())}
    res["verdict_encoder"] = "BEATS ALWAYS SAYING VISION" if e["passes"] else "NOT SHOWN"
    return res, t


def md_table(head, rows):
    return ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)] + ["| " + " | ".join(map(str, r)) + " |" for r in rows] + [""]


def write_results():
    f = OUT / "runs.csv"
    if not f.exists():
        print("No finished runs yet.")
        return
    runs, total = pd.read_csv(f), len(run_list())
    md = ["# Does a forgetting profile beat the base paper?", "", f"**Status:** {len(runs)} of {total} runs finished.", ""] + ([NOTE, ""] if NOTE else [])
    if len(runs) < total:
        md.append("Not complete, so there is no verdict yet.")
        runs.round(3).to_csv(HERE / "RESULTS.csv", index=False)
    else:
        known = pd.read_csv(HERE / "known_runs.csv")
        res, t = score(known, runs)
        two = score(known, runs, REFS[:1])[0]
        res["two_reference_runs"] = {"MAE": two["methods"]["profile"]["MAE"], "encoder_right": two["encoder"]["ours"], "n": two["n"]}
        e, a = res["encoder"], res["against"]
        rng = lambda c, k=1: f"{c['gain'] * k:.1f} ({c['interval'][0] * k:.1f} to {c['interval'][1] * k:.1f})"
        md += [f"**How much is forgotten: {res['verdict_total']}**", "", f"**Which encoder forgets more: {res['verdict_encoder']}**",
               "", f"## How much is forgotten ({res['n']} predicted runs)", ""]
        md += md_table(["Method", "Error (points)", "R2", "Spearman", "Our gain (95% interval)", "We beat it"],
                       [[NAMES[m], f"{v['MAE']:.2f}", f"{v['R2']:.3f}", f"{v['Spearman']:.3f}"]
                        + (["-", "-"] if m == "profile" else [rng(a[m]), "yes" if a[m]["above_zero"] else "not shown"])
                        for m, v in res["methods"].items()])
        md += ["Lower error is better. A win needs the whole interval above 0.", "",
               f"## Which encoder forgets more ({e['n']} runs with a clear difference)", ""]
        md += md_table(["Method", "Correct"], [["**Our method**", f"{e['ours']:.0%}"], ["Always say vision", f"{e['always_vision']:.0%}"]])
        md += [f"- Our gain in percentage points: {rng(e, 100)}.", f"- Language-led runs found: {e['language_led_found']}.",
               f"- Error on the vision part {e['MAE_vision']:.2f} points, language part {e['MAE_language']:.2f} points.", "",
               "## Error per new dataset (points)", ""]
        md += md_table(["New dataset", "Our method", "IIMM"],
                       [[n, f"{(g.total - g.profile).abs().mean():.2f}", f"{(g.total - g.iimm).abs().mean():.2f}"]
                        for n, g in t.groupby("new_dataset", sort=False)])
        md += ["## Smallest gain with one dataset removed", ""]
        md += md_table(["Test", "Removed", "Gain"],
                       [[label, min(c["without"], key=c["without"].get), f"{min(c['without'].values()) * k:.2f} {unit}"]
                        for label, c, k, unit in (("How much", a["iimm"], 1, "points"), ("Which encoder", e, 100, "percentage points"))])
        md.append(f"With only two reference runs ({REFS[0]}): error {two['methods']['profile']['MAE']:.2f} points, "
                  f"encoder correct {two['encoder']['ours']:.0%} ({two['n']} runs).")
        (OUT / "score.json").write_text(json.dumps(res, indent=2))
        keep = ["O", "N", "A_pp", "A_ff", "total", "F_V", "F_L", "profile", "profile_V", "profile_L"] + [m for m in NAMES if m != "profile"]
        out = runs.merge(t[["O", "N"] + [c for c in keep if c.startswith("profile") or c in NAMES]], on=["O", "N"], how="left")
        out = out[keep].rename(columns={"O": "old_dataset", "N": "new_dataset", "A_pp": "old_accuracy_before", "A_ff": "old_accuracy_after",
                                        "total": "total_forgetting", "F_V": "vision_forgetting", "F_L": "language_forgetting",
                                        **{c: f"predicted_{c}" for c in keep if c.startswith("profile") or c in NAMES}})
        out.insert(2, "reference_run", out.predicted_profile.isna())
        out.round(3).to_csv(HERE / "RESULTS.csv", index=False)
    md += ["", "## How it was run", ""]
    env = OUT / "environment.json"
    for s in json.loads(env.read_text()) if env.exists() else []:
        md.append(f"- {s['started']}: {s['gpu']}, torch {s['torch']}, open_clip {s['open_clip']}")
    md += ["- Rules fixed in advance: `prereg.md`. Every run is in `RESULTS.csv`.", ""]
    (HERE / "RESULTS.md").write_text("\n".join(md), encoding="utf-8")
    print(f"wrote RESULTS.md and RESULTS.csv ({len(runs)} of {total} runs)")


def setup_engine():
    engine.OUT, engine.ALL, engine.run_list = OUT, KNOWN + NEW, run_list


def check():
    import torch
    G12.mkdir(parents=True, exist_ok=True)
    gpu = torch.cuda.is_available()
    left = len([r for r in run_list() if r not in engine.finished()])
    free = shutil.disk_usage(G12).free / 1e9
    ready = {"NVIDIA GPU found": gpu,
             "GPU memory free (needs about 3.3 GB)": gpu and torch.cuda.mem_get_info()[0] >= 3.3e9,
             f"disk space at {G12} (needs {DISK} GB for a new run, has {free:.0f} GB)": free > DISK or left < len(run_list()),
             "table of known runs": (HERE / "known_runs.csv").exists()}
    for k, v in ready.items():
        print(f"[{'ok' if v else 'MISSING'}] {k}")
    print(f"runs left: {left} of {len(run_list())}")
    return all(ready.values())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--score", action="store_true")
    a = ap.parse_args()
    if a.score:
        return write_results()
    setup_engine()
    ok = check()
    if a.check or not ok:
        raise SystemExit(0 if ok else "Fix the MISSING items first.")
    from fetch import get_ready
    try:
        for name in NEW + KNOWN:   # every download first, so a bad connection cannot stop the training
            get_ready(name)
        engine.run()
    finally:
        write_results()


if __name__ == "__main__":
    main()
