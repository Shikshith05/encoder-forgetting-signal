"""python -m experiments.swap_forecast.evaluate --dev runs/stage1 [--held-out runs/stage2]"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.swap_forecast.forecast import KEY, lr_response, probe_table, score, targets


def load(folder):
    rows = [json.loads(p.read_text()) for p in sorted(Path(folder).glob("s*_*.json"))]
    if not rows:
        raise SystemExit(f"No runs in {folder}")
    runs = pd.DataFrame([{**{k: r[k] for k in KEY + ["gap_v", "gap_l", "iimm_N", "zs_N", "new_test_acc"]},
                          **dict(zip(("F", "S"), targets(*(r["final_test"][a] for a in
                                                           ("A_pp", "A_pf", "A_fp", "A_ff")))))} for r in rows])
    snaps = pd.DataFrame([{**{k: r[k] for k in KEY}, **s} for r in rows for s in r["snapshots"]])
    return runs.merge(probe_table(snaps), on=KEY, validate="one_to_one"), snaps


def main():
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("--dev", required=True)
    a.add_argument("--held-out")
    args = a.parse_args()
    dev, snaps = load(args.dev)
    report = {"development_error_bound_F_pp": float(np.percentile((dev.F_hat - dev.F).abs(), 90))}
    if dev.lr.nunique() > 1:
        report["lr_response"] = lr_response(dev)
        change = report["lr_response"]["F"]
        report["stage1_runs"] = len(dev)
        report["stage1_continue"] = bool(change["probe_mae"] < 0.5 * change["frozen_mae"])
    snaps["F_hat"], snaps["S_hat"] = targets(snaps.A_pp, snaps.A_pf, snaps.A_fp, snaps.A_ff)
    joined = snaps.merge(dev[KEY + ["F", "S"]], on=KEY)
    report["mae_by_probe_step"] = {int(k): {"F": float((d.F_hat - d.F).abs().mean()),
                                            "S": float((d.S_hat - d.S).abs().mean())}
                                   for k, d in joined.groupby("step")}
    if args.held_out:
        report["held_out"] = score(dev, load(args.held_out)[0])
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
