"""Recompute every claim about the existing 12 pairs. No GPU.

python -m experiments.swap_forecast.audit_existing GRID12.csv PROBE_FP32.csv
Files: experiments/early_probe_fp32/{ground_truth_grid12,probe_fp32_signals}.csv on branch exp/early-probe-fp32.
"""
import sys

import numpy as np
import pandas as pd

from experiments.swap_forecast.forecast import targets


def sign_ceiling(sign, group):
    """Best sign accuracy any score can reach if it is constant within each group."""
    return int(sign.groupby(group).agg(lambda s: max(s.sum(), (~s).sum())).sum())


def r2_ceiling(y, group):
    return float(1 - ((y - y.groupby(group).transform("mean")) ** 2).sum() / ((y - y.mean()) ** 2).sum())


def main(grid_path, probe_path):
    g, p = pd.read_csv(grid_path), pd.read_csv(probe_path)
    d = g.merge(p, on=["O", "N"], suffixes=("", "_probe"), validate="one_to_one")
    d["F"], d["S"] = targets(d.A_pp, d.A_pf, d.A_fp, d.A_ff)
    d["F_hat"], d["S_hat"] = targets(d.A_pp_probe, d.A_pf_probe, d.A_fp_probe, d.A_ff_probe)
    print("max |S - (F_V - F_L)| =", np.abs(d.S - (d.F_V - d.F_L)).max())
    gap, vision = d.gap_v - d.gap_l, d.S > 0
    print(f"gap signal: min {gap.min():.3f}; sign rule {((gap > 0) == vision).sum()}/12; "
          f"median rule {((gap > gap.median()) == vision).sum()}/12")
    unordered = d.apply(lambda r: "|".join(sorted((r.O, r.N))), axis=1)
    for name, group in (("symmetric", unordered), ("new domain only", d.N), ("old domain only", d.O)):
        print(f"{name:16s} sign ceiling {sign_ceiling(vision, group)}/12, "
              f"R2 ceiling F {r2_ceiling(d.F, group):.2f}, S {r2_ceiling(d.S, group):.2f}")
    for t in ("F", "S"):
        y = d[t].to_numpy()
        loo = np.array([np.delete(y, i).mean() for i in range(len(y))])
        print(f"{t}: probe MAE {np.abs(d[t + '_hat'] - y).mean():.1f}, leave-one-out mean MAE "
              f"{np.abs(loo - y).mean():.1f}, rho {d[t].corr(d[t + '_hat'], method='spearman'):.2f}")
    print(d[["O", "N", "F", "F_hat", "F_V", "F_L", "S", "S_hat", "D"]].round(2).to_string(index=False))


if __name__ == "__main__":
    main(*sys.argv[1:])
