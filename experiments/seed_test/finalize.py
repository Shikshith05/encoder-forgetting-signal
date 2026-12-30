"""Verify Kaggle's combined export before writing the final CSV and summary."""
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import run


def verify(table):
    groups = {}
    for seed in (0, 1, 2):
        part = table[(table.experiment == "confirm") & (table.seed == seed)]
        groups[seed] = part.set_index(run.keys, verify_integrity=True).sort_index()
    ref = run.baseline.set_index(run.keys).sort_index()
    cal = table[table.experiment == "calibration"].set_index(run.keys, verify_integrity=True)
    assert set(cal.index) == set(run.ece_grid) and cal.seed.eq(0).all()
    assert len(table) == 876 and table.batch.eq(64).all()
    for k, value in dict(source_lr=1e-5, pair_lr=3e-5, epochs=1, image_seed=0).items():
        assert table[k].eq(value).all(), k
    for s, d in groups.items():
        assert d.index.equals(ref.index) and d.steps.eq(ref.steps).all()
        if not s:
            np.testing.assert_allclose(d[ref.columns.drop("pair")], ref.drop(columns="pair"))
    assert groups[1].test_ids.equals(groups[2].test_ids)
    new = pd.concat([groups[1], groups[2], cal])
    assert new.test_ids.str.fullmatch("[a-f0-9]{64}").fillna(False).all()
    assert new.groupby(level="O").test_ids.nunique().eq(1).all()
    for h in run.conditions:
        assert new["ece_" + h].between(0, 1).all()
        assert table["A_" + h].between(0, 100).all()
    np.testing.assert_allclose(table.total, table.A_pp - table.A_ff, atol=1e-7)
    np.testing.assert_allclose(table.total, table.F_V + table.F_L, atol=1e-7)
    return groups, cal


def finalize(folder):
    table = pd.read_csv(folder / "all_runs.csv")
    groups, cal = verify(table)
    lines = ["# ViT-B/32 training seeds and calibration",
             "The CSV includes 288 original seed 0 rows, 288 repetitions each for seeds 1 and 2, and 12 seed 0 calibration pairs. All runs used batch 64 and one epoch per stage.",
             "## Confirmation",
             "Each seed uses 36 references and 252 predictions. Errors and changes are in percentage points."]
    for s, d in groups.items():
        path = (folder / f"seed_{s}" if s else run.CONF / "results") / "score.json"
        score = json.loads(path.read_text())
        assert score["n"] == 252
        m = score["methods"]
        lo, hi = score["against"]["iimm"]["interval"]
        lines.append(f"**Seed {s}**  Profile MAE {m['profile']['MAE']:.3f}, IIMM MAE {m['iimm']['MAE']:.3f}. Gain 95% interval [{lo:.3f}, {hi:.3f}]. Total forgetting verdict {score['verdict_total']}. Encoder verdict {score['verdict_encoder']}.")
        if s:
            delta = d[["total","F_V","F_L"]] - groups[0][["total","F_V","F_L"]]
            lines.append("Mean change from seed 0 (mean absolute change) for " + ", ".join(
                f"{name} {delta[k].mean():+.3f} ({delta[k].abs().mean():.3f})"
                for k, name in zip(delta, ["total", "vision", "language"])) + ".")
    lines += ["## Calibration", "Mean old-task ECE across all 12 directions, using 15 equal-width bins. The first letter denotes image weights and the second text weights. p means before stage two and f means after.",
              "| Swap | Mean ECE | Change from pp |\n|---|---:|---:|\n" + "\n".join(
                  f"| {h} | {cal['ece_'+h].mean():.5f} | {(cal['ece_'+h]-cal.ece_pp).mean():+.5f} |" for h in run.conditions)]
    table.to_csv(run.HERE / "all_runs.csv", index=False)
    (run.HERE / "summary.md").write_text("\n\n".join(lines)+"\n")


if __name__ == "__main__":
    finalize(Path(sys.argv[1]))
