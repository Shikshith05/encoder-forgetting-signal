"""Method, run list, verdict rules and results files of experiments/forgetting_profile, on made-up results."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

HERE = Path(__file__).resolve().parents[1] / "experiments" / "forgetting_profile"
sys.path.insert(0, str(HERE))
rp = pytest.importorskip("run_profile")
KNOWN_RUNS = pd.read_csv(HERE / "known_runs.csv")


def fake(world, noise=4.0):
    """Known and new runs from a world where forgetting follows the profile, or only IIMM."""
    rng = np.random.default_rng(3)
    names = rp.KNOWN + rp.NEW
    d = pd.DataFrame([(o, n) for o in names for n in names if o != n], columns=["O", "N"])
    per = lambda lo, hi: dict(zip(names, rng.uniform(lo, hi, len(names))))
    d["thA_zs_acc_A_train"] = d.O.map(per(60, 99))
    d["pre_IIMM_B"], d["pre_zs_acc_B_train"] = d.N.map(per(.42, .55)), d.N.map(per(5, 95))
    if world == "profile":
        for part in ("F_V", "F_L"):
            share = d.O.map(per(0, .3)) + d.N.map(per(0, .3))
            d[part] = share * d.thA_zs_acc_A_train + rng.normal(0, noise, len(d))
    else:
        total = -70 + 250 * d.pre_IIMM_B + rng.normal(0, noise, len(d))
        d["F_V"], d["F_L"] = total * .7, total * .3
    d["total"] = d.F_V + d.F_L
    d["A_pp"], d["A_ff"] = 90.0, 90.0 - d.total
    old = d[d.O.isin(rp.KNOWN) & d.N.isin(rp.KNOWN)]
    return old.reset_index(drop=True), d[d.O.isin(rp.NEW) ^ d.N.isin(rp.NEW)].reset_index(drop=True)


def test_run_list_matches_plan():
    runs = rp.run_list()
    assert len(runs) == len(set(runs)) == 110
    assert all((o in rp.NEW) != (n in rp.NEW) for o, n, _ in runs)
    assert not set(rp.NEW) & set(rp.KNOWN)


def test_known_runs_are_complete():
    assert len(KNOWN_RUNS) == 110 and not KNOWN_RUNS.duplicated(["O", "N"]).any()
    assert np.allclose(KNOWN_RUNS.F_V + KNOWN_RUNS.F_L, KNOWN_RUNS.total)


def test_predictions_do_not_use_the_answers():
    known, new = fake("profile")
    a = rp.predict_all(known, new, "Food101", rp.REFS)
    changed = new.copy()
    other = ~(changed.O.isin(rp.REFS) | changed.N.isin(rp.REFS))
    changed.loc[other, ["total", "F_V", "F_L"]] = 999.0
    b = rp.predict_all(known, changed, "Food101", rp.REFS)
    assert len(a) == 18
    for m in list(rp.NAMES) + ["profile_V", "profile_L"]:
        assert np.allclose(a[m], b[m]), m


def test_verdicts_follow_the_truth():
    assert rp.score(*fake("profile"))[0]["verdict_total"] == "BEATS THE BASE PAPER"
    res = rp.score(*fake("iimm"))[0]
    assert res["verdict_total"] == res["verdict_encoder"] == "NOT SHOWN"


@pytest.mark.parametrize("n, text", [(110, "How much is forgotten: BEATS THE BASE PAPER"), (30, "no verdict yet")])
def test_results_files(tmp_path, monkeypatch, n, text):
    known, new = fake("profile")
    monkeypatch.setattr(rp, "HERE", tmp_path)
    monkeypatch.setattr(rp, "OUT", tmp_path)
    known.to_csv(tmp_path / "known_runs.csv", index=False)
    new.head(n).to_csv(tmp_path / "runs.csv", index=False)
    rp.write_results()
    assert text in (tmp_path / "RESULTS.md").read_text(encoding="utf-8")
    out = pd.read_csv(tmp_path / "RESULTS.csv")
    assert len(out) == n and (n < 110 or out.reference_run.sum() == 20)
