"""Run list, formulas and verdict rules of prereg_final.md, checked on made-up results."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

FF = Path(__file__).resolve().parents[1] / "experiments" / "forgetting_formula"
sys.path.insert(0, str(FF))
ft = pytest.importorskip("final_test")
CONST = json.loads((FF / "final_frozen.json").read_text())["constants"]


def fake(truth, noise=5.0):
    rng = np.random.default_rng(1)
    d = pd.DataFrame(ft.run_list(), columns=["O", "N", "cap"])
    d["steps"] = np.where(d.cap == ft.SMALL, 16, np.where(d.N == "Flowers102", 16, 32))
    per = lambda lo, hi: dict(zip(ft.ALL, rng.uniform(lo, hi, len(ft.ALL))))
    for col, side, lo, hi in (("thA_zs_acc_A_train", "O", 60, 99), ("thA_S_intra_A", "O", .5, .85),
                              ("thA_zs_acc_B_train", "N", 5, 95), ("pre_IIMM_B", "N", .42, .55),
                              ("pre_zs_acc_B_train", "N", 5, 95)):
        d[col] = d[side].map(per(lo, hi))
    d["total"] = ft.predict(d, truth, CONST[truth]) + rng.normal(0, noise, len(d))
    return d


def test_run_list_matches_plan():
    runs = ft.run_list()
    assert len(runs) == len(set(runs)) == 130
    assert sum(c == ft.FULL for *_, c in runs) == 80
    assert all(o in ft.NEW or n in ft.NEW for o, n, _ in runs)
    assert all(n in ft.NEW for _, n, c in runs if c == ft.SMALL)


def test_verdict_follows_the_truth():
    assert ft.score(fake("F7"), CONST)[0]["verdict"] == "BEATS THE BASE PAPER"
    assert ft.score(fake("F1"), CONST)[0]["verdict"] == "NOT SHOWN"


def test_f7_matches_the_earlier_implementation():
    s5 = pytest.importorskip("s5_analysis")
    d = fake("F7")
    assert np.allclose(ft.predict(d, "F7", CONST["F7"]), s5.predict(d, "F7", {"k": CONST["F7"][0]}))


def test_interval_is_wider_when_one_dataset_drives_the_gain():
    d = fake("F7")
    lo, hi = ft.dataset_interval(d, np.where((d.O == "MNIST") | (d.N == "MNIST"), 20.0, -1.0))
    assert lo < 0 < hi


@pytest.mark.parametrize("n, text", [(130, "**Verdict: BEATS THE BASE PAPER**"), (40, "no verdict yet")])
def test_results_files_are_written(tmp_path, monkeypatch, n, text):
    monkeypatch.setattr(ft, "HERE", tmp_path)
    monkeypatch.setattr(ft, "OUT", tmp_path)
    d = fake("F7").head(n)
    d.assign(A_pp=90.0, A_ff=90.0 - d.total, F_V=d.total * .7, F_L=d.total * .3).to_csv(tmp_path / "runs.csv", index=False)
    ft.write_results()
    md = (tmp_path / "FINAL_RESULTS.md").read_text(encoding="utf-8")
    assert text in md and f"{n} of 130 runs" in md
    assert len(pd.read_csv(tmp_path / "FINAL_RESULTS.csv")) == n
