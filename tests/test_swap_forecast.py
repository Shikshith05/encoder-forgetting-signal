import json

import numpy as np
import pandas as pd
import pytest

from experiments.swap_forecast import evaluate
from experiments.swap_forecast.audit_existing import sign_ceiling
from experiments.swap_forecast.forecast import decide, probe_table, score, targets, vertex_bootstrap
from src.swap_shapley import shapley_split


def grid(names, noise, seed=0, frozen=False):
    """Synthetic runs. frozen=True: the probe is noise and the control feature carries the signal."""
    rng, rows = np.random.default_rng(seed), []
    for o in names:
        for n in names:
            if o == n:
                continue
            for lr in (1e-5, 3e-5):
                F, S = rng.uniform(5, 80), rng.uniform(-50, 50)
                zs = F if frozen else rng.uniform()
                rows.append(dict(O=o, N=n, lr=lr, seed=0, F=F, S=S, F_hat=F + rng.normal(0, noise),
                                 S_hat=S + rng.normal(0, noise), iimm_N=rng.uniform(), zs_N=zs,
                                 gap_v=rng.uniform(), gap_l=rng.uniform()))
    return pd.DataFrame(rows)


def test_signed_target_is_exactly_the_shapley_difference():
    for a in np.random.default_rng(0).uniform(0, 100, (200, 4)):
        s = shapley_split(*a)
        F, S = targets(*a)
        assert S == pytest.approx(s["F_V"] - s["F_L"]) and F == pytest.approx(s["total"])


def test_symmetric_score_cannot_label_reversed_pairs():
    assert sign_ceiling(pd.Series([True, False, True, True]), pd.Series(["a", "a", "b", "b"])) == 3


def test_good_probe_passes_and_noise_fails():
    dev, held = grid("abcd", 3), grid("uvwxyz", 3, seed=1)
    assert all(score(dev, held)[t]["pass"] for t in "FS")
    assert not any(score(dev, grid("uvwxyz", 80, seed=1))[t]["pass"] for t in "FS")


def test_probe_must_beat_the_strongest_control():
    result = score(grid("abcd", 10, frozen=True), grid("uvwxyz", 10, seed=1, frozen=True))["F"]
    assert result["control_mae"]["zero-shot"] < 1e-6 and not result["pass"]


def test_vertex_bootstrap_of_a_constant_gain_is_that_gain():
    g = grid("abcd", 1)
    assert np.allclose(vertex_bootstrap(g, np.full((len(g), 2), 4.0)), 4.0)


def test_missing_snapshot_is_refused():
    rows = [dict(O="a", N="b", lr=1e-5, seed=0, step=s, A_pp=90, A_pf=80, A_fp=70, A_ff=60) for s in (8, 12, 16)]
    assert probe_table(pd.DataFrame(rows)).iloc[0][["F_hat", "S_hat"]].tolist() == [30, 10]
    with pytest.raises(ValueError):
        probe_table(pd.DataFrame(rows[:2]))


def test_evaluate_reads_run_files(tmp_path, monkeypatch, capsys):
    for lr, drop in ((1e-5, 5), (3e-5, 40)):
        for o, n in ("ab", "ba"):
            acc = dict(A_pp=90, A_pf=90 - drop / 2, A_fp=90 - drop / 4, A_ff=90 - drop)
            (tmp_path / f"s0_{o}_{n}_{lr:g}.json").write_text(json.dumps(dict(
                O=o, N=n, lr=lr, seed=0, gap_v=1, gap_l=1, iimm_N=1, zs_N=1, new_test_acc=90, final_test=acc,
                snapshots=[dict(step=s, **acc) for s in (8, 12, 16)])))
    monkeypatch.setattr("sys.argv", ["evaluate", "--dev", str(tmp_path)])
    evaluate.main()
    report = json.loads(capsys.readouterr().out)
    assert report["stage1_continue"] and report["stage1_runs"] == 4
    r = report["lr_response"]["F"]
    assert r["probe_mae"] == pytest.approx(0) and r["frozen_mae"] == pytest.approx(35)


def test_decision_rule():
    assert decide(2, 10, 5) == "continue"
    assert decide(40, 10, 5) == "switch to the protected update"
    assert decide(9, 10, 5).startswith("continue, re-check")
