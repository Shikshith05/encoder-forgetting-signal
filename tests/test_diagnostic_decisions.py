"""Check release behavior and participant data segregation."""
import json

import numpy as np
import pytest

from experiments.diagnostic_decisions.policy import (
    FAMILIES, candidate_ids, counterfactual_family, select, signed_family, utility, weights,
)
from experiments.diagnostic_decisions.score_study import analysis
from experiments.diagnostic_decisions.study_store import Study


def metric(loss, gain, flips):
    return {"old_loss": loss, "new_gain": gain, "flips": flips}


def test_decision_prefers_positive_gain_only_within_both_budgets():
    keys = candidate_ids("shared")
    outcomes = dict(zip(keys, (metric(0, 0, 0), metric(6, 12, 4), metric(2, 5, 10.1),
                              metric(5, 4, 10), metric(4, -1, 8), metric(3, 4, 9)), strict=True))
    assert select(outcomes, keys) == keys[-1]
    assert utility(outcomes["full"]) == 11
    assert select(outcomes, ("keep", "full")) == "keep"


def test_crossed_logic_and_bilinear_weights():
    cal = {"keep": metric(0, 0, 0), "text-only": metric(1, 12, 2),
           "vision-only": metric(12, 2, 14), "full": metric(13, 14, 16)}
    assert signed_family(cal) == "vision-damped"
    assert counterfactual_family(cal) == "vision-damped"
    assert np.allclose(weights((.2, .4)), (.48, .32, .12, .08))


def test_dry_run_randomization_is_paired_and_excluded_from_scoring(tmp_path):
    bank = tmp_path / "bank.json"
    bank.write_text(json.dumps({"version": 1, "playlists": [["a"] * 12] * 15}))
    db = tmp_path / "study.sqlite"
    study = Study(bank, db, "dry-run")
    one, two = study.enroll(), study.enroll()
    assert one.arm != two.arm and one.playlist == two.playlist
    assert study.resume(one.code) == one
    assert study.next_trial(one) == (0, "a", None)
    study.set_family(one, 0, FAMILIES[0])
    with pytest.raises(ValueError, match="unavailable"):
        study.submit(one, 0, "vision-damped-1")
    study.submit(one, 0, "shared-1")
    assert study.next_trial(one) == (1, "a", None)
    with pytest.raises(ValueError, match="excluded"):
        analysis(db, bank, tmp_path / "key.json")
