"""Scoring rules of prereg_encoder.md, checked on made-up results."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

FF = Path(__file__).resolve().parents[1] / "experiments" / "forgetting_formula"
sys.path.insert(0, str(FF))
s6 = pytest.importorskip("s6_encoder")

OLD_ACC = {"Flowers102": 65.0, "EuroSAT": 35.0, "DTD": 45.0, "CIFAR100": 62.0, "SVHN": 15.0}
COEF = json.loads((FF / "encoder_frozen.json").read_text())["coefficients"]


def fake(sign=1.0, noise=2.0):
    rng = np.random.default_rng(0)
    pairs = [(o, n) for o in ("Flowers102", "EuroSAT", "DTD") for n in ("CIFAR100", "SVHN")]
    pairs += [(o, n) for o in ("CIFAR100", "SVHN") for n in (*OLD_ACC, "OxfordIIITPet") if n != o]
    d = pd.DataFrame(pairs, columns=["O", "N"])
    d[s6.ZS] = d.O.map(OLD_ACC)
    S = sign * (d[s6.ZS] * COEF["E1"][0][1] + COEF["E1"][0][0]) + rng.normal(0, noise, len(d))
    d["total"] = 60.0
    d["F_V"], d["F_L"] = 30 + S / 2, 30 - S / 2
    for c in ("pre_Gap_V", "pre_Gap_L", "pre_Con_TT", "thA_text_overlap", "pre_IIMM_B"):
        d[c] = rng.uniform(0.4, 0.9, len(d))
    return s6.prepare(d)


def test_true_signal_passes_and_reversed_signal_fails():
    tab, res = s6.score(fake(), COEF)
    assert len(fake()) == 16 and res["permutations"] == 120
    assert res["verdict"] == "PASS" and res["permutation_p"] == pytest.approx(1 / 120)
    assert tab.loc["E1", "AUROC"] == 1.0
    _, bad = s6.score(fake(sign=-1.0), COEF)
    assert bad["verdict"] == "NOT SHOWN" and bad["permutation_p"] > 0.9


def test_result_with_one_encoder_always_ahead_cannot_pass():
    d = fake()
    d["F_V"], d["F_L"] = 40.0 + d.S.rank(), 5.0
    _, res = s6.score(s6.prepare(d), COEF)
    assert not res["checks"]["direction"] and res["verdict"] == "NOT SHOWN"


def test_tiny_total_is_left_out_of_sign_count():
    d = fake()
    d.loc[0, "total"] = 0.5
    tab, _ = s6.score(d, COEF)
    assert (tab.n_sign == 15).all()


def test_frozen_primary_uses_only_old_dataset_accuracy():
    d = fake()
    a, b = COEF["E1"][0]
    assert np.allclose(s6.predict(d, "E1", COEF), a + b * d[s6.ZS])
