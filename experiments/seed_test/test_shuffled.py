import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Subset

import shuffled as sh
from shuffled import run


class OrderTests(unittest.TestCase):
    def test_batches(self):
        original = list(range(9, 402, 3))
        orders = []
        for s in (1, 2, 1):
            loader = DataLoader(Subset(range(402), original.copy()), batch_size=64)
            ids = [f"train_{i}" for i in original]
            expected = sh.permute(loader, ids, s)
            observed = torch.cat(list(loader)).tolist()
            self.assertEqual(expected, [f"train_{i}" for i in observed])
            self.assertCountEqual(original, observed)
            self.assertNotEqual(original, observed)
            orders.append(observed)
        self.assertNotEqual(orders[0], orders[1])
        self.assertEqual(orders[0], orders[2])

    def test_test_order(self):
        with patch.object(sh, "original_loader", return_value=(None, ["a", "b"], [])):
            self.assertEqual(sh.ordered_loader("MNIST", None, {}, "test")[1], ["a", "b"])

    def test_gate(self):
        fixed = pd.read_csv(run.HERE / "all_runs.csv")
        with tempfile.TemporaryDirectory() as tmp, patch.object(run, "OUT", Path(tmp)), \
                contextlib.redirect_stdout(io.StringIO()):
            for s in sh.SEEDS:
                folder = run.directory(s)
                folder.mkdir()
                d = fixed[(fixed.seed == s) & (fixed.O == "MNIST") & (fixed.N == "StanfordCars")].copy()
                for name in sh.PILOT[:2]:
                    a = dict(original="base", order=str(s), members="same", count=2000)
                    (folder / (name + ".json")).write_text(json.dumps(a))
                    (folder / (name + ".ids")).write_text(str(s))
                d.to_csv(folder / "runs.csv", index=False)
            with self.assertRaisesRegex(ValueError, "identical"):
                sh.gate()
            for s in sh.SEEDS:
                p = run.directory(s) / "runs.csv"
                d = pd.read_csv(p)
                d["A_pf"] += s
                d.to_csv(p, index=False)
            sh.export()
            self.assertEqual(len(pd.read_csv(run.OUT / "shuffled_runs.csv")), 2)
            d["test_ids"] = "changed"
            d.to_csv(p, index=False)
            with self.assertRaisesRegex(AssertionError, "test IDs"):
                sh.gate()


if __name__ == "__main__":
    unittest.main()
