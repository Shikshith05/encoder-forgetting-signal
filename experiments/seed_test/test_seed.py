import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import run


class Tests(unittest.TestCase):
    def test_bins(self):
        self.assertAlmostEqual(run.ece([0, 1/15, 1], np.array([1, 0, 1])), (1+1/15)/3)
        self.assertAlmostEqual(run.ece([0.5, 0.5], np.array([0, 1])), 0)

    def test_swap(self):
        x = np.eye(2)
        row, _ = run.measure(x, x[::-1], x, x[::-1], np.arange(2), "a->b", ["a", "b"],
                             scale=100., threshold=0.9)
        self.assertEqual([row["ece_"+h] for h in run.conditions], [0, 1, 1, 0])

    def test_gate_and_export(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(run, "OUT", Path(tmp)):
            with self.assertRaises(AssertionError):
                run.check_pilot()
            for s, item in run.pilot.items():
                folder = run.directory(s)
                folder.mkdir()
                row = dict(zip(run.keys, item))
                for name in item[:2]:
                    (folder / (name+".ids")).write_text("fixture")
                row.update(batch=64, steps=32, total=0, F_V=0, F_L=0, test_ids="fixture")
                row.update({"ece_"+h: 0 for h in run.conditions})
                pd.DataFrame([row]).to_csv(folder / "runs.csv", index=False)
            run.check_pilot()
            with patch("builtins.print"):
                run.report()
            self.assertEqual(len(pd.read_csv(Path(tmp)/"all_runs.csv")), 291)
            (run.directory(2) / "MNIST.ids").write_text("changed")
            with self.assertRaises(AssertionError):
                run.check_pilot()


if __name__ == "__main__":
    unittest.main()
