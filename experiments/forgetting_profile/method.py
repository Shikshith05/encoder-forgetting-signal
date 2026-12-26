"""The forgetting profile and the methods it is compared with (prereg.md). No GPU needed.

Share of old accuracy lost on O->N  =  c + fragility[O] + damage[N], fitted by ridge regression, separately for the
vision and the language part. Multiplied by the accuracy on O before training on N, it gives points.
"""
from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
KNOWN = ["OxfordIIITPet", "Flowers102", "EuroSAT", "DTD", "CIFAR100", "SVHN",
         "GTSRB", "FGVCAircraft", "FashionMNIST", "MNIST", "Imagenette"]
RIDGE = 0.3
COLS = ["O", "N", "total", "F_V", "F_L", "thA_zs_acc_A_train", "pre_IIMM_B", "pre_zs_acc_B_train"]


def profile(train, test, target):
    """Predicted points of `target` for the pairs in `test`, from the finished runs in `train`."""
    names = sorted(set(train.O) | set(train.N) | set(test.O) | set(test.N))
    at = {d: i for i, d in enumerate(names)}

    def design(d):
        X = np.zeros((len(d), 1 + 2 * len(names)))
        rows = np.arange(len(d))
        X[:, 0] = 1
        X[rows, 1 + d.O.map(at).to_numpy(int)] = 1
        X[rows, 1 + len(names) + d.N.map(at).to_numpy(int)] = 1
        return X
    X = design(train)
    R = np.eye(X.shape[1]) * RIDGE
    R[0, 0] = 0
    share = (train[target] / train.thA_zs_acc_A_train).to_numpy(float)
    return design(test) @ np.linalg.solve(X.T @ X + R, X.T @ share) * test.thA_zs_acc_A_train.to_numpy(float)


def line(train, test, col):
    X = np.column_stack([np.ones(len(train)), train[col]])
    a, b = np.linalg.lstsq(X, train.total.to_numpy(float), rcond=None)[0]
    return a + b * test[col].to_numpy(float)


def predict_all(known, new_runs, new, refs):
    """Predict every run of the dataset `new` that is not a reference run. `known` holds runs between known datasets."""
    mine = new_runs[(new_runs.O == new) | (new_runs.N == new)]
    partner = np.where(mine.O == new, mine.N, mine.O)
    is_ref = np.isin(partner, refs)
    ref, test = mine[is_ref], mine[~is_ref].copy()
    assert len(ref) == 2 * len(refs)
    train = pd.concat([known[COLS], ref[COLS]], ignore_index=True)
    as_old = (test.O == new).to_numpy()

    def by_role(values):   # average over the reference runs with the new dataset in the same role
        role = (ref.O == new).to_numpy()
        return np.where(as_old, values[role].mean(), values[~role].mean())
    iimm = line(train, test, "pre_IIMM_B")
    test["new_dataset"], test["partner"] = new, partner[~is_ref]
    test["profile_V"], test["profile_L"] = profile(train, test, "F_V"), profile(train, test, "F_L")
    test["profile"] = test.profile_V + test.profile_L
    test["iimm"] = iimm
    test["zero_shot"] = line(train, test, "pre_zs_acc_B_train")
    test["average"] = train.total.mean()
    test["ref_average"] = by_role(ref.total.to_numpy(float))
    test["no_ref"] = profile(known, test, "total")
    test["iimm_ref"] = iimm + by_role(ref.total.to_numpy(float) - line(train, ref, "pre_IIMM_B"))
    return test
