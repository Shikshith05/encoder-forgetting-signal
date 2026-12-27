"""No-training version of the forgetting profile, scored on the confirmation runs.

Rules were fixed after the Kaggle run had finished but before its results file was opened (see RULES.md).
python score.py freeze            fit on the 220 known runs, write frozen.json
python score.py score <results>   predict and score the 288 new runs in <results>/runs.csv
"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
H = Path(__file__).resolve().parent
P, LAM, RIDGE = ["zs_acc_train", "IIMM", "logC"], 2.0, 0.3
NC = dict(OxfordIIITPet=37, Flowers102=102, EuroSAT=10, DTD=47, CIFAR100=100, SVHN=10, GTSRB=43, FGVCAircraft=100,
          FashionMNIST=10, MNIST=10, Imagenette=10, Food101=101, STL10=10, CIFAR10=10, KMNIST=10, BloodMNIST=8)


def stats(path):
    F = pd.DataFrame(json.load(open(path))).T
    F.columns = [c.replace("_X", "") for c in F.columns]
    return F.astype(float)


def effects(tr, y):
    n = sorted(set(tr.O) | set(tr.N)); ix = {d: j for j, d in enumerate(n)}; i = np.arange(len(tr))
    X = np.zeros((len(tr), 1 + 2 * len(n))); X[:, 0] = 1
    X[i, 1 + tr.O.map(ix).to_numpy(int)] = 1; X[i, 1 + len(n) + tr.N.map(ix).to_numpy(int)] = 1
    R = np.eye(X.shape[1]) * RIDGE; R[0, 0] = 0
    b = np.linalg.solve(X.T @ X + R, X.T @ (tr[y] / tr.thA_zs_acc_A_train).to_numpy())
    return b[0], pd.Series(b[1:1 + len(n)], n), pd.Series(b[1 + len(n):], n)


def info(t, F):   # IIMM's line plus the same extra information our version uses
    return np.c_[np.ones(len(t)), t.pre_IIMM_B, t.pre_zs_acc_B_train, t.thA_zs_acc_A_train, t.O.map(F.IIMM),
                 t.O.map(F.logC), t.N.map(F.logC)]


def freeze():
    root = H.parents[2]
    k = pd.read_csv(H.parent / "known_runs.csv")
    F = pd.concat([stats(root / "forgetting_formula/results_final/pretrained_stats.json"),
                   stats(root / "forgetting_profile/results/pretrained_stats.json")])
    F = F[~F.index.duplicated(keep="last")].loc[sorted(NC)]; F["logC"] = np.log([NC[d] for d in F.index])
    G = F[P]; m, s = G.mean(), G.std(); Z = ((G - m) / s).to_numpy(); out = {"mean": m.to_dict(), "std": s.to_dict()}
    for y in ("F_V", "F_L"):
        c, a, b = effects(k, y); out[y] = {"c": c}
        for name, e in (("fragility", a), ("damage", b)):
            e = e[G.index]
            w = np.linalg.solve(Z.T @ Z + LAM * np.eye(len(P)), Z.T @ (e - e.mean()).to_numpy())
            out[y][name] = {"known": e.to_dict(), "mean": e.mean(), "weights": dict(zip(P, w))}
    f = lambda X: np.linalg.lstsq(X, k.total, rcond=None)[0].tolist()
    out["iimm"], out["iimm_info"] = f(np.c_[np.ones(len(k)), k.pre_IIMM_B]), f(info(k, F))
    out["known_features"] = G.to_dict("index")
    json.dump(out, open(H / "frozen.json", "w"), indent=1)


def score(res):
    z = json.load(open(H / "frozen.json")); res = Path(res)
    d = json.load(open(H.parent / "datasets.json"))
    N = stats(res / "pretrained_stats.json").loc[list(d)]; N["logC"] = np.log([len(d[x]["classes"]) for x in N.index])
    F = pd.concat([pd.DataFrame(z["known_features"]).T, N[P]])
    t = pd.read_csv(res / "runs.csv"); assert len(t) == 288 and not t.duplicated(["O", "N"]).any()
    t["new"] = np.where(t.O.isin(d), t.O, t.N); t["partner"] = np.where(t.O.isin(d), t.N, t.O)
    m, s = pd.Series(z["mean"]), pd.Series(z["std"])
    for y in ("F_V", "F_L"):
        e = {}
        for name in ("fragility", "damage"):
            q = z[y][name]
            e[name] = {**q["known"], **(q["mean"] + ((N[P] - m) / s) @ pd.Series(q["weights"])).to_dict()}
        t["p" + y] = (z[y]["c"] + t.O.map(e["fragility"]) + t.N.map(e["damage"])) * t.thA_zs_acc_A_train
    t["ours"] = t.pF_V + t.pF_L
    t["iimm"] = z["iimm"][0] + z["iimm"][1] * t.pre_IIMM_B
    t["iimm_info"] = info(t, F) @ np.array(z["iimm_info"])
    t.to_csv(H / "predictions.csv", index=False)

    def test(u, g):
        r = np.random.default_rng(0); w = np.ones((10000, len(u)))
        for c in ("new", "partner"):
            x, l = pd.factorize(u[c]); w *= r.multinomial(len(l), [1 / len(l)] * len(l), 10000)[:, x]
        ok = w.sum(1) > 0; lo, hi = np.percentile((w[ok] @ g) / w[ok].sum(1), [2.5, 97.5])
        drop = min(g[(u[c] != v).to_numpy()].mean() for c in ("new", "partner") for v in u[c].unique())
        return f"gain {g.mean():.2f} ({lo:.2f} to {hi:.2f}), lowest with one dataset removed {drop:.2f}: " + (
            "PASS" if lo > 0 and drop > 0 else "NOT SHOWN")
    err = lambda u, c: (u[c] - u.total).abs().to_numpy()
    for name, u in (("all 288 runs (the verdict)", t), ("252 runs without MNIST/Imagenette", t[~t.partner.isin(["MNIST", "Imagenette"])])):
        print("==", name)
        for c in ("ours", "iimm", "iimm_info"): print(f"  error {c}: {err(u, c).mean():.2f}")
        for c in ("iimm", "iimm_info"): print(f"  vs {c}:", test(u, err(u, c) - err(u, "ours")))
        v = u[(u.F_V - u.F_L).abs() > 5]; vis = (v.F_V > v.F_L).to_numpy(); hit = (v.pF_V > v.pF_L).to_numpy() == vis
        print(f"  encoder: right {hit.mean():.3f}, always vision {vis.mean():.3f}, n {len(v)};",
              test(v, 100 * (hit.astype(float) - vis)))
    print((t.assign(ours=err(t, "ours"), iimm=err(t, "iimm"), iimm_info=err(t, "iimm_info"))
           .groupby("new")[["ours", "iimm", "iimm_info", "total"]].mean()).round(2).to_string())


if __name__ == "__main__":
    freeze() if sys.argv[1] == "freeze" else score(sys.argv[2])
