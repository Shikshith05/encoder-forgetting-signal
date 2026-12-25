"""Final test of F7 against the base paper on new datasets (prereg_final.md).

python final_test.py --check    show what is ready and what is left; trains nothing
python final_test.py            run everything and write FINAL_RESULTS.md and FINAL_RESULTS.csv
python final_test.py --score    rewrite the results files from the finished runs
Safe to stop: run it again and finished runs are skipped.
"""
from __future__ import annotations
import argparse, copy, json, shutil, sys, time
import numpy as np
import pandas as pd
from common_ff import CKPT, G12, HERE, REPO, base_cfg, get_loader, log

KNOWN = ["OxfordIIITPet", "Flowers102", "EuroSAT", "DTD", "CIFAR100", "SVHN"]
NEW = ["GTSRB", "FGVCAircraft", "FashionMNIST", "MNIST", "Imagenette"]
ALL = KNOWN + NEW
FULL, SMALL = 2000, 1000
OUT = HERE / "results_final"
FROZEN = HERE / "final_frozen.json"
TMP_CKPT = G12 / "final_ckpt"      # source models trained here; each is deleted once its runs are done
KGRID = 10 ** np.linspace(-3, 3, 6001)
NAMES = {"F7": "**Our formula (F7)**", "F1": "IIMM (base paper)", "F2": "Zero-shot accuracy on the new dataset",
         "F1s": "IIMM with our shape and training steps", "F0": "Always guess the average"}
LINEAR = {"F0": [], "F1": ["pre_IIMM_B"], "F2": ["pre_zs_acc_B_train"]}


def run_list():
    pairs = [(o, n) for o in ALL for n in ALL if o != n and (o in NEW or n in NEW)]
    return [(o, n, FULL) for o, n in pairs] + [(o, n, SMALL) for o, n in pairs if n in NEW]


# ------------------------------------------------------------------ formulas
def exponent(df, f):
    s = df["steps"].to_numpy(float) / 32
    if f == "F1s":
        return df["pre_IIMM_B"].to_numpy(float) * s
    return (1 - df["thA_zs_acc_B_train"].to_numpy(float) / 100) * df["thA_S_intra_A"].to_numpy(float) * s


def predict(df, f, c):
    if f in LINEAR:
        return np.full(len(df), float(c[0])) + sum(b * df[x].to_numpy(float) for b, x in zip(c[1:], LINEAR[f]))
    return df["thA_zs_acc_A_train"].to_numpy(float) * (1 - np.exp(-c[0] * exponent(df, f)))


def fit(df, f):
    y = df["total"].to_numpy(float)
    if f in LINEAR:
        X = np.column_stack([np.ones(len(df))] + [df[x].to_numpy(float) for x in LINEAR[f]])
        return np.linalg.lstsq(X, y, rcond=None)[0].tolist()
    return [float(KGRID[int(np.argmin([((predict(df, f, [k]) - y) ** 2).sum() for k in KGRID]))])]


def freeze():
    if FROZEN.exists():
        raise SystemExit("final_frozen.json already exists; it must not be refitted.")
    D = pd.read_csv(HERE / "pair_parameters_30.csv")
    assert len(D) == 30
    FROZEN.write_text(json.dumps({"fitted_on": "30 finished pairs (pair_parameters_30.csv)",
                                  "constants": {f: fit(D, f) for f in NAMES}}, indent=2))
    print(FROZEN.read_text())


# ------------------------------------------------------------------ scoring
def dataset_interval(df, gain, draws=10000):
    """95% interval of the mean gain when whole datasets are resampled with replacement."""
    ds = sorted(set(df.O) | set(df.N))
    pos = {d: i for i, d in enumerate(ds)}
    o, n = df.O.map(pos).to_numpy(), df.N.map(pos).to_numpy()
    c = np.random.default_rng(0).multinomial(len(ds), [1 / len(ds)] * len(ds), size=draws)
    w = c[:, o] * c[:, n]
    ok = w.sum(1) > 0
    return np.percentile((w[ok] @ gain) / w[ok].sum(1), [2.5, 97.5]).tolist()


def score(df, const):
    y = df["total"].to_numpy(float)
    pred = {f: predict(df, f, const[f]) for f in NAMES}
    err = {f: np.abs(y - p) for f, p in pred.items()}
    res = {"n": len(df), "methods": {}, "gain": {}}
    for f, p in pred.items():
        r2 = 1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum()
        rho = float(pd.Series(p).corr(pd.Series(y), method="spearman")) if np.std(p) > 1e-9 else None
        res["methods"][f] = {"MAE": float(err[f].mean()), "R2": float(r2), "Spearman": rho}
        if f != "F7":
            g = err[f] - err["F7"]
            lo, hi = dataset_interval(df, g)
            res["gain"][f] = {"mean": float(g.mean()), "interval": [lo, hi], "above_zero": bool(lo > 0)}
    g = err["F1"] - err["F7"]
    res["gain_over_F1_without"] = {d: float(g[((df.O != d) & (df.N != d)).to_numpy()].mean())
                                   for d in ALL if d in set(df.O) | set(df.N)}
    beats = res["gain"]["F1"]["above_zero"] and min(res["gain_over_F1_without"].values()) > 0
    res["verdict"] = "BEATS THE BASE PAPER" if beats else "NOT SHOWN"
    return res, pred


def table(head, rows):
    return ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)] + ["| " + " | ".join(map(str, r)) + " |" for r in rows]


def write_results():
    f = OUT / "runs.csv"
    if not f.exists():
        print("No finished runs yet.")
        return
    d = pd.read_csv(f)
    total, complete = len(run_list()), len(d) == len(run_list())
    res, pred = score(d, json.loads(FROZEN.read_text())["constants"])
    out = pd.DataFrame({"old_dataset": d.O, "new_dataset": d.N, "train_images": d.cap, "training_steps": d.steps,
                        "old_accuracy_before": d.A_pp, "old_accuracy_after": d.A_ff, "total_forgetting": d.total,
                        "vision_forgetting": d.F_V, "language_forgetting": d.F_L,
                        **{f"predicted_{k}": pred[k] for k in NAMES}})
    out.round(3).to_csv(HERE / "FINAL_RESULTS.csv", index=False)
    md = ["# Final test: does our formula beat the base paper?", "", f"**Status:** {len(d)} of {total} runs finished."]
    if complete:
        g = res["gain"]
        md += ["", f"**Verdict: {res['verdict']}**", ""]
        md += table(["Method", "Error (points)", "R2", "Spearman", "Our gain (95% interval)", "We beat it"],
                    [[NAMES[k], f"{m['MAE']:.2f}", f"{m['R2']:.3f}", "-" if m["Spearman"] is None else f"{m['Spearman']:.3f}"]
                     + (["-", "-"] if k == "F7" else [f"{g[k]['mean']:.2f} ({g[k]['interval'][0]:.2f} to {g[k]['interval'][1]:.2f})",
                                                      "yes" if g[k]["above_zero"] else "not shown"])
                     for k, m in res["methods"].items()])
        md += ["", "Lower error is better. A win needs the whole interval above 0.", "",
               "## Gain over the base paper with one dataset removed", ""]
        md += table(["Removed", "Gain (points)"], [[k, f"{v:.2f}"] for k, v in res["gain_over_F1_without"].items()])
        parts = {"Usual size (80 runs)": d.cap == FULL, "1,000 images (50 runs)": d.cap == SMALL,
                 "Both datasets new": d.O.isin(NEW) & d.N.isin(NEW)}
        md += ["", "## Error by group (points)", ""]
        md += table(["Group", "Runs"] + [NAMES[k].replace("**", "") for k in NAMES],
                    [[k, int(m.sum())] + [f"{np.abs(d.total[m] - pred[x][m.to_numpy()]).mean():.2f}" for x in NAMES]
                     for k, m in parts.items()])
        res["groups"] = {k: int(m.sum()) for k, m in parts.items()}
        (OUT / "final_score.json").write_text(json.dumps(res, indent=2))
    else:
        md += ["", "Not complete, so there is no verdict yet."]
    clear = d.total > 1
    md += ["", f"Vision forgot more in {int((d.F_V > d.F_L)[clear].sum())} of {int(clear.sum())} runs with more than 1 point lost.",
           "", "## How it was run", ""]
    env = OUT / "environment.json"
    for s in json.loads(env.read_text()) if env.exists() else []:
        md.append(f"- {s['started']}: {s['gpu']}, torch {s['torch']}, open_clip {s['open_clip']}")
    md += ["- Rules fixed in advance: `prereg_final.md`. Every run is in `FINAL_RESULTS.csv`.", ""]
    (HERE / "FINAL_RESULTS.md").write_text("\n".join(md), encoding="utf-8")
    print(f"wrote FINAL_RESULTS.md and FINAL_RESULTS.csv ({len(d)} of {total} runs)")


# ------------------------------------------------------------------ running
def finished():
    f = OUT / "runs.csv"
    return {(r.O, r.N, int(r.cap)) for r in pd.read_csv(f).itertuples()} if f.exists() else set()


def check():
    import torch
    G12.mkdir(parents=True, exist_ok=True)
    gpu = torch.cuda.is_available()
    ready = {"NVIDIA GPU found": gpu,
             "GPU memory free (needs about 3.3 GB)": gpu and torch.cuda.mem_get_info()[0] >= 3.3e9,
             "frozen constants": FROZEN.exists(),
             "disk space (16 GB)": min(shutil.disk_usage(p).free for p in (G12, REPO)) > 16e9 or bool(finished())}
    for k, v in ready.items():
        print(f"[{'ok' if v else 'MISSING'}] {k}")
    print(f"runs left: {len([r for r in run_list() if r not in finished()])} of {len(run_list())}")
    return all(ready.values())


def stats(model, tokenizer, preprocess, name, cfg):
    """Task statistics on up to 2,000 train images, as in s4_params.py."""
    from s4_params import task_stats
    from src.common import extract_image_features, extract_text_features
    loader, _, classes = get_loader(name, preprocess, cfg, "train")
    I, y = extract_image_features(model, loader, "cuda")
    T = extract_text_features(model, tokenizer, classes, cfg["prompts"], "cuda")
    return task_stats(I.astype(np.float64), T.astype(np.float64), y, "X")


def run():
    import open_clip, torch
    import s2_pairs as s2
    from src.common import free_model, load_clip
    from src.swap_shapley import swap_from_features
    OUT.mkdir(exist_ok=True)
    TMP_CKPT.mkdir(parents=True, exist_ok=True)
    base = base_cfg()
    base["data"]["max_images"] = FULL
    env = OUT / "environment.json"
    sessions = json.loads(env.read_text()) if env.exists() else []
    env.write_text(json.dumps(sessions + [{"started": time.strftime("%Y-%m-%d %H:%M:%S"), "gpu": torch.cuda.get_device_name(0),
                                           "torch": torch.__version__, "open_clip": open_clip.__version__}], indent=2))
    pre_file = OUT / "pretrained_stats.json"
    pre = json.loads(pre_file.read_text()) if pre_file.exists() else {}
    model, preprocess, tokenizer = load_clip(None, device="cuda", cfg=base)
    s2.EVAL_PREPROCESS = preprocess
    for d in ALL:
        if d not in pre:
            pre[d] = stats(model, tokenizer, preprocess, d, base)
            pre_file.write_text(json.dumps(pre, indent=2))
            log(f"pretrained CLIP on {d}: zero-shot {pre[d]['zs_acc_X_train']:.2f}")
    free_model(model)
    del model
    torch.cuda.empty_cache()
    done = finished()
    rows = pd.read_csv(OUT / "runs.csv").to_dict("records") if done else []
    for o in ALL:
        todo = [r for r in run_list() if r[0] == o and r not in done]
        if not todo:
            continue
        ck = next((p for p in (CKPT / f"theta_{o}.pt", TMP_CKPT / f"theta_{o}.pt") if p.exists()), None)
        if ck is None:
            ck = TMP_CKPT / f"theta_{o}.pt"
            model, _, _, _, _ = s2.train_with_retry(None, o, s2.LR_SOURCE, base, f"theta_{o}")
            model.cpu()
            torch.save(model.state_dict(), ck.with_suffix(".tmp"))
            ck.with_suffix(".tmp").replace(ck)
            free_model(model)
            del model
            torch.cuda.empty_cache()
        model, _, tokenizer = load_clip(str(ck), device="cuda", cfg=base)
        own = stats(model, tokenizer, preprocess, o, base)
        on_new = {n: stats(model, tokenizer, preprocess, n, base) for n in dict.fromkeys(r[1] for r in todo)}
        I_p, T_p, labels, ids = s2.test_features(model, preprocess, tokenizer, o, base)
        free_model(model)
        del model
        torch.cuda.empty_cache()
        for _, n, cap in todo:
            cfg = copy.deepcopy(base)
            cfg["data"]["max_images"] = cap
            model, tokenizer, st, batch, steps = s2.train_with_retry(str(ck), n, s2.LR_PAIR, cfg, f"{o}->{n} ({cap})")
            I_f, T_f, labels_f, ids_f = s2.test_features(model, preprocess, tokenizer, o, base)
            free_model(model)
            del model
            torch.cuda.empty_cache()
            if not (np.array_equal(labels, labels_f) and list(ids) == list(ids_f)):
                raise RuntimeError(f"{o}->{n}: test image order differs")
            row, _ = swap_from_features(I_p, I_f, T_p, T_f, labels, f"{o}->{n}", ids,
                                        scale=float(base["model"]["logit_scale"]),
                                        threshold=float(base["confidence"]["confident_wrong_threshold"]))
            rows.append({"O": o, "N": n, "cap": cap, **row, "steps": steps, "batch": batch,
                         "optimizer_steps_skipped": st.get("optimizer_steps_skipped"), "train_seconds": st["train_seconds"],
                         "thA_zs_acc_A_train": own["zs_acc_X_train"], "thA_S_intra_A": own["S_intra_X"],
                         "thA_zs_acc_B_train": on_new[n]["zs_acc_X_train"], "pre_IIMM_B": pre[n]["IIMM_X"],
                         "pre_zs_acc_B_train": pre[n]["zs_acc_X_train"]})
            tmp = OUT / "runs.tmp"
            pd.DataFrame(rows).to_csv(tmp, index=False)
            tmp.replace(OUT / "runs.csv")
            log(f"run {len(rows)}/{len(run_list())} {o}->{n} ({cap} images): lost {row['total']:.2f} points")
        if ck.parent == TMP_CKPT:
            ck.unlink()


def main():
    ap = argparse.ArgumentParser()
    for a in ("--check", "--score", "--freeze"):
        ap.add_argument(a, action="store_true")
    a = ap.parse_args()
    if a.freeze:
        return freeze()
    if a.score:
        return write_results()
    ok = check()
    if a.check or not ok:
        raise SystemExit(0 if ok else "Fix the MISSING items first.")
    try:
        run()
    finally:
        write_results()


if __name__ == "__main__":
    main()
