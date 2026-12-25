"""Finish the forgetting-formula study on the laptop GPU. Safe to stop and start again.

python run_remaining.py --check   show what is ready, what is left and the estimated time (trains nothing)
python run_remaining.py           run steps 2-6; finished pairs are skipped, so a restart loses at most one pair
"""
from __future__ import annotations
import argparse, ctypes, json, shutil, subprocess, sys, time
import pandas as pd
from common_ff import CKPT, DATA_FF, FEAT, G12, G12_CACHE, HERE, OLD, RES, all_datasets, datasets_info, new_datasets

STEPS = ["s2_pairs", "s3_features", "s4_params", "s5_analysis", "s6_encoder"]
EVAL_SECONDS, FEATURE_SECONDS, OTHER_SECONDS = 40, 55, 600   # per pair, per feature file, params + analysis (allowance)


def remaining():
    news, ds = new_datasets(), all_datasets()
    pairs = [(a, b) for a in ds for b in ds if a != b and (a in news or b in news)]
    f = RES / "test_pairs_results.csv"
    done = set(zip(*pd.read_csv(f)[["O", "N"]].T.values)) if f.exists() else set()
    files = [(m, d, s) for m in ["pre"] + [f"theta_{d}" for d in ds] for d in ds for s in ("train", "test")
             if not (m == f"theta_{d}" and s == "test") and not (FEAT / f"{m}_{d}_{s}.npz").exists()]
    return [p for p in pairs if p not in done], files


def estimate(todo, files):
    """Training time per new dataset, from the runs already made on this GPU."""
    t = pd.concat([pd.read_csv(G12 / "results" / "grid12_results.csv"), pd.read_csv(RES / "test_pairs_results.csv")])
    per = t.groupby("N")["train_seconds"].mean()
    train = sum(per[n] for _, n in todo)
    return per, train, train + EVAL_SECONDS * len(todo) + FEATURE_SECONDS * len(files) + OTHER_SECONDS


def check():
    import torch
    todo, files = remaining()
    gpu = torch.cuda.is_available()
    free = torch.cuda.mem_get_info()[0] / 1e9 if gpu else 0.0
    ready = {"GPU": gpu, "GPU memory free (needs about 3.3 GB)": free >= 3.3,
             "six source checkpoints": all((CKPT / f"theta_{d}.pt").exists() for d in all_datasets()),
             "old-dataset test features": all((G12_CACHE / f"p_{d}.npz").exists() for d in OLD),
             "CIFAR-100 and SVHN data": (DATA_FF / "cifar-100-python" / "train").exists()
             and all((DATA_FF / f"{s}_32x32.mat").exists() for s in ("train", "test")),
             "frozen encoder coefficients": (HERE / "encoder_frozen.json").exists(),
             "disk space (2 GB)": shutil.disk_usage(G12).free > 2e9}
    for k, v in ready.items():
        print(f"[{'ok' if v else 'MISSING'}] {k}")
    per, train, total = estimate(todo, files)
    print(f"GPU memory free: {free:.1f} GB; new datasets: {datasets_info()['new']}")
    print(f"pairs left: {len(todo)}; feature files left: {len(files)}")
    print("training minutes per pair, by new dataset:", json.dumps((per / 60).round(1).to_dict()))
    print(f"estimate: training {train / 3600:.1f} h, everything {total / 3600:.1f} h")
    return all(ready.values())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    ok = check()
    if a.check:
        raise SystemExit(0 if ok else 1)
    if not ok:
        raise SystemExit("Fix the MISSING items first.")
    if sys.platform == "win32":   # keep Windows from sleeping while this process lives (does not stop update restarts)
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)
    with open(HERE / "chain.log", "a", encoding="utf-8") as log:
        for s in STEPS:
            for attempt in (1, 2):
                line = f"=== {s} start {time.strftime('%Y-%m-%d %H:%M:%S')} (attempt {attempt})"
                print(line, flush=True)
                log.write(line + "\n")
                log.flush()
                rc = subprocess.run([sys.executable, "-u", f"{s}.py"], cwd=HERE, stdout=log, stderr=subprocess.STDOUT).returncode
                log.write(f"=== {s} {'done' if rc == 0 else f'FAILED (exit {rc})'} {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
                log.flush()
                if rc == 0:
                    break
            else:
                raise SystemExit(f"{s} failed twice; see chain.log. Run the same command again to resume.")
    print("All steps done. Read analysis.md and results/encoder_primary.json.")


if __name__ == "__main__":
    main()
