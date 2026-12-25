"""Finish the forgetting-formula study on one NVIDIA GPU (laptop, desktop or Kaggle). Safe to stop and start again.

python run_remaining.py --check   show what is ready, what is left and the estimated time (trains nothing)
python run_remaining.py           run everything and write RESULTS.md and RESULTS.csv; finished pairs are skipped, so a restart loses at most one pair
"""
from __future__ import annotations
import argparse, ctypes, json, shutil, subprocess, sys, time
import pandas as pd
from common_ff import CKPT, DATA_FF, DEV_CSV, FEAT, G12, HERE, REPO, RES, all_datasets, datasets_info, new_datasets

STEPS = ["s2_pairs", "s3_features", "s4_params", "s5_analysis", "s6_encoder", "s7_summary"]
EVAL_SECONDS, FEATURE_SECONDS, OTHER_SECONDS = 40, 55, 600   # per pair, per feature file, params + analysis (allowance)


def remaining():
    news, ds = new_datasets(), all_datasets()
    pairs = [(a, b) for a in ds for b in ds if a != b and (a in news or b in news)]
    f = RES / "test_pairs_results.csv"
    done = set(zip(*pd.read_csv(f)[["O", "N"]].T.values)) if f.exists() else set()
    files = [(m, d, s) for m in ["pre"] + [f"theta_{d}" for d in ds] for d in ds for s in ("train", "test")
             if not (m == f"theta_{d}" and s == "test") and not (FEAT / f"{m}_{d}_{s}.npz").exists()]
    return [p for p in pairs if p not in done], files


def estimate(todo, files, sources):
    """Training time from the runs already made on an NVIDIA T1200 laptop GPU; most GPUs are faster."""
    t = pd.concat([pd.read_csv(DEV_CSV), pd.read_csv(RES / "test_pairs_results.csv")])
    per = t.groupby("N")["train_seconds"].mean()
    train = sum(per[n] for _, n in todo) + sum(per[d] for d in sources)
    return per, train, train + EVAL_SECONDS * len(todo) + FEATURE_SECONDS * len(files) + OTHER_SECONDS


def check():
    import torch
    G12.mkdir(parents=True, exist_ok=True)
    todo, files = remaining()
    sources = [d for d in all_datasets() if not (CKPT / f"theta_{d}.pt").exists()]
    gpu = torch.cuda.is_available()
    free = torch.cuda.mem_get_info()[0] / 1e9 if gpu else 0.0
    disk = 20 if sources else 2
    ready = {"NVIDIA GPU found": gpu, "GPU memory free (needs about 3.3 GB)": free >= 3.3,
             "frozen encoder coefficients": (HERE / "encoder_frozen.json").exists(),
             "development results": DEV_CSV.exists(),
             f"disk space ({disk} GB)": min(shutil.disk_usage(p).free for p in (G12, REPO)) > disk * 1e9}
    for k, v in ready.items():
        print(f"[{'ok' if v else 'MISSING'}] {k}")
    have_new = (DATA_FF / "cifar-100-python").exists() and (DATA_FF / "train_32x32.mat").exists()
    print(f"work folder: {G12}")
    print(f"source models: {'all six found' if not sources else 'will train ' + ', '.join(sources)}")
    print(f"CIFAR-100 and SVHN: {'found' if have_new else 'will download'}")
    _, train, total = estimate(todo, files, sources)
    print(f"pairs left: {len(todo)}; feature files left: {len(files)}; new datasets: {datasets_info()['new']}")
    print(f"estimate on an NVIDIA T1200 laptop GPU: training {train / 3600:.1f} h, everything {total / 3600:.1f} h "
          "(downloads not included)")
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
                subprocess.run([sys.executable, "s7_summary.py"], cwd=HERE)   # keep a summary of what did finish
                raise SystemExit(f"{s} failed twice; see chain.log. Run the same command again to resume.")
    print("All steps done. Results: RESULTS.md and RESULTS.csv in this folder.")


if __name__ == "__main__":
    main()
