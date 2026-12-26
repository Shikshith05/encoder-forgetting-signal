"""Confirmation test of the forgetting profile on nine more datasets (prereg.md).

python run_confirm.py --check    show what is ready and what is left; trains nothing
python run_confirm.py            run everything and write RESULTS.md and RESULTS.csv
python run_confirm.py --score    rewrite the results files from the finished runs
Safe to stop: run it again and finished runs are skipped. It stops by itself after 10.5 hours, before Kaggle's 12-hour
limit, and continues from an earlier version's output if that is added as a notebook input.
"""
from __future__ import annotations
import os, shutil, sys, time
from pathlib import Path
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent), str(HERE.parent.parent / "forgetting_formula")]
import run_profile as rp   # method, training loop and verdict rules are those of the first test, unchanged
import data

START, HOURS = time.time(), float(os.environ.get("FF_HOURS", 10.5))
INPUT = Path("/kaggle/input")


class TimeUp(Exception):
    pass


def setup():
    rp.KNOWN = rp.KNOWN + rp.NEW if "Food101" not in rp.KNOWN else rp.KNOWN   # the first test's datasets are now known
    rp.NEW = list(data.INFO)
    rp.HERE, rp.OUT, rp.DISK = HERE, HERE / "results", 35
    rp.NOTE = ("This is the second test of the same method. The first one (`../RESULTS.md`, five datasets) was NOT SHOWN; "
               "both must be reported.")


def continue_earlier():
    """Copy the finished runs of an earlier Kaggle version, if one was added as input."""
    if (rp.OUT / "runs.csv").exists() or not INPUT.exists():
        return
    ours = {(o, n) for o, n, _ in rp.run_list()}
    best = max(((len(d), f.parent) for f in INPUT.rglob("runs.csv")
                if (d := pd.read_csv(f)).shape[0] and set(zip(d.O, d.N)) <= ours), default=None, key=lambda x: x[0])
    if best:
        shutil.copytree(best[1], rp.OUT, dirs_exist_ok=True)
        print(f"continuing from {best[0]} finished runs in {best[1]}", flush=True)


def limit_time():
    import s2_pairs as s2
    train = s2.train_with_retry

    def timed(*a, **k):
        if time.time() - START > HOURS * 3600:
            raise TimeUp
        return train(*a, **k)
    s2.train_with_retry = timed


def main():
    setup()
    continue_earlier()
    if not {"--check", "--score"} & set(sys.argv):
        limit_time()
    try:
        rp.main()
    except TimeUp:
        print("Stopped at the time limit. Finished runs are saved; run it again to continue.")


if __name__ == "__main__":
    main()
