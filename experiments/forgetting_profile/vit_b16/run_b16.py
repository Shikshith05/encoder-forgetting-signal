"""The forgetting profile on CLIP ViT-B/16 (prereg.md). Made for Kaggle with GPU T4 x2; needs a GPU with 8 GB free.

python run_b16.py --check    show what is ready and what is left; trains nothing
python run_b16.py            run everything; RESULTS.md, all_runs.csv and progress.log are updated during the run
python run_b16.py --score    rewrite the results files from the finished runs

Each old dataset is one job, and each GPU takes the next job when it is free. Safe to stop: finished runs are skipped. It stops
by itself after 10.5 hours and continues from an earlier version's output if that is added as a notebook input.
"""
from __future__ import annotations
import json, os, shutil, subprocess, sys, time
from pathlib import Path
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "confirm")]
import run_confirm as rc   # brings in the datasets, method, training loop and verdict rules unchanged
rp, engine = rc.rp, rc.rp.engine
import no_training_b16 as nt

MODEL = "ViT-B-16"
OUT = Path(os.environ.get("FF_OUT") or ("/kaggle/working/b16_results" if Path("/kaggle/working").exists() else HERE / "output"))
HOURS = float(os.environ.get("FF_HOURS", 10.5))
START = float(os.environ.get("FF_START") or time.time())
INPUT, TRIES, POLL = Path("/kaggle/input"), 3, 15
NOTE = ("Model: **CLIP ViT-B/16**. Everything else is the same as in the ViT-B/32 test. On ViT-B/32 the first test (five datasets) "
        "was NOT SHOWN and the second (nine datasets) beat the base paper; both must be reported.")

rc.setup()                                   # 16 known datasets, nine test datasets
rp.HERE, rp.OUT, rp.NOTE = OUT, OUT / "results", NOTE
PARTS = OUT / "parts"
KNOWN_PAIRS = [(o, n, rp.FULL) for o, n in pd.read_csv(HERE.parent / "confirm" / "known_runs.csv")[["O", "N"]].itertuples(index=False)]
ALL_RUNS = KNOWN_PAIRS + rp.run_list()
SOURCES = rp.KNOWN + rp.NEW


def cost(run):
    """Rough seconds of one run; most of the time goes to the class names of the new dataset."""
    return 60 + 0.9 * nt.CLASSES[run[1]]


def config():
    cfg = rp_base_cfg()
    cfg["model"]["name"] = MODEL
    return cfg


rp_base_cfg = engine.base_cfg


def use_b16(folder, runs):
    """Point the unchanged training loop at ViT-B/16 and at one job."""
    engine.base_cfg = config
    engine.CKPT = engine.G12 / "b16_unused"      # never pick up a saved ViT-B/32 model
    engine.TMP_CKPT = engine.G12 / "b16_ckpt"
    engine.OUT, engine.ALL, engine.run_list = folder, SOURCES, lambda: runs


# ------------------------------------------------------------------ one job, in its own process
def job(source):
    folder = PARTS / source
    folder.mkdir(parents=True, exist_ok=True)
    stats = OUT / "pretrained_stats.json"
    if stats.exists():
        shutil.copy(stats, folder / "pretrained_stats.json")
    use_b16(folder, [r for r in ALL_RUNS if r[0] == source])
    rc.START, rc.HOURS = START, HOURS
    rc.limit_time()
    try:
        engine.run()
    except rc.TimeUp:
        print("Stopped at the time limit.", flush=True)


# ------------------------------------------------------------------ results
def finished():
    files = [f for f in sorted(PARTS.glob("*/runs.csv")) if f.parent.name in SOURCES]
    d = pd.concat([pd.read_csv(f) for f in files], ignore_index=True) if files else pd.DataFrame(columns=["O", "N", "cap"])
    if d.duplicated(["O", "N"]).any() or not set(zip(d.O, d.N)) <= {r[:2] for r in ALL_RUNS}:
        raise RuntimeError("unexpected or repeated runs in the results folder")
    return d


def save(path, write):
    tmp = path.with_name(path.name + ".tmp")
    write(tmp)
    tmp.replace(path)


def write_results():
    d = finished()
    d.insert(0, "model", MODEL)
    save(OUT / "all_runs.csv", lambda p: d.to_csv(p, index=False))
    if len(d) < len(ALL_RUNS):
        md = ["# Forgetting profile on CLIP ViT-B/16", "", f"**Status:** {len(d)} of {len(ALL_RUNS)} runs finished. Not complete, so "
              "there is no verdict yet.", ""]
        if len(d):
            md += [f"Average so far: {d.total.mean():.1f} points lost, {d.F_V.mean():.1f} from vision and {d.F_L.mean():.1f} from "
                   "language.", ""]
            md += rp.md_table(["Old dataset", "Runs finished", "Points lost", "Vision", "Language"],
                              [[o, f"{len(g)} of {sum(r[0] == o for r in ALL_RUNS)}", f"{g.total.mean():.1f}", f"{g.F_V.mean():.1f}",
                                f"{g.F_L.mean():.1f}"] for o, g in d.groupby("O", sort=False)])
        save(OUT / "RESULTS.md", lambda p: p.write_text("\n".join(md), encoding="utf-8"))
        return False
    if set(d.batch) != {64}:
        raise RuntimeError("some runs did not use batch size 64, so there is no verdict")
    pairs = pd.Series(list(zip(d.O, d.N)))
    is_known = pairs.isin({r[:2] for r in KNOWN_PAIRS}).to_numpy()
    known, new = d[is_known].reset_index(drop=True), d[~is_known].reset_index(drop=True)
    known[nt.COLS].to_csv(OUT / "known_runs.csv", index=False)
    rp.OUT.mkdir(exist_ok=True)
    new.to_csv(rp.OUT / "runs.csv", index=False)
    sessions = [s for f in sorted(PARTS.glob("*/environment.json")) for s in json.loads(f.read_text())]
    first = {}
    for s in sorted(sessions, key=lambda s: s["started"]):
        first.setdefault((s["gpu"], s["torch"], s["open_clip"]), s)
    (rp.OUT / "environment.json").write_text(json.dumps(list(first.values()), indent=2))
    rp.write_results()
    extra, res, table = nt.report(known, new, json.loads((OUT / "pretrained_stats.json").read_text()), rp)
    (rp.OUT / "no_training_score.json").write_text(json.dumps(res, indent=2))
    table.to_csv(rp.OUT / "no_training_predictions.csv", index=False)
    f = OUT / "RESULTS.md"
    f.write_text(f.read_text(encoding="utf-8") + "\n" + "\n".join(extra), encoding="utf-8")
    shutil.copy(HERE / "prereg.md", OUT / "prereg.md")
    return True


# ------------------------------------------------------------------ running everything
def say(text):
    line = f"[{time.strftime('%H:%M:%S')}] {text}"
    print(line, flush=True)
    with open(OUT / "progress.log", "a", encoding="utf-8") as f:
        f.write(line + "\n")


def gpus():
    import torch
    return [i for i in range(torch.cuda.device_count()) if torch.cuda.mem_get_info(i)[0] >= 8e9]


def check():
    engine.G12.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    free, found = shutil.disk_usage(engine.G12).free / 1e9, gpus()
    left = len(ALL_RUNS) - len(finished())
    ready = {f"GPU with 8 GB free (found {len(found)}; two are used if present)": bool(found),
             f"disk space at {engine.G12} (needs 35 GB, has {free:.0f} GB)": free > 35}
    for k, v in ready.items():
        print(f"[{'ok' if v else 'MISSING'}] {k}")
    print(f"model: {MODEL}\nresults folder: {OUT}\nruns left: {left} of {len(ALL_RUNS)}", flush=True)
    return all(ready.values())


def continue_earlier():
    """Copy the finished jobs of an earlier Kaggle version, if one was added as input."""
    if not INPUT.exists() or len(finished()):
        return
    best = None
    for f in INPUT.rglob("all_runs.csv"):
        d = pd.read_csv(f)
        if "model" in d and len(d) and set(d.model) == {MODEL} and (best is None or len(d) > best[0]):
            best = (len(d), f.parent)
    if best:
        shutil.copytree(best[1] / "parts", PARTS, dirs_exist_ok=True)
        if (best[1] / "pretrained_stats.json").exists():
            shutil.copy(best[1] / "pretrained_stats.json", OUT / "pretrained_stats.json")
        say(f"continuing from {len(finished())} finished runs in {best[1]}")


def launch(name, gpu):
    log = open(OUT / "logs" / f"{name}.log", "a", encoding="utf-8")
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": str(gpu), "FF_START": str(START), "FF_OUT": str(OUT), "PYTHONUNBUFFERED": "1"}
    return subprocess.Popen([sys.executable, str(HERE / "run_b16.py"), "--job", name], env=env, stdout=log, stderr=subprocess.STDOUT)


def download():
    from fetch import get_ready
    from src.common import load_clip
    say("downloading the model and all datasets first (up to about an hour)")
    load_clip(None, device="cpu", cfg=config())
    for name in rp.NEW + rp.KNOWN:
        get_ready(name)


def job_stats():
    """Zero-shot accuracy and IIMM of the pretrained model on every dataset; needed once."""
    use_b16(OUT / "parts" / "stats", [])
    engine.OUT.mkdir(parents=True, exist_ok=True)
    engine.run()
    shutil.copy(engine.OUT / "pretrained_stats.json", OUT / "pretrained_stats.json")


def tail(name, n=15):
    f = OUT / "logs" / f"{name}.log"
    return "\n".join(f.read_text(encoding="utf-8", errors="replace").splitlines()[-n:])


def run_all(devices):
    """Returns the jobs that kept failing."""
    (OUT / "logs").mkdir(exist_ok=True)
    if not (OUT / "pretrained_stats.json").exists():
        say("measuring the pretrained model on all datasets")
        if launch("stats", devices[0]).wait():
            raise SystemExit("The first step failed:\n" + tail("stats"))
    d = finished()
    done = set(zip(d.O, d.N))
    work = {o: sum(cost(r) for r in ALL_RUNS if r[0] == o and r[:2] not in done) for o in SOURCES}
    queue = sorted((o for o in SOURCES if work[o]), key=lambda o: -work[o])   # longest jobs first keeps both GPUs busy
    begun, total, running, tries, failed = time.time(), sum(work.values()), {}, {}, []
    price = {r[:2]: cost(r) for r in ALL_RUNS}
    while queue or running:
        late = time.time() - START > HOURS * 3600
        for g in devices:
            if g not in running and queue and not late:
                o = queue.pop(0)
                tries[o] = tries.get(o, 0) + 1
                running[g] = (o, launch(o, g))
                say(f"GPU {g}: started {o} as the old dataset")
        if late and not running:
            break
        time.sleep(POLL)
        ended = [g for g, (_, p) in running.items() if p.poll() is not None]
        now = finished()
        fresh = [r for r in now.itertuples() if (r.O, r.N) not in done]
        for r in fresh:
            done.add((r.O, r.N))
            total -= price[(r.O, r.N)]
            spent = sum(work.values()) - total
            left = (time.time() - begun) / spent * total / 3600
            say(f"{len(done)}/{len(ALL_RUNS)} {r.O} -> {r.N}: lost {r.total:.1f} points (vision {r.F_V:.1f}, language {r.F_L:.1f}) "
                f"| {(time.time() - START) / 3600:.1f} h so far, about {left:.1f} h left")
        if fresh and len(done) < len(ALL_RUNS):
            write_results()
        for g in ended:
            o, p = running.pop(g)
            if p.returncode:
                say(f"{o} stopped with an error (attempt {tries[o]} of {TRIES}):\n{tail(o)}")
                (queue if tries[o] < TRIES else failed).append(o)
    return failed


def main():
    if "--job" in sys.argv:
        name = sys.argv[sys.argv.index("--job") + 1]
        return job_stats() if name == "stats" else job(name)
    OUT.mkdir(parents=True, exist_ok=True)
    if "--score" in sys.argv:
        write_results()
        return print((OUT / "RESULTS.md").read_text(encoding="utf-8"))
    continue_earlier()
    ok = check()
    if "--check" in sys.argv or not ok:
        raise SystemExit(0 if ok else "Fix the MISSING items first.")
    failed = []
    try:
        if len(finished()) < len(ALL_RUNS):
            download()
            failed = run_all(gpus())
    finally:
        complete = write_results()
        left = len(ALL_RUNS) - len(finished())
        say("all runs finished; the verdicts are in RESULTS.md" if complete else
            f"{left} runs left. Add this output as a notebook input and run it again to continue.")
        shutil.make_archive(str(OUT), "zip", OUT)
    print((OUT / "RESULTS.md").read_text(encoding="utf-8"))
    if failed:
        raise SystemExit(f"These kept failing: {', '.join(failed)}. See the logs folder.")


if __name__ == "__main__":
    main()
