"""Run one Kaggle stage per process. All seed-specific state is isolated."""
import hashlib
import itertools
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
CONF = HERE.parent / "forgetting_profile" / "confirm"
OUT = Path(os.getenv("SEED_OUT", HERE / "output"))
os.environ["FF_WORK"] = str(HERE / "scratch")
sys.path.insert(0, str(CONF))
import run_confirm
import common_ff
import s2_pairs as pairs
import finetune
from src import swap_shapley as swaps
from fetch import get_ready

run_confirm.setup()
rp = run_confirm.rp
engine = rp.engine
baseline = pd.read_csv(CONF / "results/runs.csv")
keys = ["O", "N", "cap"]
grid = rp.run_list()
assert len(grid) == len(set(grid)) == len(baseline) == 288
assert set(grid) == set(baseline[keys].itertuples(index=False, name=None))
assert baseline.batch.eq(64).all()
ece_grid = [(a, b, 2000) for a, b in itertools.permutations(common_ff.OLD, 2)]
jobs = {1: grid, 2: grid, 0: ece_grid}
pilot = {1: grid[0], 2: grid[0], 0: ece_grid[1]}
original_swap = swaps.swap_from_features
conditions = ["pp", "pf", "fp", "ff"]


def ece(conf, correct):
    conf = np.asarray(conf, dtype=float)
    if not len(conf) or not ((0 <= conf) & (conf <= 1)).all():
        raise ValueError("Invalid confidence")
    bins = np.minimum((15 * conf).astype(int), 14)
    return np.abs(np.bincount(bins, weights=correct - conf, minlength=15)).sum() / len(conf)


def measure(*args, **kwargs):
    row, predictions = original_swap(*args, **kwargs)
    for h in conditions:
        d = predictions[predictions.hybrid == h]
        row["ece_" + h] = ece(d.conf, (d.pred == d.true).to_numpy())
    row["test_ids"] = digest(d.image_id)
    return row, predictions


def digest(ids):
    return hashlib.sha256(json.dumps(list(map(str, ids))).encode()).hexdigest()


class Timeout(Exception):
    pass


def train(start, name, lr, base, tag):
    if time.monotonic() > deadline:
        raise Timeout
    cfg = pairs.cfg_with(base, lr, 64)
    assert cfg["data"]["seed"] == 0 and cfg["finetune"]["epochs"] == 1
    assert cfg["model"]["name"] == "ViT-B-32"
    cfg["finetune"]["training_seed"] = seed
    finetune.seed_everything(seed)
    model, transform, tokenizer = pairs.load_clip(start, device="cuda", cfg=cfg)
    loader, ids, classes = pairs.get_loader(name, transform, cfg, "train")
    assert loader.batch_size == 64
    signature = engine.OUT / (name + ".ids")
    if signature.exists():
        assert signature.read_text() == digest(ids)
    signature.write_text(digest(ids))
    print(seed, tag, lr, len(loader), flush=True)
    stats = finetune.train_model(model, loader, tokenizer, classes, cfg["prompts"], cfg, "cuda")
    return model, tokenizer, stats, 64, len(loader)


def directory(s):
    return OUT / f"seed_{s}"


def read(s):
    path = directory(s) / "runs.csv"
    if not path.exists():
        return pd.DataFrame(columns=keys)
    df = pd.read_csv(path)
    assert not df.duplicated(keys).any() and df.batch.eq(64).all()
    assert set(df[keys].itertuples(index=False, name=None)) <= set(jobs[s])
    assert np.isfinite(df[["total", "F_V", "F_L"]]).all().all()
    for h in conditions:
        assert df["ece_" + h].between(0, 1).all()
    if s:
        assert df.steps.eq(df.merge(baseline[keys + ["steps"]], on=keys).steps_y).all()
    return df


def check_pilot():
    for s, item in pilot.items():
        assert item in set(read(s)[keys].itertuples(index=False, name=None)), "Run pilot first"
    a, b = (read(s).set_index(keys).loc[pilot[s]] for s in (1, 2))
    assert a.test_ids == b.test_ids
    for name in pilot[1][:2]:
        assert (directory(1) / (name + ".ids")).read_text() == (directory(2) / (name + ".ids")).read_text()


def execute(s, sample):
    global seed
    seed = s
    engine.OUT = directory(s)
    engine.CKPT = engine.TMP_CKPT = HERE / "scratch" / f"models_{s}"
    todo = [pilot[s]] if sample else jobs[s]
    done = set(read(s)[keys].itertuples(index=False, name=None))
    remaining = [item for item in todo if item not in done]
    if not remaining:
        return
    engine.run_list = lambda: todo
    engine.ALL = list(dict.fromkeys(x for item in remaining for x in item[:2]))
    pairs.train_with_retry = train
    swaps.swap_from_features = measure
    assert (pairs.LR_SOURCE, pairs.LR_PAIR) == (1e-5, 3e-5)
    for name in engine.ALL:
        get_ready(name)
    engine.run()


def report():
    parts = []
    lines = ["# ViT-B/32 results", "Seed 0 confirm rows come from the original experiment."]
    for s, expected in jobs.items():
        df = read(s)
        lines.append(f"{'Confirm' if s else 'Calibration'} seed {s} completed {len(df)}/{len(expected)} pairs.")
        if df.empty:
            continue
        parts.append(df.assign(seed=s, experiment="confirm" if s else "calibration"))
        if not s:
            for h in conditions:
                v = df["ece_" + h]
                lines.append(f"{h} mean ECE {v.mean():.5f}, change from pp {(v-df.ece_pp).mean():+.5f}.")
            continue
        for col in ("total", "F_V", "F_L"):
            delta = df.set_index(keys)[col] - baseline.set_index(keys)[col]
            lines.append(f"{col} vs seed 0, mean change {delta.mean():+.3f} pp, mean absolute change {delta.abs().mean():.3f} pp.")
        if len(df) == 288:
            result, _ = rp.score(pd.read_csv(CONF / "known_runs.csv"), df)
            (directory(s) / "score.json").write_text(json.dumps(result, indent=2))
            for label, r in [("baseline", json.loads((CONF / "results/score.json").read_text())), (s, result)]:
                m = r["methods"]
                lines.append(f"Seed {label} profile MAE {m['profile']['MAE']:.3f}, IIMM {m['iimm']['MAE']:.3f}, gain 95% CI {r['against']['iimm']['interval']}. {r['verdict_total']}. Encoder {r['verdict_encoder']}.")
    if parts:
        parts.append(baseline.assign(seed=0, experiment="confirm"))
        pd.concat(parts, ignore_index=True).assign(source_lr=1e-5, pair_lr=3e-5, epochs=1, image_seed=0).to_csv(OUT / "all_runs.csv", index=False)
    (OUT / "summary.md").write_text("\n\n".join(lines) + "\n")
    print(*lines, sep="\n")


if __name__ == "__main__":
    mode, = sys.argv[1:]
    if mode == "check":
        print("Validated grid", len(grid), len(ece_grid), pilot)
        sys.exit()
    assert mode in ("pilot", "1", "2", "ece", "report")
    OUT.mkdir(parents=True, exist_ok=True)
    deadline = time.monotonic() + 10.5 * 3600
    try:
        if mode == "pilot":
            for s in pilot:
                execute(s, True)
            check_pilot()
        elif mode != "report":
            check_pilot()
            execute(0 if mode == "ece" else int(mode), False)
    except Timeout:
        print("Time limit reached. Resume with saved output.")
    finally:
        report()
