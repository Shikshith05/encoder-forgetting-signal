"""Training-order follow-up. Run from experiments/seed_test with shuffled.ipynb."""
import json
import os
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import run

SEEDS = (1, 2)
PILOT = ("MNIST", "StanfordCars", 2000)
assert PILOT == run.grid[0]
FORGET = ["total", "F_V", "F_L"]
METRICS = ["A_pp", "A_pf", "A_fp", "A_ff", *FORGET]
BASE = run.baseline.set_index(run.keys, verify_integrity=True)
run.OUT = Path(os.getenv("SHUFFLED_OUT", run.HERE / "shuffled_output"))
original_loader = run.pairs.get_loader


def test_hashes():
    # The historical seed 0 CSV predates ID logging. Both exact repeats have them.
    fixed = pd.read_csv(run.HERE / "all_runs.csv")
    fixed = fixed[(fixed.experiment == "confirm") & (fixed.seed > 0)]
    assert len(fixed) == 576 and fixed.test_ids.notna().all()
    assert fixed.groupby("O").test_ids.nunique().eq(1).all()
    return fixed.groupby("O").test_ids.first().to_dict()


def permute(loader, ids, seed):
    import torch
    from torch.utils.data import SequentialSampler, Subset
    assert seed in SEEDS and isinstance(loader.dataset, Subset)
    assert isinstance(loader.sampler, SequentialSampler)
    assert loader.batch_size == 64 and not loader.drop_last
    indices = list(loader.dataset.indices)
    assert len(set(indices)) == len(indices) == len(ids) == len(set(ids))
    assert all(str(x).endswith("_" + str(i)) for x, i in zip(ids, indices))
    order = torch.randperm(len(ids), generator=torch.Generator().manual_seed(seed)).tolist()
    loader.dataset.indices = [indices[i] for i in order]
    # Reconstruct IDs from the actual batches of the sequential sampler.
    by_index = dict(zip(indices, ids))
    observed = [by_index[loader.dataset.indices[i]] for batch in loader.batch_sampler for i in batch]
    assert observed == [ids[i] for i in order] and sorted(observed) == sorted(ids)
    assert observed != list(ids), "STOP: original image order"
    return observed


def ordered_loader(name, transform, cfg, split):
    loader, ids, classes = original_loader(name, transform, cfg, split)
    if split != "train":
        return loader, ids, classes
    assert cfg["data"]["seed"] == 0 and cfg["finetune"]["training_seed"] == run.seed
    ordered = permute(loader, ids, run.seed)
    audit = dict(original=run.digest(ids), order=run.digest(ordered),
                 members=run.digest(sorted(ids)), count=len(ids))
    path = run.engine.OUT / (name + ".json")
    if path.exists():
        assert json.loads(path.read_text()) == audit
    else:
        path.write_text(json.dumps(audit))
    print("TRAIN", run.seed, name, audit, flush=True)
    return loader, ordered, classes


def verify_metrics(rows):
    for a, b in ((0, 1), (0, 2), (1, 2)):
        if np.allclose(rows[a], rows[b], atol=1e-8, rtol=0):
            raise ValueError(f"STOP: identical pilot metrics for seeds {a} and {b}")


def validate(frames, hashes):
    for seed, df in frames.items():
        assert df.test_ids.eq(df.O.map(hashes)).all(), "STOP: test IDs changed"
        assert np.isfinite(df[METRICS]).all().all()
        assert np.allclose(df.total, df.A_pp - df.A_ff)
        assert np.allclose(df.total, df.F_V + df.F_L)
        for stage in ("O", "N"):
            for name in df[stage].unique():
                folder = run.directory(seed)
                a = json.loads((folder / (name + ".json")).read_text())
                assert (folder / (name + ".ids")).read_text() == a["order"]
                assert a["original"] != a["order"]
                for k, v in a.items():
                    df.loc[df[stage] == name, stage + "_" + k] = v
    data = pd.concat([df.assign(seed=s) for s, df in frames.items()], ignore_index=True)
    for stage in ("O", "N"):
        groups = data.groupby(stage)
        for k in ("members", "original", "count"):
            assert groups[stage + "_" + k].nunique().eq(1).all(), "STOP: training IDs changed"
        assert groups[stage + "_order"].nunique().equals(groups.seed.nunique()), "STOP: same order"
    return data


def gate():
    frames = {s: run.read(s) for s in SEEDS}
    df = validate(frames, test_hashes())
    values = {0: BASE.loc[PILOT, METRICS].to_numpy(float)}
    for s in SEEDS:
        row = frames[s].set_index(run.keys).loc[PILOT]
        values[s] = row[METRICS].to_numpy(float)
        print("Pilot", s, "MNIST", row.O_original[:12], "->", row.O_order[:12],
              "StanfordCars", row.N_original[:12], "->", row.N_order[:12],
              "test", row.test_ids[:12])
    print(pd.DataFrame.from_dict(values, orient="index", columns=METRICS).to_string())
    verify_metrics(values)
    print("PILOT PASS. Both training orders changed, test IDs match and results differ.", flush=True)
    return df


def export():
    df = gate()
    df = df.merge(BASE[FORGET].add_suffix("_seed0"), on=run.keys, validate="many_to_one")
    for col in FORGET:
        df["delta_" + col] = df[col] - df[col + "_seed0"]
    df = df.assign(image_seed=0, epochs=1, source_lr=1e-5, pair_lr=3e-5)
    df.to_csv(run.OUT / "shuffled_runs.csv", index=False)
    lines = ["# Training order sensitivity", f"Completed {len(df)}/576 rows."]
    for s in SEEDS:
        part = df[df.seed == s]
        lines.append(f"## Seed {s} ({len(part)}/288)")
        for col in FORGET:
            d = part["delta_" + col]
            lines.append(f"{col} vs seed 0, mean {d.mean():+.3f} pp, mean absolute {d.abs().mean():.3f} pp.")
        if len(part) == 288:
            score, _ = run.rp.score(pd.read_csv(run.CONF / "known_runs.csv"), part)
            assert score["n"] == 252
            (run.directory(s) / "score.json").write_text(json.dumps(score, indent=2))
            m, a = score["methods"], score["against"]["iimm"]
            lines.append(f"Profile MAE {m['profile']['MAE']:.3f}, IIMM {m['iimm']['MAE']:.3f}, "
                         f"gain {a['gain']:.3f}, 95% interval {a['interval']}. "
                         f"{score['verdict_total']}. Encoder {score['verdict_encoder']}.")
    (run.OUT / "shuffled_summary.md").write_text("\n\n".join(lines) + "\n")
    print(*lines, sep="\n", flush=True)


if __name__ == "__main__":
    action = sys.argv[1]
    run.OUT.mkdir(exist_ok=True, parents=True)
    if action == "prepare":
        for name in (PILOT[:2] if sys.argv[2] == "pilot" else run.rp.NEW + run.rp.KNOWN):
            run.get_ready(name)
    elif action in ("pilot", "full"):
        seed = int(sys.argv[2])
        assert seed in SEEDS
        if action == "full":
            gate()
        run.deadline = float(sys.argv[3])
        run.get_ready = lambda name: None  # parent prepared both splits
        run.pairs.get_loader = ordered_loader
        try:
            run.execute(seed, action == "pilot")
        except run.Timeout:
            print("Time limit reached. Resume with this output.")
    elif action == "export":
        export()
    else:
        raise ValueError(action)
