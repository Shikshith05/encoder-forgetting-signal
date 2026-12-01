"""Prepare the calibration-only participant case bank and a separate research key."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.diagnostic_decisions.evaluate import load_cases
from experiments.diagnostic_decisions.grid import DOMAINS
from experiments.diagnostic_decisions.policy import FAMILIES, candidate_ids
from experiments.encoder_signal_next.statistics import expect_grid

PLAYLIST_SEED = 73133
PLAYLISTS = 15
TARGET = 180


def encode(obj):
    return (json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n").encode()


def schedule(ids):
    rng = np.random.default_rng(PLAYLIST_SEED)
    blocks = rng.permutation(ids).reshape(PLAYLISTS, 6)
    return [rng.permutation(np.concatenate((blocks[i], blocks[(i + 7) % PLAYLISTS]))).tolist()
            for i in range(PLAYLISTS)]


def build_bank(cases):
    frame = pd.DataFrame([{key: row[key] for key in ("id", "O", "N", "seed")} for row in cases])
    expect_grid(frame, DOMAINS)
    if frame.id.nunique() != len(cases):
        raise ValueError("Case identifiers must be unique.")
    allowed = sorted(set().union(*(candidate_ids(family) for family in FAMILIES)))
    public, key = {}, {}
    for num, case in enumerate(sorted(cases, key=lambda row: row["id"]), 1):
        code = f"Q{num:03d}"
        public[code] = {name: case["cal"][name] for name in (*allowed, "vision-only", "text-only")}
        key[code] = {name: case["test"][name] for name in allowed}
    participant = {"version": 1, "cases": public, "playlists": schedule(sorted(public))}
    key = {"case_bank_sha256": sha256(encode(participant)).hexdigest(), "test": key}
    return participant, key


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    public, key = build_bank(load_cases(args.run))
    args.output.mkdir()
    (args.output / "cases.json").write_bytes(encode(public))
    (args.output / "scoring-key.json").write_bytes(encode(key))
    print(key["case_bank_sha256"])


if __name__ == "__main__":
    main()
