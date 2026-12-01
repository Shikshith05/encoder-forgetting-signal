"""Run an encoder audit with a user-set definition of meaningful dominance."""
from argparse import ArgumentParser
from functools import partial
import json
from pathlib import Path
from secrets import randbits

import numpy as np

from experiments.disagreement_audit.cli import read_rows
from experiments.practical_encoder_audit.sequence import DEFAULT_MARGIN_PP, inspect
from experiments.sequential_encoder_audit.cli import score, write_batch


def request(args):
    rows = read_rows(args.predictions, ("image_id", "pf", "fp"))
    if not rows or any(not (row["pf"] and row["fp"]) for row in rows):
        raise ValueError("Supply both crossed predictions for every image in a nonempty pool.")
    seed = args.seed if args.seed is not None else randbits(64)
    eligible = [r for r in rows if r["pf"] != r["fp"]]
    result = inspect([], len(eligible), len(rows), margin=args.margin)
    order = np.random.default_rng(seed).permutation(len(eligible))
    sample = [eligible[i] for i in order]
    args.output.mkdir()
    with (args.output / "plan.json").open("x") as handle:
        json.dump({"pool_size": len(rows), "seed": seed, "sample": sample,
                   "decision_options": {"margin": args.margin}}, handle, indent=2)
        handle.write("\n")
    if result["next_batch"]:
        first_count = result["next_batch"]
        path = args.output / f"requests-{first_count}.csv"
        write_batch(path, sample[:first_count])
        result["next_requests"] = str(path)
    print(json.dumps(result, indent=2))


def main():
    parser = ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    select = commands.add_parser("request", help="Save the audit plan and request its first labels if needed.")
    select.add_argument("predictions", type=Path)
    select.add_argument("output", type=Path)
    select.add_argument("--margin", type=float, default=DEFAULT_MARGIN_PP)
    select.add_argument("--seed", type=int)
    select.set_defaults(run=request)
    finish = commands.add_parser("score", help="Score completed batches and request more if needed.")
    finish.add_argument("audit", type=Path)
    finish.add_argument("labels", nargs="*", type=Path)
    finish.set_defaults(run=partial(score, decide=inspect))
    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
