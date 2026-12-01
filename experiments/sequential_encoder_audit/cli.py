"""Request only useful labels and stop once the dominant CLIP encoder is clear."""
from argparse import ArgumentParser
import csv
import json
from pathlib import Path
from secrets import randbits

import numpy as np

from experiments.disagreement_audit.cli import read_rows
from experiments.sequential_encoder_audit.sequence import decision, look_sizes


def write_batch(path, rows):
    with path.open("x", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(("image_id", "label"))
        writer.writerows((row["image_id"], "") for row in rows)


def request(args):
    rows = read_rows(args.predictions, ("image_id", "pf", "fp"))
    if not rows or any(not (row["pf"] and row["fp"]) for row in rows):
        raise ValueError("Provide both mixed predictions for every image in a nonempty pool.")
    seed = args.seed if args.seed is not None else randbits(64)
    eligible = [row for row in rows if row["pf"] != row["fp"]]
    order = np.random.default_rng(seed).permutation(len(eligible))
    sample = [eligible[i] for i in order]
    first_count = look_sizes(len(sample))[0]
    args.output.mkdir()
    with (args.output / "plan.json").open("x") as handle:
        json.dump({"pool_size": len(rows), "seed": seed, "sample": sample}, handle, indent=2)
        handle.write("\n")
    first_path = args.output / f"requests-{first_count}.csv"
    write_batch(first_path, sample[:first_count])
    print(f"Requested {first_count} labels from {len(sample)} disagreements among {len(rows)} images.")
    print(first_path)


def score(args, decide=decision):
    saved = json.loads((args.audit / "plan.json").read_text())
    sample = saved["sample"]
    labels = {}
    for batch in args.labels:
        for row in read_rows(batch, ("image_id", "label")):
            key = row["image_id"]
            if key in labels or not row["label"]:
                raise ValueError("Each requested image must have exactly one completed label.")
            labels[key] = row["label"]
    observed = len(labels)
    prefix = sample[:observed]
    if set(labels) != {row["image_id"] for row in prefix}:
        raise ValueError("Return the completed annotation batches in the planned sequence.")
    values = [int(row["pf"] == labels[row["image_id"]]) - int(row["fp"] == labels[row["image_id"]])
              for row in prefix]
    result = decide(values, len(sample), saved["pool_size"], **saved.get("decision_options", {}))
    if result["next_batch"] is not None:
        next_count = observed + result["next_batch"]
        path = args.audit / f"requests-{next_count}.csv"
        if not path.exists():
            write_batch(path, sample[observed:next_count])
        result["next_requests"] = str(path)
    print(json.dumps(result, indent=2))


def main():
    parser = ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    select = commands.add_parser("request", help="Save a plan and the first blinded labeling batch.")
    select.add_argument("predictions", type=Path)
    select.add_argument("output", type=Path)
    select.add_argument("--seed", type=int)
    select.set_defaults(run=request)
    finish = commands.add_parser("score", help="Score filled batches and request more if needed.")
    finish.add_argument("audit", type=Path)
    finish.add_argument("labels", nargs="*", type=Path)
    finish.set_defaults(run=score)
    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
