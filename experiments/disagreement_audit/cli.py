"""Create a blinded labeling request or score returned labels for a CLIP audit."""
from argparse import ArgumentParser
import csv
import json
from pathlib import Path

import numpy as np

from experiments.disagreement_audit.audit import AuditPlan, estimate, plan


def read_rows(path, columns):
    with path.open(newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None or not set(columns) <= set(reader.fieldnames):
            raise ValueError(f"Expected columns: {', '.join(columns)}.")
        rows = [{name: (row[name] or "").strip() for name in columns} for row in reader]
    ids = [row["image_id"] for row in rows]
    if len(set(ids)) != len(ids) or any(not identifier for identifier in ids):
        raise ValueError("Image IDs must be unique and nonempty.")
    return rows


def request(args):
    rows = read_rows(args.predictions, ("image_id", "pf", "fp"))
    if any(not (row["pf"] and row["fp"]) for row in rows):
        raise ValueError("Both mixed predictions are required for each image.")
    audit = plan([row["pf"] for row in rows], [row["fp"] for row in rows], args.budget, args.seed)
    sample = [rows[index] for index in audit.indices]
    args.output.mkdir()
    with (args.output / "label_requests.csv").open("x", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(("image_id", "label"))
        writer.writerows((row["image_id"], "") for row in sample)
    with (args.output / "plan.json").open("x") as handle:
        json.dump({"pool_size": audit.pool_size, "disagreements": audit.disagreements, "sample": sample},
                  handle, indent=2)
        handle.write("\n")
    print(f"Requested {len(sample)} labels from {audit.disagreements} disagreements among {audit.pool_size} images.")


def score(args):
    recorded = json.loads(args.plan.read_text())
    sample = recorded["sample"]
    rows = read_rows(args.labels, ("image_id", "label"))
    labels = {row["image_id"]: row["label"] for row in rows}
    if set(labels) != {row["image_id"] for row in sample} or any(not label for label in labels.values()):
        raise ValueError("Return one nonempty label for each requested image.")
    audit = AuditPlan(recorded["pool_size"], recorded["disagreements"],
                      np.arange(len(sample)), np.asarray([row["pf"] for row in sample], dtype=str),
                      np.asarray([row["fp"] for row in sample], dtype=str))
    print(json.dumps(estimate(audit, [labels[row["image_id"]] for row in sample]), indent=2))


def main():
    parser = ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    select = commands.add_parser("request", help="Select images using only mixed-model predictions.")
    select.add_argument("predictions", type=Path)
    select.add_argument("output", type=Path)
    select.add_argument("--budget", type=int, required=True)
    select.add_argument("--seed", type=int, default=1729)
    select.set_defaults(run=request)
    finish = commands.add_parser("score", help="Score the returned labels against a saved plan.")
    finish.add_argument("plan", type=Path)
    finish.add_argument("labels", type=Path)
    finish.set_defaults(run=score)
    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
