"""Compare CLIP updates, add a task to a bundle, or classify one image."""
from argparse import ArgumentParser
import json
from pathlib import Path

from PIL import Image
import torch

from clip_retention.backbone import Backbone
from clip_retention.bundle import decode, encode
from clip_retention.core import Settings
from clip_retention.project import classify, compare, extend


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "mps", "cuda"))
    commands = parser.add_subparsers(dest="command", required=True)
    train = commands.add_parser("train")
    train.add_argument("--old", type=Path, required=True)
    train.add_argument("--new", type=Path, required=True)
    train.add_argument("--output", type=Path, required=True)
    train.add_argument("--epochs", type=int, default=12)
    grow = commands.add_parser("extend")
    grow.add_argument("checkpoint", type=Path)
    grow.add_argument("dataset", type=Path)
    grow.add_argument("name")
    grow.add_argument("output", type=Path)
    grow.add_argument("--epochs", type=int, default=12)
    predict = commands.add_parser("predict")
    predict.add_argument("checkpoint", type=Path)
    predict.add_argument("task")
    predict.add_argument("image", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(4)
    model = Backbone(args.weights, args.device)
    if args.command == "train":
        report, models = compare(args.old, args.new, model, settings=Settings(epochs=args.epochs))
        args.output.mkdir(parents=True, exist_ok=False)
        for method, bundle in models.items():
            (args.output / f"{method}.safetensors").write_bytes(encode(bundle))
        (args.output / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        print(args.output.resolve())
    elif args.command == "extend":
        saved = decode(args.checkpoint.read_bytes())
        report, updated = extend(saved, args.name, args.dataset, model, epochs=args.epochs)
        with args.output.open("xb") as handle:
            handle.write(encode(updated))
        print(json.dumps(report, indent=2, allow_nan=False))
    else:
        saved = decode(args.checkpoint.read_bytes())
        with Image.open(args.image) as image:
            report = classify(saved, args.task, image, model)
        print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
