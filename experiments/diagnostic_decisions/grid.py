"""Create fresh calibration and held-out decision records on real CLIP features."""
from argparse import ArgumentParser
import json
from pathlib import Path

import numpy as np
import torch

from clip_retention.backbone import Backbone, WEIGHTS_SHA256
from clip_retention.core import Adapter, Features, Settings, Vocabulary, logits, train
from experiments.boundary_preserving_adaptation.benchmark import dataset_specs, eligible
from experiments.diagnostic_decisions.policy import CORNERS, POINTS, weights
from experiments.encoder_reserve_next.grid import ParquetImages, STL
from experiments.encoder_release_gate.grid import ParquetImages as ParquetDigits
from experiments.encoder_signal_next.grid import permute, write

DOMAINS = ("CIFAR100", "EMNISTLetters", "FER2013", "OrganCMNIST", "STL10", "SVHN")
SETTINGS = Settings(epochs=16)
SPLIT_SEEDS = (1201, 1202, 1203)
SIZES = (640, 512, 512)


def all_domains(root, transform):
    specs = dataset_specs(root, transform)
    specs["STL10"] = ([ParquetImages(root / f"stl-{split}.parquet", transform)
                      for split in ("train", "test")], STL, (5000, 8000))
    specs["SVHN"] = ([ParquetDigits(root / f"svhn-{split}.parquet", "image", "label", transform)
                     for split in ("train", "test")],
                    tuple(f"street number digit {i}" for i in range(10)), (73257, 26032))
    return specs


def rule_out(rows, seeds, count):
    n = set().union(*(permute(rows, s)[:count] for s in seeds))
    return [i for i in rows if i not in n]


def fresh_pool(name, total, test):
    if name in ("STL10", "SVHN"):
        sizes = (384, 384) if test else ((512, 1024) if name == "STL10" else (1024,))
        rows = list(range(total))
        rows = rule_out(rows, (0, 1, 2), sizes[0])
        if name == "STL10":
            rows = rule_out(rows, (411, 412, 413), sizes[1])
        return rows
    return rule_out(eligible(name, total, test), (921, 922, 923), 384)


def cache_dataset(name, spec, model, destination):
    parts, classes, lengths = spec
    if tuple(map(len, parts)) != lengths:
        raise ValueError(f"Unexpected official split size for {name}.")
    vocab = model.vocabulary(name, classes)
    arrays = {"classes": np.asarray(vocab.classes), "text": vocab.text_features}
    for j, dataset in enumerate(parts):
        pool = fresh_pool(name, len(dataset), bool(j))
        size = SIZES[2] if j else SIZES[0] + SIZES[1]
        if len(pool) < size:
            raise ValueError(f"Only {len(pool)} unused rows for {name} split {j}, expected {size}.")
        draws = [permute(pool, seed)[:size] for seed in SPLIT_SEEDS]
        seen = sorted(set().union(*draws))
        combined = model.images(dataset, seen)
        for seed, draw in enumerate(draws):
            chunks = (draw,) if j else (draw[:SIZES[0]], draw[SIZES[0]:])
            names = ("test",) if j else ("train", "cal")
            for split, indices in zip(names, chunks, strict=True):
                lookup = np.searchsorted(seen, indices)
                arrays[f"{split}_{seed}_image"] = combined.image[lookup]
                arrays[f"{split}_{seed}_label"] = combined.labels[lookup]
                arrays[f"{split}_{seed}_indices"] = np.asarray(indices)
    temp = destination.with_suffix(".tmp")
    with temp.open("wb") as handle:
        np.savez_compressed(handle, **arrays)
    temp.replace(destination)


def load_domain(path):
    with np.load(path, allow_pickle=False) as data:
        vocab = Vocabulary(path.stem, tuple(data["classes"].tolist()), data["text"])
        records = {split: [Features(data[f"{split}_{seed}_image"], data[f"{split}_{seed}_label"])
                           for seed in range(3)] for split in ("train", "cal", "test")}
    return vocab, records


def scores(features, vocab, state, candidate):
    return tuple(logits(features.image, vocab.text_features,
                        candidate.vision if v else state.vision, candidate.text if t else state.text,
                        SETTINGS.scale) for v, t in (POINTS[key] for key in CORNERS))


def decisions(old, new, source, target, before, after, protected):
    old_logits = scores(old, source, before, after)
    new_logits = scores(new, target, before, after)
    old_reference = old_logits[0].argmax(axis=1) == old.labels
    new_reference = new_logits[0].argmax(axis=1) == new.labels
    old_correct = int(old_reference.sum())

    def measure(old_scores, new_scores):
        old_after = old_scores.argmax(axis=1) == old.labels
        new_after = new_scores.argmax(axis=1) == new.labels
        lost = int((old_reference & ~old_after).sum())
        regained = int((~old_reference & old_after).sum())
        return {"old_loss": 100 * (lost - regained) / len(old.labels),
                "new_gain": 100 * (int(new_after.sum()) - int(new_reference.sum())) / len(new.labels),
                "flips": 100 * lost / old_correct if old_correct else 0.,
                "old_correct_before": old_correct, "old_n": len(old.labels), "new_n": len(new.labels),
                "old_correct_after": int(old_after.sum()), "new_correct_before": int(new_reference.sum()),
                "new_correct_after": int(new_after.sum()), "old_lost": lost}

    def blend(corners, point):
        return sum((c * value for c, value in zip(weights(point), corners, strict=True)))

    out = {key: measure(blend(old_logits, point), blend(new_logits, point)) for key, point in POINTS.items()}
    out["protected-retraining"] = measure(
        logits(old.image, source.text_features, protected.vision, protected.text, SETTINGS.scale),
        logits(new.image, target.text_features, protected.vision, protected.text, SETTINGS.scale))
    return out


def build(output, train_device):
    domains = {name: load_domain(output / f"{name}.npz") for name in DOMAINS}
    for seed in range(3):
        for o, (old, old_sets) in domains.items():
            pending = [n for n in DOMAINS if n != o and not (output / f"case-{seed}-{o}-{n}.json").exists()]
            if not pending:
                continue
            current, _ = train(Adapter.identity(512), old, old_sets["train"][seed], method="unrestricted",
                               settings=SETTINGS, seed=seed, device=train_device)
            for n in pending:
                new, new_sets = domains[n]
                updated, _ = train(current, new, new_sets["train"][seed], method="unrestricted",
                                   settings=SETTINGS, seed=seed, device=train_device)
                protected, _ = train(current, new, new_sets["train"][seed], method="protected", old_tasks=(old,),
                                     settings=SETTINGS, seed=seed, device=train_device)
                results = {split: decisions(old_sets[split][seed], new_sets[split][seed], old, new,
                                            current, updated, protected) for split in ("cal", "test")}
                write(output / f"case-{seed}-{o}-{n}.json",
                      {"id": f"{seed}-{o}-{n}", "O": o, "N": n, "seed": seed, **results})
        print(f"Completed decision records for seed {seed}", flush=True)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda", "mps"), default="cpu")
    parser.add_argument("--train-device", choices=("cpu", "cuda", "mps"), default="cpu")
    args = parser.parse_args()
    torch.set_num_threads(4)
    args.output.mkdir(parents=True, exist_ok=True)
    manifest = args.output / "manifest.json"
    spec = {"data": str(args.data.resolve()), "output": str(args.output.resolve()),
            "weights": WEIGHTS_SHA256, "feature_device": args.device, "train_device": args.train_device,
            "protocol_seeds": SPLIT_SEEDS, "torch": str(torch.__version__)}
    spec = json.loads(json.dumps(spec))
    if manifest.exists() and json.loads(manifest.read_text()) != spec:
        raise ValueError("Use a new output folder for a different benchmark configuration.")
    write(manifest, spec)
    missing = [name for name in DOMAINS if not (args.output / f"{name}.npz").exists()]
    if missing:
        model = Backbone(args.weights, args.device)
        specs = all_domains(args.data, model.preprocess)
        for name in missing:
            cache_dataset(name, specs[name], model, args.output / f"{name}.npz")
            print(f"Encoded {name}", flush=True)
    build(args.output, args.train_device)


if __name__ == "__main__":
    main()
