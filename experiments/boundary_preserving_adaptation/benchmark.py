"""Run 36 paired benchmarks on real frozen CLIP embeddings."""
from argparse import ArgumentParser
from collections import defaultdict
from hashlib import file_digest
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
import torch

from clip_retention.backbone import Backbone, WEIGHTS_SHA256
from clip_retention.core import Adapter, Features, METHODS, Settings, Vocabulary, train
from clip_retention.evaluation import accuracy, audit
from experiments.encoder_release_gate.grid import ArrayImages, CIFAR_CLASSES, ParquetImages
from experiments.encoder_reserve_large.grid import FER, EMOTIONS
from experiments.encoder_reserve_next.grid import EMNISTLetters, LETTERS
from experiments.encoder_signal_next.grid import permute, write
from experiments.encoder_signal_next.statistics import expect_grid, subsets, vertex_draws

DOMAINS = ("CIFAR100", "EMNISTLetters", "FER2013", "OrganCMNIST")
ORGAN_LABELS = ("bladder", "left femur", "right femur", "heart", "left kidney", "right kidney",
                "liver", "left lung", "right lung", "pancreas", "spleen")
PREVIOUS_RESERVE = {"CIFAR100": 768, "EMNISTLetters": 256, "FER2013": 768}
SETTINGS = Settings()


def dataset_specs(root, preprocess, *, include_organ=True):
    cifar = [ParquetImages(root / f"cifar100-{split}.parquet", "img", "fine_label", preprocess)
             for split in ("train", "test")]
    letters = [EMNISTLetters(root, split, preprocess) for split in ("train", "test")]
    frame = pd.read_csv(root / "fer.csv", skipinitialspace=True)
    fer = [FER(frame[frame.Usage.isin(splits)], preprocess)
           for splits in (("Training",), ("PublicTest", "PrivateTest"))]
    specs = (
        (cifar, tuple(c.replace("_", " ") for c in CIFAR_CLASSES), (50000, 10000)),
        (letters, LETTERS, (124800, 20800)),
        (fer, EMOTIONS, (28709, 7178)),
    )
    if include_organ:
        with (root / "organcmnist.npz").open("rb") as handle:
            if file_digest(handle, "md5").hexdigest() != "b9ceb9546e10131b32923c5bbeaea2b1":
                raise ValueError("The OrganCMNIST archive failed the official checksum.")
        with np.load(root / "organcmnist.npz", allow_pickle=False) as archive:
            organ = [ArrayImages(archive, split, preprocess) for split in ("train", "test")]
        specs += ((organ, tuple(f"coronal CT image of the {name}" for name in ORGAN_LABELS), (12975, 8216)),)
    names = DOMAINS[:len(specs)]
    for domain, (parts, _, counts) in zip(names, specs, strict=True):
        if tuple(map(len, parts)) != counts:
            raise ValueError(f"Unexpected official split size for {domain}.")
    return dict(zip(names, specs, strict=True))


def eligible(name, n, split):
    rows = list(range(n))
    if name not in PREVIOUS_RESERVE:
        return rows
    size = 384 if split else 256 + PREVIOUS_RESERVE[name]
    seen = set().union(*(permute(rows, seed)[:size] for seed in range(3)))
    rows = [row for row in rows if row not in seen]
    if name == "FER2013":
        size = 384 if split else 1024
        seen = set().union(*(permute(rows, seed)[:size] for seed in (411, 412, 413)))
        rows = [row for row in rows if row not in seen]
    return rows


def extract(inputs, weights, output, device, *, include_organ=True):
    backbone = Backbone(weights, device)
    data = dataset_specs(inputs, backbone.preprocess, include_organ=include_organ)
    for name, (parts, classes, _) in data.items():
        path = output / f"{name}.npz"
        if path.exists():
            continue
        vocab = backbone.vocabulary(name, classes)
        arrays = {"classes": np.asarray(vocab.classes), "text": vocab.text_features}
        for split, dataset in enumerate(parts):
            pool = eligible(name, len(dataset), split)
            samples = [permute(pool, seed)[:384] for seed in (921, 922, 923)]
            union = sorted(set().union(*samples))
            combined = backbone.images(dataset, union)
            for seed, indices in enumerate(samples):
                idx = np.searchsorted(union, indices)
                for key, values in (("image", combined.image[idx]), ("label", combined.labels[idx]),
                                    ("indices", np.asarray(indices))):
                    arrays[f"{split}_{seed}_{key}"] = values
        temp = path.with_suffix(".tmp")
        with temp.open("wb") as handle:
            np.savez_compressed(handle, **arrays)
        temp.replace(path)
        print(f"Extracted {name}", flush=True)


def load(output):
    datasets = {}
    for name in DOMAINS:
        with np.load(output / f"{name}.npz", allow_pickle=False) as stored:
            vocab = Vocabulary(name, tuple(stored["classes"].tolist()), stored["text"])
            parts = [[Features(stored[f"{split}_{seed}_image"], stored[f"{split}_{seed}_label"])
                      for seed in range(3)] for split in range(2)]
            datasets[name] = (vocab, *parts)
    return datasets


def fit_grid(output, device):
    datasets = load(output)
    for seed in range(3):
        for old, (vocab, old_train, old_test) in datasets.items():
            pending = [new for new in DOMAINS if new != old and
                       not (output / f"pair-{seed}-{old}-{new}.json").exists()]
            if not pending:
                continue
            base = Adapter.identity(vocab.text_features.shape[1])
            current, _ = train(base, vocab, old_train[seed], method="unrestricted", seed=seed, device=device)
            for new in pending:
                target, new_train, new_test = datasets[new]
                methods = {}
                for method in ("no-update", *METHODS):
                    start = time.perf_counter()
                    trained, preview = current, {}
                    if method != "no-update":
                        trained, preview = train(current, target, new_train[seed], method=method,
                                                 seed=seed, old_tasks=(vocab,), anchors=(old_train[seed],),
                                                 device=device)
                    methods[method] = {
                        "target_accuracy": accuracy(new_test[seed], target, trained),
                        "source_audit": audit(old_test[seed], vocab, current, trained),
                        "preview": preview, "seconds": time.perf_counter() - start,
                    }
                write(output / f"pair-{seed}-{old}-{new}.json", {"O": old, "N": new, "seed": seed, "methods": methods})
                print(f"Scored seed {seed} {old} to {new}", flush=True)


def analyse(output):
    rows = []
    for path in sorted(output.glob("pair-*.json")):
        pair = json.loads(path.read_text())
        row = {key: pair[key] for key in ("O", "N", "seed")}
        for name, method in pair["methods"].items():
            report = method["source_audit"]
            row.update({f"{name}_{field}": value for field, value in {
                "new_accuracy": method["target_accuracy"], "old_accuracy": report["accuracies"]["ff"],
                "old_loss": report["old_loss_pp"], "old_changed": report["changed_predictions"]["ff"],
                "worst_hybrid_changed": max(report["changed_predictions"].values()),
                "logit_drift": report["max_centered_logit_change"], "vision": report["vision_pp"],
                "text": report["text_pp"], "signed": report["signed_pp"], "seconds": method["seconds"],
            }.items()})
        row.update(pair["methods"]["protected"]["preview"])
        rows.append(row)
    frame = pd.DataFrame(rows)
    expect_grid(frame, DOMAINS)
    gain = frame["protected_new_accuracy"] - frame["no-update_new_accuracy"]
    active = frame["protected_new_accuracy"] - frame["unrestricted_new_accuracy"]
    low_gain, low_active = np.quantile(vertex_draws(frame, np.column_stack((gain, active)), DOMAINS), .05, axis=0)
    checks = {"all_old_hybrids_unchanged": int(frame.protected_worst_hybrid_changed.max()) == 0,
              "centered_logits_preserved": bool(frame.protected_logit_drift.max() < 1e-8),
              "new_gain": bool(gain.mean() > 5 and low_gain > 0),
              "new_noninferiority": bool(low_active > -4)}
    summaries = defaultdict(dict)
    for group, part in subsets(frame, DOMAINS):
        for name in ("no-update", *METHODS):
            summary = {field: float(part[f"{name}_{field}"].mean()) for field in
                       ("new_accuracy", "old_accuracy", "old_loss", "vision", "text", "signed", "seconds")}
            summary["old_changed"] = int(part[f"{name}_old_changed"].sum())
            summary["max_logit_drift"] = float(part[f"{name}_logit_drift"].max())
            summary["max_hybrid_changed"] = int(part[f"{name}_worst_hybrid_changed"].max())
            summaries[group][name] = summary
    report = {"decision": {"qualified": all(checks.values()), "checks": checks,
                           "mean_new_gain_pp": float(gain.mean()), "new_gain_grouped_fifth_pp": float(low_gain),
                           "mean_vs_unrestricted_pp": float(active.mean()),
                           "vs_unrestricted_grouped_fifth_pp": float(low_active)},
              "metrics": dict(summaries), "rows": frame.to_dict(orient="records")}
    write(output / "analysis.json", report)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "mps", "cuda"), default="cpu")
    parser.add_argument("--train-device", choices=("cpu", "mps", "cuda"), default="cpu")
    args = parser.parse_args()
    torch.set_num_threads(4)
    args.output.mkdir(parents=True, exist_ok=True)
    manifest = args.output / "manifest.json"
    spec = {"data": str(args.data.resolve()), "weights": WEIGHTS_SHA256, "device": args.device,
            "train_device": args.train_device, "torch": str(torch.__version__), "settings": vars(SETTINGS)}
    if manifest.exists() and json.loads(manifest.read_text()) != spec:
        raise ValueError("Use a new output directory for a changed benchmark configuration.")
    write(manifest, spec)
    extract(args.data, args.weights, args.output, args.device)
    fit_grid(args.output, args.train_device)
    analyse(args.output)


if __name__ == "__main__":
    main()
