"""Train and compare CLIP updates on labeled research benchmark images."""
import argparse
from dataclasses import dataclass
from hashlib import file_digest
import json
import os
from pathlib import Path
import random
import re
from collections import defaultdict

import open_clip
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, Subset
from torchvision.datasets import EuroSAT, ImageFolder, OxfordIIITPet

from decision import compare, meets_limits, select
from src.finetune import prompt_features, seed_everything, tokenize_classes, train_model

ROOT = Path(__file__).resolve().parent
PROTOCOL = json.loads((ROOT / "protocol.json").read_text())
BLENDS = (0.0, 0.5, 1.0)
MODEL = "ViT-B-32"
CHECKPOINTS = ("theta_pets.pt", "theta_pets_eurosat.pt", "theta_pets_eurosat_textfrozen.pt")


@dataclass
class Domain:
    name: str
    classes: list[str]
    datasets: dict
    image_paths: dict


def balanced_indices(indices, targets, limit, seed):
    if limit is None or limit >= len(indices):
        return list(indices)
    groups = defaultdict(list)
    for index in indices:
        groups[targets[index]].append(index)
    rng = random.Random(seed)
    for group in groups.values():
        rng.shuffle(group)
    ordered = []
    while len(ordered) < limit:
        available = [group for group in groups.values() if group]
        rng.shuffle(available)
        ordered.extend(group.pop() for group in available)
    return ordered[:limit]


def make_domain(name, classes, split_data, args):
    datasets, image_paths = {}, {}
    for split, (dataset, indices, paths, targets) in split_data.items():
        limit = args.train_images if split == "train" else args.eval_images
        selected = balanced_indices(indices, targets, limit, args.seed)
        datasets[split] = Subset(dataset, selected)
        image_paths[split] = [str(Path(paths[i]).resolve()) for i in selected]
    for first, second in (("train", "validation"), ("train", "test"), ("validation", "test")):
        if set(image_paths[first]) & set(image_paths[second]):
            raise ValueError(f"{name}: {first} and {second} share images.")
    return Domain(name, classes, datasets, image_paths)


def indices_for(name, split):
    return [int(image_id.rsplit("_", 1)[1]) for image_id in PROTOCOL["manifests"][split][name]["ids"]]


def archive_domains(args, preprocess):
    root = str(args.data)
    pets_train = OxfordIIITPet(root, split="trainval", download=False, transform=preprocess)
    pets_test = OxfordIIITPet(root, split="test", download=False, transform=preprocess)
    satellite = EuroSAT(root, download=False, transform=preprocess)
    specs = (
        ("OxfordIIITPet", "Oxford-IIIT Pet", pets_train, pets_test, pets_train._images, pets_test._images,
         pets_train._labels, pets_test._labels),
        ("EuroSAT", "EuroSAT RGB", satellite, satellite, [file for file, _ in satellite.samples],
         [file for file, _ in satellite.samples], satellite.targets, satellite.targets),
    )
    domains = []
    for key, label, train, test, train_paths, test_paths, train_labels, test_labels in specs:
        train_ids, test_ids = indices_for(key, "train"), indices_for(key, "test")
        reserved = set(train_ids + (test_ids if train is test else []))
        val_ids = [i for i in range(len(train)) if i not in reserved]
        val_ids = balanced_indices(val_ids, train_labels, 400, 2026)
        classes = PROTOCOL["manifests"]["train"][key]["classes"]
        observed = [re.sub(r"[^a-z]", "", name.lower()) for name in train.classes]
        expected = [re.sub(r"[^a-z]", "", name.lower()) for name in classes]
        if observed != expected:
            raise ValueError(f"Class order mismatch for {label}.")
        domains.append(make_domain(label, classes, {
            "train": (train, train_ids, train_paths, train_labels),
            "validation": (train, val_ids, train_paths, train_labels),
            "test": (test, test_ids, test_paths, test_labels),
        }, args))
    return domains


def office_domains(args, preprocess):
    domains, class_order = [], None
    for domain in ("Product", "Real World"):
        folder = args.data / "OfficeHomeDataset_10072016" / domain
        dataset = ImageFolder(folder, transform=preprocess)
        if class_order is not None and class_order != dataset.classes:
            raise ValueError("Office-Home domains must contain the same categories.")
        class_order = dataset.classes
        classes = [re.sub(r"(?<=[a-z])(?=[A-Z])", " ", name).replace("_", " ").lower()
                   for name in class_order]
        paths = [file for file, _ in dataset.samples]
        groups = defaultdict(list)
        for i, target in enumerate(dataset.targets):
            groups[target].append(i)
        splits = {"train": [], "validation": [], "test": []}
        rng = random.Random(args.seed)
        for indices in groups.values():
            rng.shuffle(indices)
            fifth = max(1, len(indices) // 5)
            splits["validation"].extend(indices[:fifth])
            splits["test"].extend(indices[fifth:2 * fifth])
            splits["train"].extend(indices[2 * fifth:])
        domains.append(make_domain(f"Office-Home {domain}", classes, {
            split: (dataset, indices, paths, dataset.targets) for split, indices in splits.items()
        }, args))
    return domains


def model_setup(args):
    model, _, preprocess = open_clip.create_model_and_transforms(
        MODEL, pretrained=None if args.weights or args.checkpoints else "openai", force_quick_gelu=True,
        cache_dir=str(ROOT / "weights"),
    )
    if args.weights and args.weights.suffix == ".safetensors":
        from safetensors.torch import load_file
        model.load_state_dict(load_file(str(args.weights)), strict=True)
    elif args.weights:
        load_into(model, args.weights)
    with torch.no_grad():
        model.logit_scale.fill_(torch.tensor(100.0).log().item())
    return model, preprocess, open_clip.get_tokenizer(MODEL)


def load_state(path):
    state = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    for key in ("state_dict", "model"):
        if key in state and isinstance(state[key], dict):
            state = state[key]
            break
    return {name.removeprefix("module."): tensor for name, tensor in state.items()}


def load_into(model, path):
    model.load_state_dict(load_state(path), strict=True)


def fingerprint(path):
    with Path(path).open("rb") as source:
        return file_digest(source, "sha256").hexdigest()


def export_checkpoint(result, candidate, destination):
    paths = result["checkpoint_paths"]
    needed = [0, 2] if candidate["id"] == "text-frozen" else [0, 1]
    for i in needed:
        if fingerprint(paths[i]) != result["checkpoint_sha256"][i]:
            raise ValueError("A source checkpoint changed after evaluation.")
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(".tmp")
    if candidate["id"] == "text-frozen":
        import shutil
        shutil.copyfile(paths[2], temporary)
    else:
        old, new = load_state(paths[0]), load_state(paths[1])
        model = open_clip.create_model(MODEL, force_quick_gelu=True)
        model.load_state_dict(old, strict=True)
        apply_encoder(model, old, new, candidate["vision"], vision=True)
        apply_encoder(model, old, new, candidate["text"], vision=False)
        torch.save(model.state_dict(), temporary)
    temporary.replace(destination)


def atomic_json(path, data):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, allow_nan=False))
    temporary.replace(path)


def loader(domain, split, args):
    return DataLoader(domain.datasets[split], batch_size=args.batch_size, shuffle=False, num_workers=0)


def prepare_checkpoints(args, domains, model, tokenizer):
    if args.checkpoints:
        if args.benchmark != "pets-eurosat":
            raise ValueError("The Phase I checkpoint bundle is specific to Pets → EuroSAT.")
        if args.train_images is not None:
            raise ValueError("Omit --train-images when loading already trained Phase I checkpoints.")
        paths = [args.checkpoints / name for name in CHECKPOINTS]
        missing = [str(path) for path in paths if not path.is_file()]
        if missing:
            raise FileNotFoundError("Missing checkpoints: " + ", ".join(missing))
        return paths, "Supplied Phase I checkpoints"

    checkpoint_dir = args.output / "checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    paths = [checkpoint_dir / name for name in ("current.pt", "updated.pt", "text_frozen.pt")]
    cfg = {
        "data": {"seed": args.seed},
        "finetune": {"lr": 1e-5, "weight_decay": 0.1, "epochs": 1},
    }
    def train_ids(domain):
        return [str(Path(path).relative_to(args.data.resolve()))
                for path in domain.image_paths["train"]]
    protocol = {"benchmark": args.benchmark, "device": args.device, "batch_size": args.batch_size,
                "cfg": cfg, "prompts": args.prompts,
                "weights": fingerprint(args.weights) if args.weights else "OpenCLIP openai",
                "train_images": [train_ids(domain) for domain in domains]}
    record = checkpoint_dir / "training.json"
    if record.exists() and json.loads(record.read_text()) != protocol:
        raise ValueError("Existing checkpoints use another training recipe. Choose a fresh --output.")
    if not record.exists():
        if any(path.exists() for path in paths):
            raise ValueError("Existing checkpoints lack a training record. Choose a fresh --output.")
        atomic_json(record, protocol)
    for i, (path, domain, frozen) in enumerate(zip(paths, [domains[0], domains[1], domains[1]],
                                                   [False, False, True], strict=True)):
        if path.is_file():
            continue
        if i:
            load_into(model, paths[0])
        print(f"Training {path.stem} on {domain.name} ({len(domain.datasets['train'])} images)", flush=True)
        metrics = train_model(
            model, loader(domain, "train", args), tokenizer, domain.classes, args.prompts,
            cfg, args.device, text_frozen=frozen,
        )
        temporary = path.with_suffix(".tmp")
        torch.save(model.state_dict(), temporary)
        temporary.replace(path)
        atomic_json(path.with_suffix(".json"), metrics)
    return paths, f"Local retraining · {args.device} · " + " / ".join(
        str(len(domain.datasets["train"])) for domain in domains) + " training images"


def apply_encoder(model, old, new, amount, vision):
    parameters = dict(model.named_parameters())
    with torch.no_grad():
        for name, tensor in model.state_dict().items():
            if name.startswith("visual.") != vision:
                continue
            value = old[name]
            if name in parameters and name not in {"logit_scale", "logit_bias"}:
                value = new[name] if amount == 1 else value.lerp(new[name], amount) if amount else value
            tensor.copy_(value)


@torch.inference_mode()
def evaluate_states(args, domains, model, tokenizer, paths):
    old, updated, frozen = (load_state(path) for path in paths)
    for state in (old, updated, frozen):
        if state.keys() != old.keys() or not torch.equal(state["logit_scale"], old["logit_scale"]):
            raise ValueError("Checkpoints must have matching parameters and identical logit scale.")
    for name in old:
        if not name.startswith("visual.") and not torch.equal(old[name], frozen[name]):
            raise ValueError(f"Text-frozen checkpoint changed {name}.")
    model.load_state_dict(old, strict=True)
    model.eval()
    data = {(split, i): {"domain": domain.name, "classes": domain.classes,
                        "paths": domain.image_paths[split],
                        "labels": None}
            for split in ("validation", "test") for i, domain in enumerate(domains)}
    text = {}
    for amount in BLENDS:
        apply_encoder(model, old, updated, amount, vision=False)
        for i, domain in enumerate(domains):
            tokens = tokenize_classes(tokenizer, domain.classes, args.prompts, args.device)
            text[amount, i] = prompt_features(model, tokens, len(domain.classes), len(args.prompts))
    candidates = [{"id": f"{v:g}/{t:g}", "vision": v, "text": t,
                   "kind": "shared" if v == t else "separate", "predictions": {}}
                  for v in BLENDS for t in BLENDS]
    control = {"id": "text-frozen", "kind": "text-frozen", "predictions": {}}
    for v, state in [(v, updated) for v in BLENDS] + [(1.0, frozen)]:
        options = [c for c in candidates if c["vision"] == v] if state is updated else [control]
        apply_encoder(model, old, state, v, vision=True)
        print(f"Evaluating {'text-frozen' if state is frozen else f'vision blend {v:g}'}", flush=True)
        for (split, i), item in data.items():
            features = []
            labels_seen = []
            for images, labels in loader(domains[i], split, args):
                features.append(F.normalize(model.encode_image(images.to(args.device)).float(), dim=-1))
                labels_seen.extend(labels.tolist())
            if item["labels"] is None:
                item["labels"] = labels_seen
            elif labels_seen != item["labels"]:
                raise ValueError("Image ordering changed between candidates.")
            vectors = torch.cat(features)
            for candidate in options:
                prototypes = text[candidate.get("text", 0.0), i]
                predictions = (vectors @ prototypes.T).argmax(dim=1).cpu().tolist()
                candidate["predictions"].setdefault(split, {})[str(i)] = predictions
    return {
        "datasets": {split: [data[split, i] for i in range(len(domains))]
                     for split in ("validation", "test")},
        "candidates": candidates + [control],
    }


def print_comparison(result):
    limits = 1.0, 5.0, 5.0
    candidates = {candidate["id"]: candidate for candidate in result["candidates"]}
    validation = [compare(result, candidate, "validation") for candidate in candidates.values()]
    allowed = {
        "All candidates": set(candidates),
        "Shared blend only": {key for key, item in candidates.items() if item["kind"] == "shared"},
    }
    print("\nDefault limits: 1 pp old drop, 5 pp new gain, 5% broken predictions")
    for label, ids in allowed.items():
        chosen = select(validation, ids, limits)
        if chosen is None:
            print(f"{label}: keep current (no candidate met the validation limits)")
            continue
        test = compare(result, candidates[chosen["id"]], "test")
        verdict = "passes held-out limits" if meets_limits(test, *limits) else "fails held-out limits"
        print(f"{label}: {test['id']} {verdict}. Old accuracy {test['old_accuracy']:.2f}%, "
              f"new accuracy {test['new_accuracy']:.2f}%, "
              f"broken {len(test['flips'])}/{test['old_correct_before']}.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", choices=("pets-eurosat", "office-home"), default="pets-eurosat")
    parser.add_argument("--data", type=Path, default=ROOT / "data")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--checkpoints", type=Path)
    parser.add_argument("--weights", type=Path, help="Optional local OpenAI ViT-B/32 base weights")
    parser.add_argument("--device", choices=("auto", "cpu", "mps", "cuda"), default="auto")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--train-images", type=int)
    parser.add_argument("--eval-images", type=int)
    parser.add_argument("--prompt-count", type=int, default=len(PROTOCOL["prompts"]),
                        help="Number of recorded prompt templates to use, in their original order")
    args = parser.parse_args()
    if min(args.batch_size, args.train_images or 1, args.eval_images or 1) < 1 or 0 in (
            args.train_images, args.eval_images):
        parser.error("Batch size and image limits must be positive.")
    if not 1 <= args.prompt_count <= len(PROTOCOL["prompts"]):
        parser.error(f"Prompt count must be between 1 and {len(PROTOCOL['prompts'])}.")
    args.prompts = PROTOCOL["prompts"][:args.prompt_count]
    if args.device == "auto":
        args.device = ("cuda" if torch.cuda.is_available() else "mps"
                       if torch.backends.mps.is_available() else "cpu")
    if args.device == "cpu":
        torch.set_num_threads(min(6, os.cpu_count() or 1))
    args.output.mkdir(parents=True, exist_ok=True)
    seed_everything(args.seed)
    model, preprocess, tokenizer = model_setup(args)
    domains = (archive_domains if args.benchmark == "pets-eurosat" else office_domains)(args, preprocess)
    model = model.to(args.device)
    paths, source = prepare_checkpoints(args, domains, model, tokenizer)
    result = evaluate_states(args, domains, model, tokenizer, paths)
    result.update(benchmark=args.benchmark, provenance=source, device=args.device, seed=args.seed,
                  prompts=args.prompts,
                  checkpoint_paths=[str(path.resolve()) for path in paths],
                  checkpoint_sha256=[fingerprint(path) for path in paths])
    atomic_json(args.output / "predictions.json", result)
    print(f"Saved {args.output / 'predictions.json'}", flush=True)
    print_comparison(result)


if __name__ == "__main__":
    main()
