"""Run the preregistered four-domain CLIP grid without consuming old test data as inputs."""
from argparse import ArgumentParser
from dataclasses import dataclass
from hashlib import file_digest
from io import BytesIO
import json
from pathlib import Path
import time

import numpy as np
import open_clip
from PIL import Image
import pyarrow.parquet as parquet
from safetensors.torch import load_file
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, Subset
from torchvision.datasets import ImageFolder, KMNIST, USPS

from experiments.encoder_specific_signal_methods.run import drift, initial_inputs, relative_difference, swap
from src.common import extract_image_features
from src.finetune import configure_trainable, prompt_features, seed_everything

DOMAINS = ("CIFAR10", "KMNIST", "USPS", "UCMerced")
TEMPLATE = "a photo of a {}."
KANA = tuple(f"hiragana character {letter}" for letter in "おきすつなはまやれを")
LAND = dict(zip(
    ("agricultural airplane baseballdiamond beach buildings chaparral denseresidential forest freeway golfcourse "
     "harbor intersection mediumresidential mobilehomepark overpass parkinglot river runway sparseresidential "
     "storagetanks tenniscourt").split(),
    ("agricultural fields", "airplane", "baseball diamond", "beach", "buildings", "chaparral",
     "dense residential neighborhood", "forest", "freeway", "golf course", "harbor", "intersection",
     "medium-density residential neighborhood", "mobile home park", "overpass", "parking lot",
     "river", "runway", "sparse residential neighborhood", "storage tanks", "tennis court"), strict=True,
))


@dataclass
class Domain:
    name: str
    train: object
    test: object
    fit_pool: list
    test_pool: list
    classes: tuple
    tokens: torch.Tensor

    def indices(self, seed, reserve_size=64):
        train = permute(self.fit_pool, seed)
        test = permute(self.test_pool, seed)
        stop = 256 + reserve_size
        if len(train) < stop:
            raise ValueError(f"{self.name} has insufficient training images.")
        return {"train": train[:256], "reserve": train[256:stop], "test": test[:384]}


def permute(indices, seed):
    return [indices[i] for i in torch.randperm(len(indices), generator=torch.Generator().manual_seed(seed))]


class CIFAR10:
    classes = tuple("airplane automobile bird cat deer dog frog horse ship truck".split())

    def __init__(self, root, train, transform, download=False):
        split = "train" if train else "test"
        rows = parquet.read_table(root / f"cifar-{split}.parquet", columns=["img", "label"])
        self.images = rows["img"]
        self.labels = rows["label"].to_numpy()
        self.transform = transform
        if len(self.labels) != (50000 if train else 10000):
            raise ValueError(f"Expected the complete CIFAR-10 {split} split.")

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        with Image.open(BytesIO(self.images[index].as_py()["bytes"])) as image:
            return self.transform(image.convert("RGB")), int(self.labels[index])


def build_data(root, preprocess, tokenizer, device):
    datasets = {}
    for constructor in (CIFAR10, KMNIST, USPS):
        train = constructor(root, train=True, transform=preprocess, download=False)
        test = constructor(root, train=False, transform=preprocess, download=False)
        name = constructor.__name__
        names = {"CIFAR10": tuple(getattr(train, "classes", ())), "KMNIST": KANA,
                 "USPS": tuple(f"handwritten digit {digit}" for digit in range(10))}[name]
        tokens = tokenizer([TEMPLATE.format(label) for label in names]).to(device)
        datasets[name] = Domain(name, train, test, list(range(len(train))), list(range(len(test))), names, tokens)
    land = ImageFolder(root / "UCMerced_LandUse" / "Images", transform=preprocess)
    if len(land) != 2100 or set(land.classes) != set(LAND):
        raise ValueError("Expected the full 21-class UCMerced archive.")
    fit, test = [], []
    for label in range(len(land.classes)):
        indices = permute([i for i, target in enumerate(land.targets) if target == label], 721)
        fit.extend(indices[:80])
        test.extend(indices[80:])
    names = tuple(LAND[item] for item in land.classes)
    tokens = tokenizer([TEMPLATE.format(label) for label in names]).to(device)
    datasets["UCMerced"] = Domain("UCMerced", land, land, fit, test, names, tokens)
    return datasets


def data_loader(dataset, indices):
    return DataLoader(Subset(dataset, indices), batch_size=64, shuffle=False)


@torch.no_grad()
def pack(model, domain, dataset, indices, device):
    image, labels = extract_image_features(model, data_loader(dataset, indices), device)
    text = prompt_features(model, domain.tokens, len(domain.classes), 1).cpu().numpy()
    return image, text, labels


def batch_loss(model, batch, domain, device):
    images, labels = batch
    image = F.normalize(model.encode_image(images.to(device)).float(), dim=-1)
    text = prompt_features(model, domain.tokens, len(domain.classes), 1)
    return F.cross_entropy(100 * (image @ text.T), labels.to(device))


@torch.no_grad()
def spot_response(model, batch, domain, device):
    model.eval()
    initial = float(batch_loss(model, batch, domain, device))
    responses = []
    for vision in (True, False):
        params = [p for name, p in model.named_parameters()
                  if p.grad is not None and name.startswith("visual.") == vision]
        gradient = torch.linalg.vector_norm(torch.stack([p.grad.norm() for p in params])).item()
        if not gradient:
            responses.append(0.0)
            continue
        magnitude = torch.linalg.vector_norm(torch.stack([p.norm() for p in params])).item()
        originals = [p.detach().cpu().clone() for p in params]
        try:
            for p in params:
                p.add_(p.grad, alpha=-.001 * magnitude / gradient)
            responses.append(float(batch_loss(model, batch, domain, device)) - initial)
        finally:
            for p, original in zip(params, originals, strict=True):
                p.copy_(original)
    model.train()
    return responses


def adapt(model, domain, indices, device, lr, before_first=None, after_first=None):
    configure_trainable(model, False)
    model.train()
    model.visual.set_grad_checkpointing(True)
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),
                                 lr=lr, weight_decay=.1)
    for step, batch in enumerate(data_loader(domain.train, indices)):
        optimizer.zero_grad(set_to_none=True)
        loss = batch_loss(model, batch, domain, device)
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Nonfinite loss in {domain.name} at update {step + 1}.")
        loss.backward()
        if not step and before_first:
            before_first()
        optimizer.step()
        if not step and after_first:
            model.eval()
            after_first()
            model.train()
    if step != 3:
        raise ValueError("Each source and full target run must take four updates.")
    model.zero_grad(set_to_none=True)
    model.visual.set_grad_checkpointing(False)
    model.eval()


def write(path, payload):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def run_seed(model, initial, domains, seed, device, out, reserve_size=64):
    seed_everything(seed)
    indices = {name: domain.indices(seed, reserve_size) for name, domain in domains.items()}
    pretrained = {name: pack(model, domain, domain.train, indices[name]["train"], device)
                  for name, domain in domains.items()}
    np.savez(out / f"geometry-{seed}.npz",
             **{f"{name}_{side}": pretrained[name][index] for name in domains
                for index, side in enumerate(("image", "text"))})
    write(out / f"inputs-{seed}.json",
          [dict(initial_inputs(pretrained, old, new), seed=seed)
           for old in domains.values() for new in domains.values() if old.name != new.name])
    write(out / f"split-{seed}.json", indices)
    for old in domains.values():
        old_indices = indices[old.name]
        pending = [(new, out / f"pair-{seed}-{old.name}-{new.name}.json")
                   for new in domains.values() if new.name != old.name]
        if all(path.is_file() for _, path in pending):
            continue
        model.load_state_dict(initial, strict=True)
        adapt(model, old, old_indices["train"], device, 1e-5)
        source = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
        reserve = pack(model, old, old.train, old_indices["reserve"], device)
        reference = pack(model, old, old.test, old_indices["test"], device)
        first_old = next(iter(data_loader(old.train, old_indices["train"][:64])))
        for new, path in pending:
            if path.is_file():
                continue
            begin = time.perf_counter()
            model.load_state_dict(source, strict=True)
            signal = {}
            pair = f"{old.name}->{new.name}"

            def one_batch():
                v, t = spot_response(model, first_old, old, device)
                signal.update(loss_response=relative_difference(v, t), loss_V=v, loss_L=t)

            def first_update():
                probe_ids = old_indices["reserve"][:64]
                after = pack(model, old, old.train, probe_ids, device)
                probe, _ = swap((reserve[0][:64], reserve[1], reserve[2][:64]), after, probe_ids, pair)
                v, t = probe["M_F_V"], probe["M_F_L"]
                signal.update(margin_probe=relative_difference(v, t), margin_V=v, margin_L=t)

            adapt(model, new, indices[new.name]["train"], device, 3e-5, one_batch, first_update)
            after = pack(model, old, old.train, old_indices["reserve"], device)
            v, t = drift(reserve[0], after[0]), drift(reserve[1], after[1])
            signal.update(drift=relative_difference(v, t) if v is not None and t is not None else None,
                          drift_V=v, drift_L=t)
            if reserve_size > 64:
                diagnostic, _ = swap(reserve, after, old_indices["reserve"], pair)
                signal.update(reserve_delta=diagnostic["F_V"] - diagnostic["F_L"],
                              reserve_V=diagnostic["F_V"], reserve_L=diagnostic["F_L"])
            measured = pack(model, old, old.test, old_indices["test"], device)
            labels, _ = swap(reference, measured, old_indices["test"], pair)
            result = {k: labels[k] for k in ("total", "F_V", "F_L", "A_pp", "A_pf", "A_fp", "A_ff")}
            result.update(signal, O=old.name, N=new.name, seed=seed,
                          test_n=len(old_indices["test"]), seconds=time.perf_counter() - begin)
            write(path, result)
            print(f"Seed {seed} {pair}: wrote {path.name}", flush=True)
        del source
    model.load_state_dict(initial, strict=True)


def main(data_builder=build_data, reserve_size=64, seed_runner=run_seed):
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("mps", "cuda", "cpu"), required=True)
    args = parser.parse_args()
    with args.weights.open("rb") as handle:
        sha = file_digest(handle, "sha256").hexdigest()
    spec = {"base_sha256": sha, "device": args.device, "torch": str(torch.__version__),
            "open_clip": open_clip.__version__, "data": str(args.data.resolve())}
    if reserve_size != 64:
        spec["reserve_size"] = reserve_size
    args.output.mkdir(parents=True, exist_ok=True)
    manifest = args.output / "manifest.json"
    if manifest.exists() and json.loads(manifest.read_text()) != spec:
        raise ValueError("Refusing to resume under a different run environment.")
    if not manifest.exists():
        if any(args.output.iterdir()):
            raise ValueError("Output is nonempty without a manifest.")
        write(manifest, spec)
    seed_everything(0)
    model, _, preprocess = open_clip.create_model_and_transforms("ViT-B-32", force_quick_gelu=True)
    initial = load_file(str(args.weights))
    initial["logit_scale"] = torch.tensor(np.log(100), dtype=torch.float32)
    model.load_state_dict(initial, strict=True)
    model.to(args.device).eval()
    domains = data_builder(args.data, preprocess, open_clip.get_tokenizer("ViT-B-32"), args.device)
    for seed in (0, 1, 2):
        seed_runner(model, initial, domains, seed, args.device, args.output, reserve_size)


if __name__ == "__main__":
    main()
