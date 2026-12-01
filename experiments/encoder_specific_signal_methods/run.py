"""Execute the registered MNIST / Fashion-MNIST feasibility block."""
import argparse
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import open_clip
import torch
from safetensors.torch import load_file
from torch.nn import functional as F
from torch.utils.data import DataLoader, Subset
from torchvision.datasets import FashionMNIST, MNIST

from experiments.early_probe_fp32.probe_fp32 import train_fp32
from src.common import extract_image_features, load_config
from src.finetune import configure_trainable, prompt_features, seed_everything, tokenize_classes
from src.swap_shapley import swap_from_features

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
NAMES = {"MNIST": tuple(f"handwritten digit {i}" for i in range(10)),
         "FashionMNIST": ("t-shirt or top", "trouser", "pullover", "dress", "coat", "sandal",
                          "shirt", "sneaker", "bag", "ankle boot")}


@dataclass
class Domain:
    name: str
    train: object
    test: object
    train_ids: list
    reserve_ids: list
    test_ids: list
    tokens: object
    classes: tuple


def setup_domain(dataset, root, preprocess, tokenizer, prompts, device):
    name = dataset.__name__
    train, test = (dataset(root, train=split, transform=preprocess, download=False)
                   for split in (True, False))
    train_order = torch.randperm(len(train), generator=torch.Generator().manual_seed(0)).tolist()
    test_order = torch.randperm(len(test), generator=torch.Generator().manual_seed(0)).tolist()
    classes = NAMES[name]
    return Domain(name, train, test, train_order[:2000], train_order[2000:2512], test_order[:2000],
                  tokenize_classes(tokenizer, classes, prompts, device), classes)


def loader(dataset, ids, batch=64):
    return DataLoader(Subset(dataset, ids), batch_size=batch, shuffle=False)


def features(model, domain, dataset, indices, prompts, device):
    image, labels = extract_image_features(model, loader(dataset, indices), device)
    with torch.no_grad():
        text = prompt_features(model, domain.tokens, len(domain.classes), len(prompts)).cpu().numpy()
    return image, text, labels


def text_rows(model, tokens):
    with torch.no_grad():
        return torch.cat([F.normalize(model.encode_text(block).float(), dim=-1).cpu()
                          for block in tokens.split(32)]).numpy()


def relative_difference(vision, text):
    denominator = abs(vision) + abs(text)
    return float((vision - text) / denominator) if denominator else None


def drift(x, y):
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    x, y = x - x.mean(0), y - y.mean(0)
    denominator = np.linalg.norm(x.T @ x) * np.linalg.norm(y.T @ y)
    return float(np.clip(1 - np.linalg.norm(x.T @ y) ** 2 / denominator, 0, 1)) if denominator else None


def loss(model, batch, domain, prompts, device, checkpoint=False):
    images, labels = batch
    image = F.normalize(model.encode_image(images.to(device)).float(), dim=-1)
    text = prompt_features(model, domain.tokens, len(domain.classes), len(prompts),
                           checkpoint_text=checkpoint)
    return F.cross_entropy(100 * (image @ text.T), labels.to(device))


def one_batch_response(model, old, new, prompts, device):
    model.eval()
    configure_trainable(model, False)
    model.zero_grad(set_to_none=True)
    new_batch = next(iter(loader(new.train, new.train_ids[:64])))
    old_batch = next(iter(loader(old.train, old.train_ids[:64])))
    loss(model, new_batch, new, prompts, device, checkpoint=True).backward()
    responses = []
    with torch.no_grad():
        starting = float(loss(model, old_batch, old, prompts, device))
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
                responses.append(float(loss(model, old_batch, old, prompts, device)) - starting)
            finally:
                for p, original in zip(params, originals, strict=True):
                    p.copy_(original)
    model.zero_grad(set_to_none=True)
    return responses


def swap(before, after, ids, name):
    ip, tp, yp = before
    iff, tf, yf = after
    if not np.array_equal(yp, yf):
        raise ValueError("Reference and adapted features have different labels.")
    return swap_from_features(ip, iff, tp, tf, yp, name, ids, scale=100, threshold=.9)


def difference_interval(preds):
    # F_V - F_L simplifies to A_pf - A_fp, including paired bootstrap draws.
    correct = []
    for hybrid in ("pf", "fp"):
        rows = preds[preds.hybrid == hybrid]
        correct.append((rows.pred == rows.true).to_numpy(dtype=int))
    differences = 100 * (correct[0] - correct[1])
    rng = np.random.default_rng(0)
    resampled = rng.choice(differences, size=(2000, len(differences)), replace=True).mean(axis=1)
    return np.quantile(resampled, [.025, .975]).tolist()


def initial_inputs(initial, old, new):
    xo, to, _ = initial[old.name]
    x, t, y = initial[new.name]
    cosine = x.astype(np.float64) @ t.astype(np.float64).T
    wrong = np.ones(cosine.shape, dtype=bool)
    wrong[np.arange(len(y)), y] = False
    inter = float(cosine[wrong].mean())
    xd = x.astype(np.float64)
    intra = float((np.square(xd.sum(0)).sum() - np.square(xd).sum()) / (len(xd) * (len(xd) - 1)))
    return {"O": old.name, "N": new.name, "pre_S_inter_B": inter, "pre_S_intra_B": intra,
            "pre_IIMM_B": (inter + intra) / 2,
            "pre_zs_acc_B_train": float((cosine.argmax(1) == y).mean() * 100),
            "pre_CMS": float((xo.mean(0) @ t.mean(0) + x.mean(0) @ to.mean(0)) / 2)}


def write_json(path, value):
    scratch = path.with_suffix(".tmp")
    scratch.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    scratch.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True, help="OpenAI base OpenCLIP safetensors")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "mps", "cuda"), required=True)
    parser.add_argument("--accum", choices=(1, 4), type=int, default=1)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    device = args.device
    seed_everything(0)
    if device == "cpu":
        torch.set_num_threads(6)
    cfg = load_config(str(REPO / "configs/config.yaml"))
    prompts = cfg["prompts"]
    model, _, preprocess = open_clip.create_model_and_transforms("ViT-B-32", force_quick_gelu=True)
    model.load_state_dict(load_file(str(args.weights)), strict=True)
    model.to(device).eval()
    with torch.no_grad():
        model.logit_scale.fill_(np.log(100))
    tokenizer = open_clip.get_tokenizer("ViT-B-32")
    a, b = [setup_domain(dataset, args.data, preprocess, tokenizer, prompts, device)
            for dataset in (MNIST, FashionMNIST)]
    pairs = [(a, b), (b, a)]
    initial = {d.name: features(model, d, d.train, d.train_ids, prompts, device) for d in (a, b)}
    pre = [initial_inputs(initial, old, new) for old, new in pairs]
    write_json(args.output / "initial_features.json", pre)
    np.savez(args.output / "gap_features.npz", i0=initial[a.name][0], t0=initial[a.name][1],
             i1=initial[b.name][0], t1=initial[b.name][1])
    with args.weights.open("rb") as handle:
        base_checksum = hashlib.file_digest(handle, "sha256").hexdigest()
    meta = {"seed": 0, "device": device, "accum": args.accum, "base_sha256": base_checksum,
            "torch": str(torch.__version__), "open_clip": open_clip.__version__, "prompts": prompts,
            "domains": {d.name: {"train": d.train_ids, "reserve": d.reserve_ids, "test": d.test_ids}
                        for d in (a, b)}}
    write_json(args.output / "manifest.json", meta)
    rows = []
    for old, new in pairs:
        print(f"Source training: {old.name}", flush=True)
        model.load_state_dict(load_file(str(args.weights)), strict=True)
        with torch.no_grad():
            model.logit_scale.fill_(np.log(100))
        cfg["finetune"]["lr"] = 1e-5
        source_stats = train_fp32(model, loader(old.train, old.train_ids), tokenizer, old.classes, prompts,
                                  cfg, device, args.accum)
        model.zero_grad(set_to_none=True)
        source = {name: p.detach().cpu().clone() for name, p in model.state_dict().items()}
        probe_before = features(model, old, old.train, old.train_ids[:512], prompts, device)
        vision_loss, text_loss = one_batch_response(model, old, new, prompts, device)
        cfg["finetune"]["lr"] = 3e-5
        print(f"Eight-step probe: {old.name} -> {new.name}", flush=True)
        probe_stats = train_fp32(model, loader(new.train, new.train_ids[:512]), tokenizer, new.classes,
                                 prompts, cfg, device, args.accum)
        probe_after = features(model, old, old.train, old.train_ids[:512], prompts, device)
        pair_name = f"{old.name}->{new.name}"
        probe, _ = swap(probe_before, probe_after, old.train_ids[:512], pair_name)
        model.zero_grad(set_to_none=True)
        model.load_state_dict(source, strict=True)
        old_image, _ = extract_image_features(model, loader(old.train, old.reserve_ids), device)
        old_text = text_rows(model, old.tokens)
        print(f"Full adaptation: {old.name} -> {new.name}", flush=True)
        full_stats = train_fp32(model, loader(new.train, new.train_ids), tokenizer, new.classes, prompts,
                                cfg, device, args.accum)
        model.zero_grad(set_to_none=True)
        new_image, _ = extract_image_features(model, loader(old.train, old.reserve_ids), device)
        new_text = text_rows(model, old.tokens)
        dv, dt = drift(old_image, new_image), drift(old_text, new_text)
        test_after = features(model, old, old.test, old.test_ids, prompts, device)
        model.load_state_dict(source, strict=True)
        test_before = features(model, old, old.test, old.test_ids, prompts, device)
        target, examples = swap(test_before, test_after, old.test_ids, pair_name)
        if not np.isfinite(target["D"]):
            target["D"] = None
        target.update(O=old.name, N=new.name, source_stats=source_stats, full_stats=full_stats,
                      probe_updates=probe_stats["updates"],
                      early=relative_difference(probe["M_F_V"], probe["M_F_L"]) if probe_stats["updates"] == 8 else None,
                      early_V=probe["M_F_V"], early_L=probe["M_F_L"],
                      spot=relative_difference(vision_loss, text_loss), spot_V=vision_loss, spot_L=text_loss,
                      cka=relative_difference(dv, dt) if dv is not None and dt is not None else None,
                      drift_V=dv, drift_L=dt, difference_ci=difference_interval(examples),
                      constant_text=-1, constant_vision=1)
        rows.append(target)
        write_json(args.output / "targets_and_scores.json", rows)
        del source
    print(f"Finished {len(rows)} ordered pairs in {args.output}", flush=True)


if __name__ == "__main__":
    main()
