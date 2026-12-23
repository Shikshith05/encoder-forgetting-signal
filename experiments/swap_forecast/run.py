"""Record 2x2 swap snapshots along each update, then the held-out result at the last step.

python -m experiments.swap_forecast.run --out runs/stage1 --lrs 1e-5 3e-5 --seeds 0
Resumable: one JSON per run. FP32, fixed number of updates for every dataset, constant lr.
The probe is a prefix of the real update, so continuing after the forecast wastes no compute.
"""
import argparse
import copy
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import torchvision.datasets as tv
from torch.utils.data import DataLoader, Subset

from src.common import (EUROSAT_CLASSES, FLOWERS102_CLASSES, extract_image_features,
                        extract_text_features, load_clip, load_config)
from src.finetune import configure_trainable, prompt_features, seed_everything, tokenize_classes
from src.signal_gap import compute_gap, compute_iimm_score, compute_zeroshot_accuracy
from src.swap_shapley import swap_from_features

DEV = ("OxfordIIITPet", "Flowers102", "EuroSAT", "DTD")
HELD_OUT = ("Food101", "FGVCAircraft", "Imagenette", "CIFAR100", "STL10", "SVHN")
SNAPSHOTS = (1, 2, 4, 8, 12, 16, 32, 64)
FIT, RESERVE, TEST = 2000, 512, 2000
DIGITS = "zero one two three four five six seven eight nine".split()


def perm(n, seed):
    return torch.randperm(n, generator=torch.Generator().manual_seed(seed)).tolist()


def domain(name, root, tf, seed):
    """Return disjoint fit / reserve / test subsets and class names. The test subset ignores the seed."""
    kw = dict(root=root, download=True, transform=tf)
    if name == "EuroSAT":  # no official split: the test block matches src.common
        ds = tv.EuroSAT(**kw)
        order = perm(len(ds), 0)
        rest = [order[TEST:][i] for i in perm(len(ds) - TEST, seed)]
        return (Subset(ds, rest[:FIT]), Subset(ds, rest[FIT:FIT + RESERVE]), Subset(ds, order[:TEST]),
                EUROSAT_CLASSES)
    if name == "OxfordIIITPet":
        train, val, test = tv.OxfordIIITPet(split="trainval", **kw), None, tv.OxfordIIITPet(split="test", **kw)
        classes = train.classes
    elif name in ("Flowers102", "DTD", "FGVCAircraft"):
        train, val, test = (getattr(tv, name)(split=s, **kw) for s in ("train", "val", "test"))
        classes = FLOWERS102_CLASSES if name == "Flowers102" else train.classes
    elif name == "Food101":
        train, val, test = tv.Food101(split="train", **kw), None, tv.Food101(split="test", **kw)
        classes = train.classes
    elif name == "Imagenette":
        folder = Path(root) / "imagenette2-320"
        kw["download"] = not folder.exists()
        train = tv.Imagenette(split="train", size="320px", **kw)
        kw["download"] = False
        val, test = None, tv.Imagenette(split="val", size="320px", **kw)
        classes = [c[0] if isinstance(c, tuple) else c for c in train.classes]
    elif name == "CIFAR100":
        train, val, test = tv.CIFAR100(train=True, **kw), None, tv.CIFAR100(train=False, **kw)
        classes = train.classes
    elif name in ("STL10", "SVHN"):
        train, val, test = getattr(tv, name)(split="train", **kw), None, getattr(tv, name)(split="test", **kw)
        classes = train.classes if name == "STL10" else [f"house number digit {d}" for d in DIGITS]
    else:
        raise ValueError(name)
    order = perm(len(train), seed)
    fit = Subset(train, order[:FIT])
    reserve = (Subset(train, order[FIT:FIT + RESERVE]) if val is None
               else Subset(val, perm(len(val), seed)[:RESERVE]))
    if len(reserve) < RESERVE:
        raise ValueError(f"{name}: reserve has only {len(reserve)} images.")
    return fit, reserve, Subset(test, perm(len(test), 0)[:TEST]), [c.replace("_", " ") for c in classes]


def features(model, tokenizer, subset, classes, templates, device, workers):
    loader = DataLoader(subset, batch_size=128, num_workers=workers)
    image, labels = extract_image_features(model, loader, device)
    return image, extract_text_features(model, tokenizer, classes, templates, device), labels


def hybrids(before, after):
    if not np.array_equal(before[2], after[2]):
        raise ValueError("Before and after must use the same images in the same order.")
    row, _ = swap_from_features(before[0], after[0], before[1], after[1], before[2], "pair",
                                range(len(before[2])), scale=100.0, threshold=0.9)
    return {k: row[k] for k in ("A_pp", "A_pf", "A_fp", "A_ff", "M_F_V", "M_F_L")}


def update(model, tokenizer, fit, classes, templates, lr, steps, seed, device, workers, on_step=None):
    """FP32 AdamW for exactly `steps` updates, reshuffling each pass. Loss matches src.finetune."""
    seed_everything(seed)
    configure_trainable(model, False)
    model.visual.set_grad_checkpointing(True)
    model.train()
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=0.1)
    tokens = tokenize_classes(tokenizer, classes, templates, device)
    loader = DataLoader(fit, batch_size=64, shuffle=True, drop_last=True, num_workers=workers,
                        generator=torch.Generator().manual_seed(seed))
    step = 0
    while step < steps:
        for images, labels in loader:
            opt.zero_grad(set_to_none=True)
            v = F.normalize(model.encode_image(images.to(device)).float(), dim=-1)
            t = prompt_features(model, tokens, len(classes), len(templates), checkpoint_text=True)
            loss = F.cross_entropy(100.0 * v @ t.T, labels.to(device).long())
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite loss at update {step + 1}.")
            loss.backward()
            opt.step()
            step += 1
            if on_step:
                model.eval()
                on_step(step)
                model.train()
            if step == steps:
                break
    opt.zero_grad(set_to_none=True)
    model.visual.set_grad_checkpointing(False)
    model.eval()


def main():
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("--out", type=Path, required=True)
    a.add_argument("--stage", choices=("dev", "held-out"), default="dev")
    a.add_argument("--lrs", type=float, nargs="+", default=[1e-5, 3e-5])
    a.add_argument("--seeds", type=int, nargs="+", default=[0])
    a.add_argument("--old", nargs="+", help="only these old domains, to split work across GPU sessions")
    a.add_argument("--steps", type=int, default=160)
    a.add_argument("--source-steps", type=int, default=32)
    a.add_argument("--data", default="data")
    a.add_argument("--workers", type=int, default=2)
    a.add_argument("--device", default="cuda")
    args = a.parse_args()
    cfg = load_config()
    templates, dev = cfg["prompts"], args.device
    args.out.mkdir(parents=True, exist_ok=True)
    spec = {"stage": args.stage, "steps": args.steps, "source_steps": args.source_steps, "snapshots": SNAPSHOTS,
            "fit": FIT, "reserve": RESERVE, "test": TEST, "torch": torch.__version__}
    manifest = args.out / "manifest.json"
    text = json.dumps(spec, indent=2)
    if manifest.exists() and manifest.read_text() != text:
        raise SystemExit("This folder holds a different protocol. Choose a new --out.")
    manifest.write_text(text)
    names = DEV if args.stage == "dev" else HELD_OUT
    olds = args.old or names
    if not set(olds) <= set(names):
        raise SystemExit(f"--old must be among {names}")
    model, preprocess, tokenizer = load_clip(device=dev, cfg=cfg)
    model = model.float()
    base = copy.deepcopy({k: v.cpu() for k, v in model.state_dict().items()})

    def feats(subset, classes):
        return features(model, tokenizer, subset, classes, templates, dev, args.workers)

    for seed in args.seeds:
        data = {n: domain(n, args.data, preprocess, seed) for n in names}
        for o in olds:
            todo = [(n, lr, args.out / f"s{seed}_{o}_{n}_{lr:g}.json")
                    for n in names if n != o for lr in args.lrs]
            todo = [t for t in todo if not t[2].exists()]
            if not todo:
                continue
            fit_o, reserve_o, test_o, classes_o = data[o]
            model.load_state_dict(base)
            update(model, tokenizer, fit_o, classes_o, templates, 1e-5, args.source_steps, seed, dev, args.workers)
            source = copy.deepcopy({k: v.cpu() for k, v in model.state_dict().items()})
            fit0, reserve0, test0 = (feats(s, classes_o) for s in (fit_o, reserve_o, test_o))
            for n, lr, path in todo:
                fit_n, _, test_n, classes_n = data[n]
                model.load_state_dict(source)
                new0 = feats(fit_n, classes_n)
                row = {"O": o, "N": n, "lr": lr, "seed": seed, "steps": args.steps,
                       "gap_v": compute_gap(fit0[0], new0[0]), "gap_l": compute_gap(fit0[1], new0[1]),
                       "iimm_N": compute_iimm_score(*new0)["iimm"], "zs_N": compute_zeroshot_accuracy(*new0),
                       "snapshots": []}

                def snap(step):
                    if step in SNAPSHOTS and step < args.steps:
                        row["snapshots"].append({"step": step, **hybrids(reserve0, feats(reserve_o, classes_o))})

                update(model, tokenizer, fit_n, classes_n, templates, lr, args.steps, seed, dev, args.workers, snap)
                row["final_reserve"] = hybrids(reserve0, feats(reserve_o, classes_o))
                row["final_test"] = hybrids(test0, feats(test_o, classes_o))
                row["new_test_acc"] = compute_zeroshot_accuracy(*feats(test_n, classes_n))
                tmp = path.with_suffix(".tmp")
                tmp.write_text(json.dumps(row, indent=1))
                tmp.replace(path)
                t = row["final_test"]
                print(f"seed {seed} {o}->{n} lr {lr:g}: F={t['A_pp'] - t['A_ff']:.1f} S={t['A_pf'] - t['A_fp']:+.1f}",
                      flush=True)


if __name__ == "__main__":
    main()
