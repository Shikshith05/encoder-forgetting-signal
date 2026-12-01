"""Evaluate encoder-wise weight interpolation on a fresh four-benchmark grid."""
from hashlib import file_digest
from io import BytesIO

import numpy as np
from PIL import Image
import pyarrow.parquet as parquet
import torch

from experiments.encoder_signal_next.grid import (
    Domain, TEMPLATE, adapt, main, pack, permute, write,
)
from experiments.encoder_release_gate.policy import (
    COEFFICIENTS, COMMON, ENDPOINTS, FULL, SOURCE, choose, score_candidates,
)
from src.finetune import seed_everything
from src.swap_shapley import shapley_split

DOMAINS = ("CIFAR100", "SVHN", "GTSRB", "BloodMNIST")
CIFAR_CLASSES = """apple aquarium_fish baby bear beaver bed bee beetle bicycle bottle bowl boy bridge bus
butterfly camel can castle caterpillar cattle chair chimpanzee clock cloud cockroach couch crab
crocodile cup dinosaur dolphin elephant flatfish forest fox girl hamster house kangaroo keyboard
lamp lawn_mower leopard lion lizard lobster man maple_tree motorcycle mountain mouse mushroom
oak_tree orange orchid otter palm_tree pear pickup_truck pine_tree plain plate poppy porcupine possum
rabbit raccoon ray road rocket rose sea seal shark shrew skunk skyscraper snail snake spider squirrel
streetcar sunflower sweet_pepper table tank telephone television tiger tractor train trout tulip
turtle wardrobe whale willow_tree wolf woman worm""".split()
TRAFFIC = (
    "speed limit 20", "speed limit 30", "speed limit 50", "speed limit 60", "speed limit 70",
    "speed limit 80", "end of speed limit 80", "speed limit 100", "speed limit 120",
    "no passing", "no passing for heavy vehicles", "priority at next intersection",
    "priority road", "yield", "stop", "no vehicles", "no heavy vehicles", "no entry",
    "general caution", "dangerous curve left", "dangerous curve right", "double curve",
    "bumpy road", "slippery road", "road narrows on right", "road work", "traffic signals",
    "pedestrian crossing", "children crossing", "bicycles crossing", "ice or snow",
    "wild animals crossing", "end of speed and passing limits", "turn right ahead",
    "turn left ahead", "ahead only", "straight or right", "straight or left", "keep right",
    "keep left", "roundabout", "end of no passing", "end of no passing for heavy vehicles",
)
BLOOD = ("basophil", "eosinophil", "erythroblast", "immature granulocyte",
         "lymphocyte", "monocyte", "neutrophil", "platelet")


class ParquetImages:
    def __init__(self, path, image, label, transform):
        rows = parquet.read_table(path, columns=[image, label])
        self.images = rows[image]
        self.labels = rows[label].to_numpy()
        self.transform = transform

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        with Image.open(BytesIO(self.images[index].as_py()["bytes"])) as image:
            return self.transform(image.convert("RGB")), int(self.labels[index])


class ArrayImages:
    def __init__(self, arrays, split, transform):
        self.images = arrays[f"{split}_images"]
        self.labels = arrays[f"{split}_labels"].reshape(-1)
        self.transform = transform

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        return self.transform(Image.fromarray(self.images[index]).convert("RGB")), int(self.labels[index])


def build(path, transform, tokenizer, device):
    def pair(dataset, image="image", label="label"):
        return [ParquetImages(path / f"{dataset}-{split}.parquet", image, label, transform)
                for split in ("train", "test")]

    with (path / "bloodmnist.npz").open("rb") as handle:
        if file_digest(handle, "md5").hexdigest() != "7053d0359d879ad8a5505303e11de1dc":
            raise ValueError("BloodMNIST archive differs from the official checksum.")
    with np.load(path / "bloodmnist.npz", allow_pickle=False) as blood:
        specs = (
            (pair("cifar100", "img", "fine_label"), tuple(c.replace("_", " ") for c in CIFAR_CLASSES), (50000, 10000)),
            (pair("svhn"), tuple(f"street number digit {i}" for i in range(10)), (73257, 26032)),
            (pair("gtsrb"), tuple(f"traffic sign for {sign}" for sign in TRAFFIC), (26640, 12630)),
            ([ArrayImages(blood, s, transform) for s in ("train", "test")],
             tuple(f"{name} blood cell under a microscope" for name in BLOOD), (11959, 3421)),
        )
    domains = {}
    for name, ((train, test), classes, sizes) in zip(DOMAINS, specs, strict=True):
        if (len(train), len(test)) != sizes:
            raise ValueError(f"Unexpected train/test lengths for {name}: {(len(train), len(test))}.")
        for split in (train, test):
            if set(np.unique(split.labels)) != set(range(len(classes))):
                raise ValueError(f"Class mapping mismatch for {name}.")
        tokens = tokenizer([TEMPLATE.format(label) for label in classes]).to(device)
        domains[name] = Domain(name, train, test, list(range(len(train))),
                               list(range(len(test))), classes, tokens)
    return domains


def checkpoint(model):
    return {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}


def lerp(source, adapted):
    return {key: torch.lerp(value, adapted[key], 0.5) if value.is_floating_point() else value
            for key, value in source.items()}


def collect(model, task, indices, split, device):
    return pack(model, task, task.train if split == "reserve" else task.test, indices[task.name][split], device)


def predict(features, key):
    image, _, labels = features[key[0]]
    _, prototypes, text_labels = features[key[1]]
    if not np.array_equal(labels, text_labels):
        raise ValueError("Feature rows refer to different examples.")
    return (image.astype(np.float64) @ prototypes.astype(np.float64).T).argmax(axis=1)


def score(features, key):
    return predict(features, key) == features[key[0]][2]


def describe_shapley(correct):
    return shapley_split(*(100 * correct[key].mean() for key in ENDPOINTS))


def run_release_seed(model, initial, domains, seed, device, out, reserve_size):
    seed_everything(seed)
    indices = {name: task.indices(seed, reserve_size) for name, task in domains.items()}
    write(out / f"split-{seed}.json", indices)
    for old in domains.values():
        pending = [(new, out / f"pair-{seed}-{old.name}-{new.name}.json")
                   for new in domains.values() if new.name != old.name]
        pending = [(new, path) for new, path in pending if not path.exists()]
        if not pending:
            continue
        model.load_state_dict(initial, strict=True)
        adapt(model, old, indices[old.name]["train"], device, 1e-5)
        source = checkpoint(model)
        old_source = {split: collect(model, old, indices, split, device)
                      for split in ("reserve", "test")}

        for new, path in pending:
            model.load_state_dict(source, strict=True)
            new_source = {split: collect(model, new, indices, split, device)
                          for split in ("reserve", "test")}
            adapt(model, new, indices[new.name]["train"], device, 3e-5)
            adapted = checkpoint(model)
            old_features = {0.0: old_source["reserve"], 1.0: collect(model, old, indices, "reserve", device)}
            new_features = {0.0: new_source["reserve"], 1.0: collect(model, new, indices, "reserve", device)}
            half = lerp(source, adapted)
            model.load_state_dict(half, strict=True)
            old_features[0.5] = collect(model, old, indices, "reserve", device)
            new_features[0.5] = collect(model, new, indices, "reserve", device)
            old_cal = {key: score(old_features, key) for key in COEFFICIENTS}
            new_cal = {key: score(new_features, key) for key in COEFFICIENTS}
            scores = score_candidates(old_cal, new_cal)
            selected = {"separate": choose(scores), "common": choose(scores, COMMON),
                        "discrete": choose(scores, ENDPOINTS), "source": SOURCE, "full": FULL}
            needed = set().union(*selected.values())
            old_test = {0.0: old_source["test"]}
            new_test = {0.0: new_source["test"]}
            for coefficient, state in ((0.5, half), (1.0, adapted)):
                if coefficient in needed:
                    model.load_state_dict(state, strict=True)
                    old_test[coefficient] = collect(model, old, indices, "test", device)
                    new_test[coefficient] = collect(model, new, indices, "test", device)
            shapley = describe_shapley(old_cal)
            write(path, {"O": old.name, "N": new.name, "seed": seed,
                         "old_shapley_reserve_pp": [shapley["F_V"], shapley["F_L"]],
                         "old_n": len(old_test[0.0][2]), "new_n": len(new_test[0.0][2]),
                         "disagreement_audit": {
                             "pf": predict(old_test, (0.0, 1.0)).tolist(),
                             "fp": predict(old_test, (1.0, 0.0)).tolist(),
                             "label": old_test[0.0][2].tolist(),
                         },
                         "calibration": [{"weights": key, **scores[key]} for key in COEFFICIENTS],
                         "policies": {name: {"weights": key,
                                             "old_correct": int(score(old_test, key).sum()),
                                             "new_correct": int(score(new_test, key).sum())}
                                      for name, key in selected.items()}})
            print(f"Seed {seed} {old.name}->{new.name}: wrote {path.name}", flush=True)
    model.load_state_dict(initial, strict=True)


if __name__ == "__main__":
    main(build, reserve_size=768, seed_runner=run_release_seed)
