"""Run the fresh benchmark grid for the reserve-sample diagnostic."""
from io import BytesIO
import json
import string

import numpy as np
from PIL import Image
import pyarrow.parquet as parquet
from torchvision.datasets.mnist import read_image_file, read_label_file

from experiments.encoder_signal_next.grid import Domain, TEMPLATE, main, permute

NAMES = ("STL10", "EMNISTLetters", "Caltech101", "PACSPhoto")
STL = tuple("airplane bird car cat deer dog horse monkey ship truck".split())
LETTERS = tuple(f"handwritten letter {letter}" for letter in string.ascii_uppercase)
PACS = tuple("dog elephant giraffe guitar horse house person".split())


class ParquetImages:
    def __init__(self, path, transform, domain=None, sort_by_path=False):
        frame = parquet.read_table(path, filters=[("domain", "=", domain)] if domain else None)
        metadata = json.loads(frame.schema.metadata[b"huggingface"])
        self.classes = metadata["info"]["features"]["label"]["names"]
        if sort_by_path:
            paths = frame["image"].combine_chunks().field("path").to_pylist()
            if len(set(zip(frame["label"].to_pylist(), paths))) != len(frame):
                raise ValueError("Caltech-101 must supply unique image paths within each class.")
            frame = frame.take(np.lexsort((paths, frame["label"].to_numpy())))
        self.images = frame["image"]
        self.targets = frame["label"].to_numpy()
        self.transform = transform

    def __len__(self):
        return len(self.targets)

    def __getitem__(self, index):
        with Image.open(BytesIO(self.images[index].as_py()["bytes"])) as img:
            return self.transform(img.convert("RGB")), int(self.targets[index])


class EMNISTLetters:
    def __init__(self, root, split, transform):
        prefix = f"emnist-letters-{split}-"
        self.images = read_image_file(str(root / "EMNIST/raw" / (prefix + "images-idx3-ubyte")))
        self.targets = read_label_file(str(root / "EMNIST/raw" / (prefix + "labels-idx1-ubyte"))) - 1
        self.transform = transform

    def __len__(self):
        return len(self.targets)

    def __getitem__(self, index):
        # The raw IDX version is column-major. Correct it before CLIP's RGB transform.
        image = Image.fromarray(self.images[index].T.numpy()).convert("RGB")
        return self.transform(image), int(self.targets[index])


def official(name, train, test, classes, tokenizer, device, expected):
    if (len(train), len(test)) != expected:
        raise ValueError(f"Unexpected official split sizes for {name}.")
    tokens = tokenizer([TEMPLATE.format(label) for label in classes]).to(device)
    return Domain(name, train, test, list(range(len(train))), list(range(len(test))), classes, tokens)


def stratify(name, dataset, classes, tokenizer, device):
    targets = np.asarray(dataset.targets)
    if set(targets) != set(range(len(classes))):
        raise ValueError(f"Unexpected class coverage for {name}.")
    fit, test = [], []
    for label in range(len(classes)):
        available = permute(np.flatnonzero(targets == label).tolist(), 723)
        pivot = int(.8 * len(available))
        fit.extend(available[:pivot])
        test.extend(available[pivot:])
    tokens = tokenizer([TEMPLATE.format(label) for label in classes]).to(device)
    return Domain(name, dataset, dataset, fit, test, classes, tokens)


def build(root, preprocess, tokenizer, device):
    stl_train, stl_test = [ParquetImages(root / f"stl-{split}.parquet", preprocess) for split in ("train", "test")]
    letters_train, letters_test = [EMNISTLetters(root, split, preprocess) for split in ("train", "test")]
    caltech = ParquetImages(root / "caltech.parquet", preprocess, sort_by_path=True)
    if len(caltech) != 8677 or len(caltech.classes) != 101:
        raise ValueError("Expected the complete Caltech-101 archive after excluding background.")
    caltech_labels = tuple(name.replace("_", " ") for name in caltech.classes)
    pacs = ParquetImages(root / "pacs.parquet", preprocess, domain="photo")
    if len(pacs) != 1670:
        raise ValueError("Expected 1,670 images from the PACS photo domain.")
    domains = [
        official("STL10", stl_train, stl_test, STL, tokenizer, device, (5000, 8000)),
        official("EMNISTLetters", letters_train, letters_test, LETTERS, tokenizer, device, (124800, 20800)),
        stratify("Caltech101", caltech, caltech_labels, tokenizer, device),
        stratify("PACSPhoto", pacs, PACS, tokenizer, device),
    ]
    return {domain.name: domain for domain in domains}


if __name__ == "__main__":
    main(build, reserve_size=256)
