"""Run the third fresh cohort with 768 labeled old-reserve images."""
import re

import numpy as np
import pandas as pd
from PIL import Image
from torchvision.datasets import ImageFolder

from experiments.encoder_signal_next.grid import Domain, TEMPLATE, main, permute
from experiments.encoder_reserve_next.grid import official

DOMAINS = ("FER2013", "COIL100", "RESISC45", "Omniglot")
EMOTIONS = ("angry face", "disgusted face", "fearful face", "happy face", "sad face",
            "surprised face", "neutral face")


class Files:
    def __init__(self, samples, transform):
        self.samples = samples
        self.targets = [target for path, target in samples]
        self.transform = transform

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        path, target = self.samples[index]
        with Image.open(path) as image:
            return self.transform(image.convert("RGB")), target


class FER:
    def __init__(self, frame, transform):
        self.rows = frame.reset_index(drop=True)
        self.transform = transform

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows.iloc[index]
        pixels = np.fromstring(row.pixels, sep=" ", dtype=np.uint8).reshape(48, 48)
        return self.transform(Image.fromarray(pixels).convert("RGB")), int(row.emotion)


def stratify(name, dataset, classes, tokenizer, device):
    labels = np.asarray(dataset.targets)
    if set(labels) != set(range(len(classes))):
        raise ValueError(f"Label mismatch in {name}.")
    fit, test = [], []
    for label in range(len(classes)):
        ids = permute(np.flatnonzero(labels == label).tolist(), 725)
        cut = int(.8 * len(ids))
        fit.extend(ids[:cut])
        test.extend(ids[cut:])
    tokens = tokenizer([TEMPLATE.format(name) for name in classes]).to(device)
    return Domain(name, dataset, dataset, fit, test, classes, tokens)


def build(root, preprocess, tokenizer, device):
    fer = pd.read_csv(root / "fer.csv", skipinitialspace=True)
    training = FER(fer[fer.Usage.eq("Training")], preprocess)
    testing = FER(fer[fer.Usage.isin(["PublicTest", "PrivateTest"])], preprocess)
    coil = []
    for path in sorted((root / "coil").rglob("obj*.png")):
        match = re.fullmatch(r"obj(\d+)__\d+\.png", path.name)
        if match:
            coil.append((path, int(match[1]) - 1))
    if len(coil) != 7200:
        raise ValueError("Expected all 7,200 COIL-100 object images.")
    resisc = ImageFolder(root / "NWPU-RESISC45", transform=preprocess)
    if len(resisc) != 31500 or len(resisc.classes) != 45:
        raise ValueError("Expected the complete NWPU-RESISC45 dataset.")
    omni_folders = sorted(path for path in (root / "images_background").glob("*/*")
                          if path.is_dir() and path.name.startswith("character"))[:80]
    omni_samples = [(path, i) for i, folder in enumerate(omni_folders)
                    for path in sorted(folder.glob("*.png"))]
    if len(omni_samples) != 1600:
        raise ValueError("Expected the registered 80 Omniglot classes with 20 images each.")
    omni_classes = tuple(f"handwritten {folder.name} of {folder.parent.name.replace('_', ' ')} alphabet"
                         for folder in omni_folders)
    resisc_classes = tuple(name.replace("_", " ") for name in resisc.classes)
    domains = [
        official("FER2013", training, testing, EMOTIONS, tokenizer, device, (28709, 7178)),
        stratify("COIL100", Files(coil, preprocess), tuple(f"object number {n}" for n in range(1, 101)),
                 tokenizer, device),
        stratify("RESISC45", resisc, resisc_classes, tokenizer, device),
        stratify("Omniglot", Files(omni_samples, preprocess), omni_classes, tokenizer, device),
    ]
    return {domain.name: domain for domain in domains}


if __name__ == "__main__":
    main(build, reserve_size=768)
