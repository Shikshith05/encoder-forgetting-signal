"""Collect mixed predictions on new benchmark pairings and unused official test rows."""
from functools import partial
from hashlib import file_digest

import numpy as np
import pandas as pd
from torchvision.datasets import KMNIST

from experiments.disagreement_audit.grid import run_seed
from experiments.encoder_release_gate.grid import ArrayImages
from experiments.encoder_reserve_large.grid import FER, EMOTIONS
from experiments.encoder_reserve_next.grid import ParquetImages, STL, official
from experiments.encoder_signal_next.grid import KANA, main, permute

DOMAINS = ("KMNIST", "STL10", "FER2013", "DermaMNIST")
DERMA = ("actinic keratosis or intraepithelial carcinoma", "basal cell carcinoma", "benign keratosis-like lesion",
         "dermatofibroma", "melanoma", "melanocytic nevus", "vascular lesion")
PRIOR_RESERVE = {"KMNIST": 64, "STL10": 256, "FER2013": 768}


def without_prior_indices(domain, reserve):
    fit_excluded, test_excluded = set(), set()
    for seed in range(3):
        fit_excluded.update(permute(domain.fit_pool, seed)[:256 + reserve])
        test_excluded.update(permute(domain.test_pool, seed)[:384])
    domain.fit_pool = [index for index in domain.fit_pool if index not in fit_excluded]
    domain.test_pool = [index for index in domain.test_pool if index not in test_excluded]
    if len(domain.fit_pool) < 1024 or len(domain.test_pool) < 384:
        raise ValueError(f"Insufficient unused official images for {domain.name}.")


def build(root, preprocess, tokenizer, device):
    kmnist = [KMNIST(root, train=train, transform=preprocess, download=False) for train in (True, False)]
    stl = [ParquetImages(root / f"stl-{split}.parquet", preprocess) for split in ("train", "test")]
    frame = pd.read_csv(root / "fer.csv", skipinitialspace=True)
    fer = [FER(frame[frame.Usage.isin(splits)], preprocess)
           for splits in (("Training",), ("PublicTest", "PrivateTest"))]
    with (root / "dermamnist.npz").open("rb") as handle:
        if file_digest(handle, "md5").hexdigest() != "0744692d530f8e62ec473284d019b0c7":
            raise ValueError("DermaMNIST archive differs from the official checksum.")
    with np.load(root / "dermamnist.npz", allow_pickle=False) as archive:
        derma = [ArrayImages(archive, split, preprocess) for split in ("train", "test")]
    specs = (
        (kmnist, KANA, (60000, 10000)),
        (stl, STL, (5000, 8000)),
        (fer, EMOTIONS, (28709, 7178)),
        (derma, tuple(f"{label} skin lesion" for label in DERMA), (7007, 2005)),
    )
    domains = {}
    for name, (images, labels, sizes) in zip(DOMAINS, specs, strict=True):
        domain = official(name, *images, labels, tokenizer, device, sizes)
        if name in PRIOR_RESERVE:
            without_prior_indices(domain, PRIOR_RESERVE[name])
        domains[name] = domain
    return domains


if __name__ == "__main__":
    main(build, reserve_size=768, seed_runner=partial(run_seed, split_offset=411))
