"""Collect crossed CLIP predictions on an independent practical-dominance cohort."""
from functools import partial
from hashlib import file_digest
import re

import numpy as np
from torchvision.datasets import USPS

from experiments.disagreement_audit.grid import run_seed
from experiments.encoder_release_gate.grid import ArrayImages
from experiments.encoder_reserve_large.grid import Files, stratify as coil_split
from experiments.encoder_reserve_next.grid import ParquetImages, official, stratify
from experiments.encoder_signal_next.grid import main
from experiments.sequential_encoder_audit.grid import without_prior_indices

DOMAINS = ("USPS", "Caltech101", "COIL100", "PneumoniaMNIST")
PRIOR_RESERVE = {"USPS": 64, "Caltech101": 256, "COIL100": 768}


def build(root, transform, tokenizer, device):
    usps = [USPS(root, train=train, transform=transform, download=False) for train in (True, False)]
    caltech = ParquetImages(root / "caltech.parquet", transform, sort_by_path=True)
    if len(caltech) != 8677 or len(caltech.classes) != 101:
        raise ValueError("Expected the complete Caltech-101 archive excluding background.")
    coil = []
    for path in sorted((root / "coil").rglob("obj*.png")):
        match = re.fullmatch(r"obj(\d+)__\d+\.png", path.name)
        if match:
            coil.append((path, int(match[1]) - 1))
    if len(coil) != 7200:
        raise ValueError("Expected the full 7,200-image COIL-100 archive.")
    with (root / "pneumoniamnist.npz").open("rb") as handle:
        if file_digest(handle, "md5").hexdigest() != "28209eda62fecd6e6a2d98b1501bb15f":
            raise ValueError("PneumoniaMNIST archive differs from the official checksum.")
    with np.load(root / "pneumoniamnist.npz", allow_pickle=False) as archive:
        pneumonia = [ArrayImages(archive, s, transform) for s in ("train", "test")]
    domains = (
        official("USPS", *usps, tuple(f"handwritten digit {i}" for i in range(10)),
                 tokenizer, device, (7291, 2007)),
        stratify("Caltech101", caltech, tuple(n.replace("_", " ") for n in caltech.classes), tokenizer, device),
        coil_split("COIL100", Files(coil, transform), tuple(f"object number {i}" for i in range(1, 101)),
                   tokenizer, device),
        official("PneumoniaMNIST", *pneumonia, ("normal chest X-ray", "chest X-ray with pneumonia"),
                 tokenizer, device, (4708, 624)),
    )
    if tuple(d.name for d in domains) != DOMAINS:
        raise ValueError("The loaded datasets differ from the locked cohort.")
    for domain in domains:
        if domain.name in PRIOR_RESERVE:
            without_prior_indices(domain, PRIOR_RESERVE[domain.name])
    return {d.name: d for d in domains}


if __name__ == "__main__":
    main(build, reserve_size=768, seed_runner=partial(run_seed, split_offset=571))
