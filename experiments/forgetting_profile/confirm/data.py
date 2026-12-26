"""The nine new datasets. Files, checksums and class names are pinned in datasets.json.

Each split is reduced once to the 2,000 images every run uses (the usual seed-0 rule), so later loads are instant.
"""
from __future__ import annotations
import hashlib, io, json, pickle
from pathlib import Path
import common_ff
from fetch import fetch

INFO = json.loads((Path(__file__).resolve().parent / "datasets.json").read_text())
CAP = 2000


class Images:
    """The chosen images of one split. Its length is that of the full split, so the usual image choice is unchanged."""

    def __init__(self, rows, items, transform):
        self.rows, self.items, self.transform = rows, items, transform

    def __len__(self):
        return self.rows

    def __getitem__(self, i):
        from PIL import Image
        raw, label = self.items[int(i)]
        img = Image.open(io.BytesIO(raw)) if isinstance(raw, bytes) else Image.fromarray(raw)
        return self.transform(img.convert("RGB")), label


def chosen(rows):
    import torch
    return torch.randperm(rows, generator=torch.Generator().manual_seed(0))[:CAP].tolist()


def download(f, target):
    fetch(f["url"], target, piece=(4 if "zenodo" in f["url"] else 32) * 1024 * 1024)   # Zenodo is slow
    kind = "sha256" if "sha256" in f else "md5"
    h = hashlib.new(kind)
    with open(target, "rb") as r:
        while block := r.read(1 << 22):
            h.update(block)
    if h.hexdigest() != f[kind]:
        target.unlink()   # get_ready downloads it again
        raise RuntimeError(f"{target.name} is damaged")


def read_parquet(paths, rows, want):
    import pyarrow.parquet as pq
    items, start = {}, 0
    for p in paths:
        for batch in pq.ParquetFile(p).iter_batches(batch_size=256, columns=["image", "label"]):
            image, label = batch.column("image"), batch.column("label")
            for j in range(len(batch)):
                if start + j in want:
                    items[start + j] = (image[j].as_py()["bytes"], int(label[j].as_py()))
            start += len(batch)
    return items, start


def read_medmnist(path, split, want):
    import numpy as np
    with np.load(path, allow_pickle=False) as z:
        X, y = z[f"{split}_images"], z[f"{split}_labels"].ravel()
    return {i: (X[i].copy(), int(y[i])) for i in want}, len(X)


def prepare(name, split):
    d = INFO[name]["splits"][split]
    folder = common_ff.DATA_FF / "confirm"
    small = folder / f"{name}_{split}.pkl"
    if small.exists():
        return pickle.loads(small.read_bytes())
    folder.mkdir(parents=True, exist_ok=True)
    med = INFO[name]["kind"] == "medmnist"
    paths = []
    for i, f in enumerate(d["files"]):
        p = folder / (f"{name}.npz" if med else f"{name}_{split}_{i}.parquet")
        if not p.exists():
            download(f, p)
        paths.append(p)
    want = set(chosen(d["rows"]))
    items, rows = read_medmnist(paths[0], split, want) if med else read_parquet(paths, d["rows"], want)
    n = len(INFO[name]["classes"])
    if rows != d["rows"] or set(items) != want or not all(0 <= y < n for _, y in items.values()):
        raise RuntimeError(f"{name} {split}: unexpected contents")
    tmp = small.with_suffix(".tmp")
    tmp.write_bytes(pickle.dumps(items))
    tmp.replace(small)
    if not med:   # the big files are not needed again
        for p in paths:
            p.unlink()
    return items


def loader_for(name):
    def load(split, transform):
        return Images(INFO[name]["splits"][split]["rows"], prepare(name, split), transform), INFO[name]["classes"]
    return load


common_ff.EXTRA.update({n: loader_for(n) for n in INFO})
