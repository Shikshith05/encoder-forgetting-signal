"""Shared paths/helpers for the forgetting-formula experiment (PW26_VK_06).
Old datasets go through the repo's get_dataset_loader unchanged; CIFAR-100 / GTSRB (/SVHN fallback)
use the SAME rule: seed-0 torch.randperm over the split, first min(N, 2000) images, same DataLoader."""
from __future__ import annotations
import copy, json, os, sys, time
from pathlib import Path
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
sys.dont_write_bytecode = True

REPO = Path(__file__).resolve().parents[2]
_LAPTOP = Path(r"D:\CAPSTONE\grid12")   # where the first runs were made; any other machine uses ./work
G12 = Path(os.environ.get("FF_WORK") or (_LAPTOP if _LAPTOP.exists() else Path(__file__).resolve().parent / "work"))
CKPT = G12 / "ckpt"
FEAT = G12 / "cache" / "features"
G12_CACHE = G12 / "cache"
FF_CACHE = G12 / "ff_cache"          # theta_A features on A test for the NEW A's (outside repo)
FF_PREDS = G12 / "ff_preds"          # per-image swap predictions (outside repo)
DATA_FF = G12 / "data_ff"            # downloaded CIFAR-100 / GTSRB (outside repo)
HERE = Path(__file__).resolve().parent
RES = HERE / "results"
DEV_CSV = RES / "grid12_results.csv"     # copy of the 12 development pairs
OLD = ["OxfordIIITPet", "Flowers102", "EuroSAT", "DTD"]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
DIGITS = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine"]


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def datasets_info() -> dict:
    return json.loads((RES / "datasets.json").read_text())


def new_datasets() -> list:
    return datasets_info()["new"]


def all_datasets() -> list:
    return OLD + new_datasets()


def base_cfg() -> dict:
    from src.common import load_config
    cfg = copy.deepcopy(load_config(str(REPO / "configs" / "config.yaml")))
    cfg["data"]["root"] = str(REPO / "data")
    return cfg


def gtsrb_classes() -> list:
    return json.loads((RES / "gtsrb_classes.json").read_text())["classes"]


def record_runtime(step: str, seconds: float) -> None:
    p = RES / "runtimes.json"
    d = json.loads(p.read_text()) if p.exists() else {}
    d.setdefault(step, []).append({"seconds": round(seconds, 1), "finished": time.strftime("%Y-%m-%d %H:%M:%S")})
    p.write_text(json.dumps(d, indent=2))


EXTRA = {}   # name -> function(split, transform) giving (dataset, class names); filled by later tests

BLOOD_CELLS = ["basophil", "eosinophil", "erythroblast", "immature granulocyte", "lymphocyte", "monocyte",
               "neutrophil", "platelet"]


class BloodMNIST:
    """28-pixel BloodMNIST from the official MedMNIST v2 file on Zenodo."""
    URL = "https://zenodo.org/records/10519652/files/bloodmnist.npz?download=1"
    SIZES = {"train": 11959, "test": 3421}

    def __init__(self, split, transform):
        import numpy as np
        path = DATA_FF / "bloodmnist.npz"
        if not path.exists():
            import urllib.request
            tmp = path.with_suffix(".part")
            urllib.request.urlretrieve(self.URL, tmp)
            tmp.replace(path)
        with np.load(path, allow_pickle=False) as z:
            self.images, self.labels = z[f"{split}_images"], z[f"{split}_labels"].ravel()
        if len(self.images) != self.SIZES[split]:
            raise RuntimeError(f"{path} is damaged: delete it and run again.")
        self.transform = transform

    def __len__(self):
        return len(self.images)

    def __getitem__(self, i):
        from PIL import Image
        return self.transform(Image.fromarray(self.images[i])), int(self.labels[i])


def get_loader(name: str, preprocess, cfg: dict, split: str):
    """Returns (DataLoader, image_ids, classnames) exactly like src.common.get_dataset_loader."""
    if name in OLD:
        from src.common import get_dataset_loader
        return get_dataset_loader(name, preprocess, cfg, split)
    import torch
    import torchvision.datasets as tv
    from torch.utils.data import DataLoader, Subset
    assert split in ("train", "test")
    DATA_FF.mkdir(parents=True, exist_ok=True)
    root = str(DATA_FF)
    if name == "CIFAR100":
        ds = tv.CIFAR100(root, train=(split == "train"), download=True, transform=preprocess)
        classes = [c.replace("_", " ") for c in ds.classes]
    elif name == "GTSRB":
        ds = tv.GTSRB(root, split=split, download=True, transform=preprocess)
        classes = gtsrb_classes()
    elif name == "SVHN":
        ds = tv.SVHN(root, split=split, download=True, transform=preprocess)
        classes = DIGITS
    elif name == "MNIST":
        ds = tv.MNIST(root, train=(split == "train"), download=True, transform=preprocess)
        classes = DIGITS
    elif name == "FashionMNIST":
        ds = tv.FashionMNIST(root, train=(split == "train"), download=True, transform=preprocess)
        classes = list(ds.classes)
    elif name == "FGVCAircraft":
        ds = tv.FGVCAircraft(root, split="trainval" if split == "train" else "test", download=True, transform=preprocess)
        classes = list(ds.classes)
    elif name == "Imagenette":
        there = (DATA_FF / "imagenette2-320").exists()   # some torchvision versions refuse to download twice
        ds = tv.Imagenette(root, split="train" if split == "train" else "val", size="320px",
                           download=not there, transform=preprocess)
        classes = [c[0] for c in ds.classes]
    elif name == "CIFAR10":
        ds = tv.CIFAR10(root, train=(split == "train"), download=True, transform=preprocess)
        classes = list(ds.classes)
    elif name == "STL10":
        ds = tv.STL10(root, split=split, download=True, transform=preprocess)
        classes = list(ds.classes)
    elif name == "Food101":
        ds = tv.Food101(root, split=split, download=True, transform=preprocess)
        classes = [c.replace("_", " ") for c in ds.classes]
    elif name == "KMNIST":
        ds = tv.KMNIST(root, train=(split == "train"), download=True, transform=preprocess)
        classes = [f"{c} hiragana character" for c in ds.classes]
    elif name == "BloodMNIST":
        ds = BloodMNIST(split, preprocess)
        classes = BLOOD_CELLS
    elif name in EXTRA:
        ds, classes = EXTRA[name](split, preprocess)
    else:
        raise ValueError(name)
    data_cfg = cfg["data"]
    max_images = data_cfg.get("max_images", 2000)
    g = torch.Generator().manual_seed(data_cfg.get("seed", 0))
    n = min(len(ds), max_images)
    idx = torch.randperm(len(ds), generator=g)[:n].tolist()
    loader = DataLoader(Subset(ds, idx), batch_size=cfg.get("finetune", {}).get("batch_size", 64),
                        shuffle=False, num_workers=data_cfg.get("num_workers", 2),
                        pin_memory=torch.cuda.is_available())
    prefix = name if split == "test" else f"{name}_train"
    return loader, [f"{prefix}_{i}" for i in idx], classes
