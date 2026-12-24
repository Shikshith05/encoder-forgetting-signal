"""Step 2: download CIFAR-100 and GTSRB (fallback SVHN) via torchvision, verify MD5, record class names."""
from __future__ import annotations
import ast, hashlib, inspect, json, re, socket, time, traceback, urllib.request
from common_ff import DATA_FF, RES, DIGITS, log, record_runtime

PROMPTS_URL = "https://raw.githubusercontent.com/openai/CLIP/main/data/prompts.md"


def md5(p):
    h = hashlib.md5()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def cifar(info):
    import torchvision.datasets as tv
    for tr in (True, False):
        ds = tv.CIFAR100(str(DATA_FF), train=tr, download=True)
        info["n_total"][f"CIFAR100_{'train' if tr else 'test'}"] = len(ds)
    got = md5(DATA_FF / tv.CIFAR100.filename)
    assert got == tv.CIFAR100.tgz_md5, f"CIFAR100 md5 {got} != {tv.CIFAR100.tgz_md5}"
    info["md5"]["CIFAR100"] = {tv.CIFAR100.filename: {"expected": tv.CIFAR100.tgz_md5, "computed": got}}
    info["class_names"]["CIFAR100"] = {"source": "torchvision CIFAR100.classes, '_' -> ' '",
                                       "n": len(ds.classes)}


def gtsrb(info):
    import torchvision.datasets as tv
    socket.setdefaulttimeout(120)
    raw = urllib.request.urlopen(PROMPTS_URL).read()
    text = raw.decode("utf-8")
    sec = text[text.index("## GTSRB"):]
    classes = ast.literal_eval(re.search(r"classes\s*=\s*(\[.*?\])", sec, re.S).group(1))
    assert len(classes) == 43, len(classes)
    (RES / "gtsrb_classes.json").write_text(json.dumps(
        {"source": PROMPTS_URL + " (section '## GTSRB')",
         "prompts_md_sha256": hashlib.sha256(raw).hexdigest(),
         "fetched": time.strftime("%Y-%m-%d %H:%M:%S"), "classes": classes}, indent=2))
    for sp in ("train", "test"):
        ds = tv.GTSRB(str(DATA_FF), split=sp, download=True)
        info["n_total"][f"GTSRB_{sp}"] = len(ds)
        labels = {s[1] for s in ds._samples}
        assert labels == set(range(43)), f"GTSRB {sp} labels {sorted(labels)[:5]}..."
    expected = set(re.findall(r'md5="([0-9a-f]{32})"', inspect.getsource(tv.GTSRB._download)))
    zips = sorted((DATA_FF / "gtsrb").glob("*.zip"))
    comp = {z.name: md5(z) for z in zips}
    assert zips and expected and set(comp.values()) == expected, f"GTSRB md5 {comp} vs {expected}"
    info["md5"]["GTSRB"] = {"expected (torchvision source)": sorted(expected), "computed": comp}
    info["class_names"]["GTSRB"] = {"source": PROMPTS_URL + " (OpenAI CLIP clip/data/prompts.md, GTSRB)",
                                    "n": 43, "file": "results/gtsrb_classes.json"}


def svhn(info):
    import torchvision.datasets as tv
    for sp in ("train", "test"):
        ds = tv.SVHN(str(DATA_FF), split=sp, download=True)
        info["n_total"][f"SVHN_{sp}"] = len(ds)
        fn, m = tv.SVHN.split_list[sp][1], tv.SVHN.split_list[sp][2]
        got = md5(DATA_FF / fn)
        assert got == m
        info["md5"].setdefault("SVHN", {})[fn] = {"expected": m, "computed": got}
    info["class_names"]["SVHN"] = {"source": "digit names", "classes": DIGITS}


def main():
    t0 = time.perf_counter()
    RES.mkdir(exist_ok=True)
    DATA_FF.mkdir(parents=True, exist_ok=True)
    p = RES / "datasets.json"
    if p.exists():
        log(f"datasets.json exists: {json.loads(p.read_text())['new']}; skipping")
        return
    info = {"new": ["CIFAR100"], "deviation": None, "md5": {}, "class_names": {}, "n_total": {},
            "data_root": str(DATA_FF), "rule": "seed-0 randperm of split, first min(N,2000)"}
    cifar(info)
    log("CIFAR100 ok (md5 verified)")
    try:
        gtsrb(info)
        info["new"].append("GTSRB")
        log("GTSRB ok (md5 verified)")
    except Exception as e:
        tb = traceback.format_exc(limit=3)
        log(f"GTSRB FAILED: {e!r}; falling back to SVHN")
        info["deviation"] = f"GTSRB failed ({e!r}); replaced by SVHN (digit names). {tb[-400:]}"
        svhn(info)
        info["new"].append("SVHN")
    p.write_text(json.dumps(info, indent=2))
    record_runtime("s1_data", time.perf_counter() - t0)


if __name__ == "__main__":
    main()
