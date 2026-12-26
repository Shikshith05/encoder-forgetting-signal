"""Downloads that survive slow or dropped connections. The files are the official ones; torchvision checks their MD5."""
from __future__ import annotations
import time, urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from common_ff import DATA_FF, base_cfg, get_loader, log

PIECE = 32 * 1024 * 1024
WAIT = 10   # seconds before trying again


def fetch_piece(url, path, start, end, tries=20):
    """Bytes start..end of url, saved to its own file. A finished piece is never downloaded again."""
    want = end - start + 1
    if path.exists() and path.stat().st_size == want:
        return
    for attempt in range(tries):
        try:
            req = urllib.request.Request(url, headers={"Range": f"bytes={start}-{end}"})
            with urllib.request.urlopen(req, timeout=60) as r:
                if r.status != 206:
                    raise OSError(f"server ignored the range request ({r.status})")
                data = r.read()
            if len(data) != want:
                raise OSError(f"connection dropped after {len(data)} of {want} bytes")
            tmp = path.with_suffix(".tmp")
            tmp.write_bytes(data)
            tmp.replace(path)
            return
        except Exception as e:
            if attempt == tries - 1:
                raise
            log(f"download piece {path.name}: {e}; trying again")
            time.sleep(WAIT)


def fetch(url, target: Path, workers=4, piece=None):
    """Download a large file in pieces, four at a time."""
    if target.exists():
        return
    piece = piece or PIECE
    for attempt in range(10):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, method="HEAD"), timeout=60) as r:
                size = int(r.headers["Content-Length"])
            break
        except Exception:
            if attempt == 9:
                raise
            time.sleep(WAIT)
    folder = target.with_name(target.name + ".pieces")
    folder.mkdir(parents=True, exist_ok=True)
    jobs = [(folder / f"{i:05d}", s, min(s + piece, size) - 1) for i, s in enumerate(range(0, size, piece))]
    log(f"downloading {target.name}: {size / 1e9:.2f} GB in {len(jobs)} pieces")
    with ThreadPoolExecutor(workers) as pool:
        for i, _ in enumerate(pool.map(lambda j: fetch_piece(url, *j), jobs), 1):
            if i % 10 == 0 or i == len(jobs):
                log(f"{target.name}: {i} of {len(jobs)} pieces")
    whole = target.with_name(target.name + ".joined")
    with open(whole, "wb") as out:
        for p, _, _ in jobs:
            out.write(p.read_bytes())
    whole.replace(target)
    for p, _, _ in jobs:
        p.unlink()
    folder.rmdir()


def get_ready(name, tries=5):
    """Make sure one dataset is downloaded and opens, before any training starts."""
    from torchvision.datasets import STL10
    for attempt in range(tries):
        try:
            if name == "STL10" and not (DATA_FF / STL10.base_folder).exists():
                DATA_FF.mkdir(parents=True, exist_ok=True)
                fetch(STL10.url, DATA_FF / STL10.filename)
            cfg = base_cfg()
            for split in ("train", "test"):
                get_loader(name, None, cfg, split)
            log(f"{name}: ready")
            return
        except Exception as e:
            if attempt == tries - 1:
                raise
            log(f"{name}: {type(e).__name__}: {e}; trying again")
            time.sleep(WAIT)
