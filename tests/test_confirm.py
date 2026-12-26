"""Run list, data preparation, time limit, continuing and verdict of the confirmation test, on made-up data."""
import io, subprocess, sys, textwrap
from pathlib import Path

import pytest

pytest.importorskip("torch")
HERE = Path(__file__).resolve().parents[1] / "experiments" / "forgetting_profile" / "confirm"


def run(code, tmp_path):
    """In a separate process, because the runner changes the settings of the first test."""
    head = f"""
import os, sys; os.environ["FF_WORK"] = r"{tmp_path / 'work'}"; sys.path.insert(0, r"{HERE}")
from pathlib import Path
import numpy as np, pandas as pd
import run_confirm as rc
tmp = Path(r"{tmp_path}"); rc.setup(); rp = rc.rp; rp.HERE = tmp; rp.OUT = tmp / "results"
"""
    r = subprocess.run([sys.executable, "-c", head + textwrap.dedent(code)], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    return r.stdout


def test_run_list_and_known_runs(tmp_path):
    run("""
    runs = rp.run_list(); k = pd.read_csv(rc.HERE / "known_runs.csv")
    assert len(runs) == len(set(runs)) == 288 and len(rp.NEW) == 9 and len(rp.KNOWN) == 16
    assert not set(rp.NEW) & set(rp.KNOWN) and set(k.O) == set(k.N) == set(rp.KNOWN)
    assert len(k) == 220 and not k.duplicated(["O", "N"]).any()
    old = pd.read_csv(rc.HERE.parent / "known_runs.csv")
    assert np.allclose(k.total[:110], old.total)
    """, tmp_path)


def test_images_are_the_usual_choice(tmp_path):
    pytest.importorskip("pyarrow")
    run("""
    import io, pyarrow as pa, pyarrow.parquet as pq, common_ff
    from PIL import Image
    def png(i):
        b = io.BytesIO(); Image.fromarray(np.full((4, 4), i % 251, "uint8")).save(b, "PNG"); return b.getvalue()
    N = 2500
    rc.data.INFO["X"] = {"kind": "parquet", "classes": list("abcdefg"), "splits": {"test": {"rows": N, "files": [{"n": 0}, {"n": 1}]}}}
    def fake(f, target):
        ids = range(0, 1300) if f["n"] == 0 else range(1300, N)
        pq.write_table(pa.table({"image": [{"bytes": png(i), "path": None} for i in ids], "label": [i % 7 for i in ids]}), target)
    rc.data.download = fake
    common_ff.EXTRA["X"] = rc.data.loader_for("X")
    cfg = common_ff.base_cfg(); cfg["data"]["num_workers"] = 0
    to = lambda im: np.asarray(im)[0, 0, 0].astype("int64")
    for _ in range(2):
        loader, ids, classes = common_ff.get_loader("X", to, cfg, "test")
        x = np.concatenate([b[0].numpy() for b in loader]); y = np.concatenate([b[1].numpy() for b in loader])
        i = np.array([int(s.split("_")[1]) for s in ids])
        assert len(i) == len(set(i)) == 2000 and (x == i % 251).all() and (y == i % 7).all() and classes == list("abcdefg")
    assert not list((common_ff.DATA_FF / "confirm").glob("*.parquet"))
    """, tmp_path)


def test_damaged_download_is_removed(tmp_path):
    run("""
    def bad(url, target, piece): target.write_bytes(b"x")
    rc.data.fetch = bad
    try: rc.data.download({"url": "", "sha256": "0"}, tmp / "f"); raise SystemExit("accepted")
    except RuntimeError: assert not (tmp / "f").exists()
    """, tmp_path)


def test_time_limit_and_continuing(tmp_path):
    run("""
    import s2_pairs as s2
    calls = []; s2.train_with_retry = lambda *a, **k: calls.append(1)
    rc.HOURS = 1; rc.limit_time(); s2.train_with_retry()
    rc.HOURS = 0; stopped = False
    try: s2.train_with_retry()
    except rc.TimeUp: stopped = True
    assert stopped and len(calls) == 1
    rc.INPUT = tmp / "input"
    for name, rows in (("first_test", [("Food101", "MNIST")]), ("short", [("CUB200", "MNIST")]),
                       ("long", [("CUB200", "MNIST"), ("MNIST", "CUB200")])):
        (rc.INPUT / name / "results").mkdir(parents=True)
        pd.DataFrame(rows, columns=["O", "N"]).to_csv(rc.INPUT / name / "results" / "runs.csv", index=False)
    rc.continue_earlier()
    assert len(pd.read_csv(rp.OUT / "runs.csv")) == 2
    """, tmp_path)


@pytest.mark.parametrize("world, verdict", [("profile", "BEATS THE BASE PAPER"), ("iimm", "NOT SHOWN")])
def test_results_file(tmp_path, world, verdict):
    run(f"""
    names = rp.KNOWN + rp.NEW; rng = np.random.default_rng(3)
    d = pd.DataFrame([(o, n) for o in names for n in names if o != n], columns=["O", "N"])
    per = lambda lo, hi: dict(zip(names, rng.uniform(lo, hi, len(names))))
    d["thA_zs_acc_A_train"] = d.O.map(per(60, 99)); d["pre_IIMM_B"] = d.N.map(per(.42, .55)); d["pre_zs_acc_B_train"] = d.N.map(per(5, 95))
    if "{world}" == "profile":
        for f in ("F_V", "F_L"):
            d[f] = (d.O.map(per(0, .3)) + d.N.map(per(0, .3))) * d.thA_zs_acc_A_train + rng.normal(0, 4, len(d))
    else:
        t = -70 + 250 * d.pre_IIMM_B + rng.normal(0, 4, len(d)); d["F_V"], d["F_L"] = t * .7, t * .3
    d["total"] = d.F_V + d.F_L; d["A_pp"] = 90.; d["A_ff"] = 90 - d.total
    a, b = d.O.isin(rp.NEW), d.N.isin(rp.NEW)
    d[~a & ~b].to_csv(tmp / "known_runs.csv", index=False); rp.OUT.mkdir(); d[a ^ b].to_csv(rp.OUT / "runs.csv", index=False)
    rp.write_results(); text = (tmp / "RESULTS.md").read_text(encoding="utf-8")
    assert "How much is forgotten: {verdict}" in text and "252 predicted" in text and "second test" in text and "288 of 288" in text
    """, tmp_path)
