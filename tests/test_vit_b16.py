"""The ViT-B/16 runner on made-up results: no training, no GPU, no downloads."""
import subprocess, sys, textwrap
from pathlib import Path

import pytest

pytest.importorskip("torch")
HERE = Path(__file__).resolve().parents[1] / "experiments" / "forgetting_profile" / "vit_b16"
HEAD = """
import os, sys, json
os.environ.update(FF_WORK=r"{tmp}/work", FF_OUT=r"{tmp}/out"); sys.path.insert(0, r"{here}")
from pathlib import Path
import numpy as np, pandas as pd
import run_b16 as b
tmp = Path(r"{tmp}"); b.OUT.mkdir(exist_ok=True); b.INPUT = tmp / "input"; b.POLL = .05
names = b.SOURCES; rng = np.random.default_rng(3)
per = lambda lo, hi: dict(zip(names, rng.uniform(lo, hi, len(names))))
stats = {{n: {{"zs_acc_X_train": z, "IIMM_X": i}} for (n, z), i in zip(per(5, 95).items(), per(.42, .55).values())}}
w = pd.DataFrame([r[:2] for r in b.ALL_RUNS], columns=["O", "N"]); w["cap"] = 2000; w["batch"] = 64
w["thA_zs_acc_A_train"] = w.O.map(per(60, 99)); w["pre_IIMM_B"] = w.N.map(lambda n: stats[n]["IIMM_X"])
w["pre_zs_acc_B_train"] = w.N.map(lambda n: stats[n]["zs_acc_X_train"])
def world(kind):
    if kind == "profile":
        for f in ("F_V", "F_L"):
            w[f] = (w.O.map(per(0, .3)) + w.N.map(per(0, .3))) * w.thA_zs_acc_A_train + rng.normal(0, 3, len(w))
    else:
        t = -70 + 250 * w.pre_IIMM_B + rng.normal(0, 3, len(w)); w["F_V"], w["F_L"] = t * .7, t * .3
    w["total"] = w.F_V + w.F_L; w["A_pp"] = 90.; w["A_ff"] = 90 - w.total
def put(o, n=None):
    f = b.PARTS / o; f.mkdir(parents=True, exist_ok=True); g = w[w.O == o].head(n or 99); g.to_csv(f / "runs.csv", index=False)
    (f / "environment.json").write_text(json.dumps([{{"started": "2026", "gpu": "T4", "torch": "2", "open_clip": "3"}}]))
(b.OUT / "pretrained_stats.json").write_text(json.dumps(stats))
"""


def run(code, tmp_path):
    r = subprocess.run([sys.executable, "-c", HEAD.format(tmp=tmp_path.as_posix(), here=HERE) + textwrap.dedent(code)],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
    return r.stdout


def test_runs_are_those_of_the_first_model(tmp_path):
    run("""
    assert len(b.ALL_RUNS) == len(set(b.ALL_RUNS)) == 508 and len(b.KNOWN_PAIRS) == 220 and len(b.SOURCES) == 25
    c = pd.read_csv(b.HERE.parent / "confirm" / "results" / "runs.csv")
    assert set(zip(c.O, c.N)) == {r[:2] for r in b.rp.run_list()} and set(b.nt.CLASSES) == set(b.SOURCES)
    a, c = b.rp_base_cfg(), b.config(); assert a["model"].pop("name") == "ViT-B-32" and c["model"].pop("name") == "ViT-B-16" and a == c
    """, tmp_path)


def test_no_training_version_is_the_same_formula(tmp_path):
    """On the ViT-B/32 runs it must give the numbers already saved there."""
    run("""
    C = b.nt.CONFIRM; k = pd.read_csv(C / "known_runs.csv"); s = {}
    for f in (C.parent.parent / "forgetting_formula/results_final", C.parent / "results", C / "results"):
        s.update(json.loads((f / "pretrained_stats.json").read_text()))
    F = b.nt.features(s); new = pd.read_csv(C / "results" / "runs.csv")
    t = b.nt.predict(b.nt.fit(k, F), new, F, b.rp.NEW); saved = pd.read_csv(C / "no_training" / "predictions.csv")
    for c in ("pF_V", "pF_L", "iimm", "iimm_info"): assert np.allclose(t[c], saved[c]), c
    r = b.nt.score(t, b.rp.compare); assert round(r["error"]["ours"], 2) == 10.58 and r["against_iimm"]["passes"] and not r["encoder"]["passes"]
    """, tmp_path)


@pytest.mark.parametrize("kind, verdict", [("profile", "BEATS THE BASE PAPER"), ("iimm", "NOT SHOWN")])
def test_verdicts(tmp_path, kind, verdict):
    run(f"""
    world("{kind}"); [put(o) for o in names]
    assert b.write_results(); text = (b.OUT / "RESULTS.md").read_text(encoding="utf-8")
    assert "How much is forgotten: {verdict}" in text and "252 predicted" in text and "ViT-B/16" in text and "No-training version" in text
    assert len(pd.read_csv(b.OUT / "all_runs.csv")) == 508 and (b.OUT / "prereg.md").exists()
    w.loc[w.O == "MNIST", "batch"] = 32; put("MNIST")
    try: b.write_results(); raise SystemExit("accepted batch 32")
    except RuntimeError: pass
    """, tmp_path)


def test_two_gpus_crash_and_live_results(tmp_path):
    out = run("""
    world("profile"); starts = []
    class Fake:
        def __init__(self, o): self.o, self.n, self.returncode, self.crash = o, 0, None, o == "SVHN" and "SVHN" not in [s[0] for s in starts]
        def poll(self):
            self.n += 9; put(self.o, self.n)
            if self.crash: self.returncode = 1
            elif self.n >= (w.O == self.o).sum(): self.returncode = 0
            return self.returncode
    def launch(o, g): p = Fake(o); starts.append((o, g)); (b.OUT / "logs" / f"{o}.log").write_text("boom"); return p
    b.launch = launch; assert b.run_all([0, 1]) == []
    assert len(starts) == 26 and {g for _, g in starts} == {0, 1} and len(b.finished()) == 508
    text = (b.OUT / "RESULTS.md").read_text(encoding="utf-8"); assert "no verdict yet" in text and "BEATS" not in text
    assert b.write_results(); log = (b.OUT / "progress.log").read_text(encoding="utf-8")
    assert log.count(" lost ") == 508 and "h left" in log and "boom" in log
    """, tmp_path)
    assert "508/508" in out


def test_time_limit_and_continuing(tmp_path):
    run("""
    import shutil
    world("profile"); put("MNIST"); put("DTD", 5); b.write_results()
    n = len(b.finished()); shutil.copytree(b.OUT, b.INPUT / "earlier"); shutil.rmtree(b.OUT); b.OUT.mkdir()
    old = b.INPUT / "b32"; old.mkdir(); w.assign(model="ViT-B-32").to_csv(old / "all_runs.csv", index=False)
    b.continue_earlier(); assert len(b.finished()) == n and (b.OUT / "pretrained_stats.json").exists()
    b.HOURS = 0; b.launch = lambda *a: 1 / 0; assert b.run_all([0]) == [] and len(b.finished()) == n
    """, tmp_path)


def test_one_job_through_the_real_loop(tmp_path):
    """The unchanged training loop, with training itself replaced: right model, right folders, finished runs skipped."""
    run("""
    import torch, s2_pairs as s2, src.common as sc, src.swap_shapley
    seen = []; e = b.engine
    (e.G12 / "ckpt").mkdir(parents=True); (e.G12 / "ckpt" / "theta_DTD.pt").write_bytes(b"ViT-B/32 model, must not be used")
    class M:
        def cpu(self): return self
        def to(self, d): return self
        def state_dict(self): return {"w": torch.zeros(1)}
    def load(ck, device, cfg): assert cfg["model"]["name"] == "ViT-B-16"; seen.append(ck); return M(), None, None
    sc.load_clip = load; torch.cuda.get_device_name = lambda i: "fake"; torch.cuda.empty_cache = lambda: None
    e.stats = lambda m, t, p, n, c: {"zs_acc_X_train": 50., "S_intra_X": .5, "IIMM_X": .5}
    def train(ck, n, lr, cfg, tag):
        assert cfg["model"]["name"] == "ViT-B-16" and lr == (1e-5 if ck is None else 3e-5); seen.append((ck, n))
        return (M(), None, {"train_seconds": 1.}, 64, 32)
    s2.train_with_retry = train; r = np.random.default_rng(0)
    s2.test_features = lambda *a: (r.normal(size=(20, 4)), r.normal(size=(3, 4)), np.arange(20) % 3, [str(i) for i in range(20)])
    put_first = w[w.O == "DTD"].head(4).assign(total=1., F_V=1., F_L=0.); (b.PARTS / "DTD").mkdir(parents=True); put_first.to_csv(b.PARTS / "DTD" / "runs.csv", index=False)
    b.START = __import__("time").time(); b.job("DTD"); d = b.finished()
    assert len(d) == (w.O == "DTD").sum() and not any("b16_ckpt" not in str(c) for c in seen if isinstance(c, str))
    assert len([s for s in seen if isinstance(s, tuple)]) == len(d) - 4 + 1 and not list(e.TMP_CKPT.glob("*.pt"))
    b.HOURS = 0; b.job("MNIST"); assert len(b.finished()) == len(d)
    """, tmp_path)
