"""Step 3: ground truth for the 18 test pairs, EXACT grid12 protocol (logic of D:\\CAPSTONE\\grid12\\grid12.py).

Source models theta_<new A> (lr 1e-5) saved to D:\\CAPSTONE\\grid12\\ckpt; pairs at lr 3e-5, batch 64
(OOM -> 32 retry, as grid12), 1 epoch, logit scale frozen (config). Repo train_model + swap_from_features.
Resumable: existing checkpoints and finished pairs are skipped; results saved after every pair.
"""
from __future__ import annotations
import copy, json, sys, time
import numpy as np
import pandas as pd
from common_ff import (CKPT, G12_CACHE, FF_CACHE, FF_PREDS, RES, OLD, all_datasets, new_datasets,
                       base_cfg, get_loader, log, record_runtime)
from src.common import load_clip, extract_image_features, extract_text_features, free_model
from src.finetune import train_model, seed_everything
from src.swap_shapley import swap_from_features

LR_SOURCE, LR_PAIR, DEVICE = 1e-5, 3e-5, "cuda"
EVAL_PREPROCESS = None


def cfg_with(base, lr, batch):
    cfg = copy.deepcopy(base)
    cfg["finetune"]["lr"] = lr
    cfg["finetune"]["batch_size"] = batch
    return cfg


def train_with_retry(start_ckpt, dataset, lr, base, tag):
    import torch
    for batch in (64, 32):
        cfg = cfg_with(base, lr, batch)
        model = None
        try:
            seed_everything(0)
            model, preprocess, tokenizer = load_clip(start_ckpt, device=DEVICE, cfg=cfg)
            loader, _ids, classes = get_loader(dataset, preprocess, cfg, "train")
            steps = len(loader)
            log(f"train {tag}: {dataset} train ({len(loader.dataset)} imgs), lr={lr}, batch={batch}, steps={steps}")
            stats = train_model(model, loader, tokenizer, classes, cfg["prompts"], cfg, DEVICE)
            return model, tokenizer, stats, batch, steps
        except torch.cuda.OutOfMemoryError:
            log(f"CUDA OOM in {tag} at batch {batch}")
            if model is not None:
                free_model(model)
                model = None
            torch.cuda.empty_cache()
            if batch == 32:
                raise
    raise RuntimeError("unreachable")


def test_features(model, preprocess, tokenizer, dataset, cfg):
    loader, ids, classes = get_loader(dataset, preprocess, cfg, "test")
    I, labels = extract_image_features(model, loader, DEVICE)
    T = extract_text_features(model, tokenizer, classes, cfg["prompts"], DEVICE)
    return I, T, labels, ids


def record_environment(origin):
    import open_clip, torch
    p = RES / "environment.json"
    sessions = json.loads(p.read_text()) if p.exists() else []
    sessions.append({"started": time.strftime("%Y-%m-%d %H:%M:%S"), "gpu": torch.cuda.get_device_name(0),
                     "python": sys.version.split()[0], "torch": torch.__version__,
                     "open_clip": open_clip.__version__, "source_models": origin})
    p.write_text(json.dumps(sessions, indent=2))


def step_sources(base):
    import torch
    meta_path = RES / "source_runs.json"
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    CKPT.mkdir(parents=True, exist_ok=True)
    origin = {}
    for o in all_datasets():   # any source model that is not on this machine is retrained with the same settings
        ck = CKPT / f"theta_{o}.pt"
        if ck.exists():
            log(f"source {o}: reusing {ck.name}")
            origin[o] = "reused"
            continue
        origin[o] = "trained in this session"
        model, _tok, stats, batch, steps = train_with_retry(None, o, LR_SOURCE, base, f"theta_{o}")
        model.cpu()
        tmp = ck.with_suffix(".pt.tmp")
        torch.save(model.state_dict(), tmp)
        tmp.replace(ck)
        free_model(model)
        torch.cuda.empty_cache()
        meta[o] = {"lr": LR_SOURCE, "batch": batch, "steps": steps, **stats}
        meta_path.write_text(json.dumps(meta, indent=2))
        log(f"source {o}: saved, {stats['train_seconds']:.1f}s, batch={batch}")
    record_environment(origin)


def step_pairs(base):
    import torch
    news = new_datasets()
    ds_all = all_datasets()
    pairs = [(a, b) for a in ds_all for b in ds_all if a != b and (a in news or b in news)]
    assert len(pairs) == 18
    csv_path = RES / "test_pairs_results.csv"
    rows = pd.read_csv(csv_path).to_dict("records") if csv_path.exists() else []
    done = {(r["O"], r["N"]) for r in rows}
    FF_CACHE.mkdir(parents=True, exist_ok=True)
    FF_PREDS.mkdir(parents=True, exist_ok=True)
    thr = float(base["confidence"]["confident_wrong_threshold"])
    scale = float(base["model"]["logit_scale"])
    assert scale == 100.0 and thr == 0.9
    for o in ds_all:
        todo = [n for (a, n) in pairs if a == o and (a, n) not in done]
        if not todo:
            continue
        ck = str(CKPT / f"theta_{o}.pt")
        cache_file = (G12_CACHE if o in OLD else FF_CACHE) / f"p_{o}.npz"
        if cache_file.exists():
            z = np.load(cache_file, allow_pickle=False)
            I_p, T_p, labels, ids = z["I"], z["T"], z["labels"], list(z["ids"])
        else:
            cache_file.parent.mkdir(parents=True, exist_ok=True)
            model, preprocess, tokenizer = load_clip(ck, device=DEVICE, cfg=base)
            I_p, T_p, labels, ids = test_features(model, preprocess, tokenizer, o, base)
            free_model(model)
            torch.cuda.empty_cache()
            np.savez(cache_file, I=I_p, T=T_p, labels=labels, ids=np.array(ids))
        log(f"pairs: theta_{o} features on {o} test: I{I_p.shape} T{T_p.shape}")
        for n in todo:
            model, tokenizer, stats, batch, steps = train_with_retry(ck, n, LR_PAIR, base, f"{o}->{n}")
            I_f, T_f, labels_f, ids_f = test_features(model, EVAL_PREPROCESS, tokenizer, o, base)
            free_model(model)
            torch.cuda.empty_cache()
            if not (np.array_equal(labels, labels_f) and list(ids) == list(ids_f)):
                raise RuntimeError(f"{o}->{n}: test image order differs")
            row, preds = swap_from_features(I_p, I_f, T_p, T_f, labels, f"{o}->{n}",
                                            ids, scale=scale, threshold=thr)
            rows.append({"O": o, "N": n, **row, "steps": steps, "train_seconds": stats["train_seconds"],
                         "batch": batch, "batch_note": "batch=32" if batch == 32 else "",
                         "peak_gpu_memory_gb": stats["peak_gpu_memory_gb"],
                         "train_loss": stats["train_loss"], "lr": LR_PAIR})
            pd.DataFrame(rows).to_csv(csv_path, index=False)
            preds.to_csv(FF_PREDS / f"preds_{o}_{n}.csv", index=False)
            log(f"pair {o}->{n}: total={row['total']:.2f} A_pp={row['A_pp']:.2f} A_ff={row['A_ff']:.2f} "
                f"steps={steps} ({stats['train_seconds']:.0f}s, batch={batch})")


def main():
    global EVAL_PREPROCESS
    import torch
    if not torch.cuda.is_available():
        raise SystemExit("CUDA not available; stopping.")
    t0 = time.perf_counter()
    base = base_cfg()
    log(f"GPU: {torch.cuda.get_device_name(0)}; new datasets {new_datasets()}")
    m, EVAL_PREPROCESS, _ = load_clip(None, device="cpu", cfg=base)
    del m
    step_sources(base)
    step_pairs(base)
    record_runtime("s2_pairs", time.perf_counter() - t0)


if __name__ == "__main__":
    main()
