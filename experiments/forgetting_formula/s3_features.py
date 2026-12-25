"""Step 4a: extend the feature bank D:\\CAPSTONE\\grid12\\cache\\features to the 6 datasets.
Same format/logic as crossmodal_con/build_features.py (branch cross-modal-implementation).
Models: pre + theta_<d> for all 6 d. Existing files are never touched. theta_d on d's TEST split is
not extracted (never needed: no signal reads A's test split)."""
from __future__ import annotations
import time
import numpy as np
import pandas as pd
import torch
from common_ff import CKPT, FEAT, RES, all_datasets, base_cfg, get_loader, log, record_runtime
from src.common import load_clip, extract_image_features, extract_text_features, free_model

DEVICE = "cuda"


def per_template_text(model, tokenizer, classnames, templates):
    out = []
    with torch.no_grad():
        for c in classnames:
            tok = tokenizer([t.format(c) for t in templates]).to(DEVICE)
            e = model.encode_text(tok).float()
            e = e / e.norm(dim=-1, keepdim=True)
            out.append(e.cpu().numpy().astype(np.float32))
    return np.stack(out, 0)


def main():
    t0 = time.perf_counter()
    torch.manual_seed(0)
    np.random.seed(0)
    cfg = base_cfg()
    ds_all = all_datasets()
    FEAT.mkdir(parents=True, exist_ok=True)
    models = ["pre"] + [f"theta_{d}" for d in ds_all]
    man_path = RES / "features_manifest_new.csv"
    rows = pd.read_csv(man_path).to_dict("records") if man_path.exists() else []
    for m in models:
        todo = [(d, s) for d in ds_all for s in ("train", "test")
                if not (m == f"theta_{d}" and s == "test") and not (FEAT / f"{m}_{d}_{s}.npz").exists()]
        if not todo:
            continue
        ckpt = None if m == "pre" else str(CKPT / f"{m}.pt")
        model, preprocess, tokenizer = load_clip(ckpt, device=DEVICE, cfg=cfg)
        text_cache = {}
        for d, s in todo:
            t1 = time.perf_counter()
            loader, ids, classes = get_loader(d, preprocess, cfg, s)
            if d not in text_cache:
                T = extract_text_features(model, tokenizer, classes, cfg["prompts"], DEVICE)
                TT = per_template_text(model, tokenizer, classes, cfg["prompts"])
                proto = TT.mean(1)
                proto /= np.linalg.norm(proto, axis=1, keepdims=True)
                assert np.abs(proto - T).max() < 1e-4, "per-template mean != repo prototype"
                text_cache[d] = (T, TT)
            T, TT = text_cache[d]
            I, labels = extract_image_features(model, loader, DEVICE)
            out = FEAT / f"{m}_{d}_{s}.npz"
            tmp = FEAT / f"{m}_{d}_{s}.tmp.npz"
            np.savez(tmp, I=I.astype(np.float32), labels=labels.astype(np.int64), ids=np.array(ids),
                     T_templates=TT.astype(np.float32), T=T.astype(np.float32))
            tmp.replace(out)
            sec = time.perf_counter() - t1
            log(f"{m} {d} {s}: N={len(I)} C={len(T)} {sec:.1f}s")
            rows.append({"model": m, "dataset": d, "split": s, "n_images": len(I), "n_classes": len(T),
                         "file": str(out), "seconds": round(sec, 2)})
            pd.DataFrame(rows).to_csv(man_path, index=False)
        free_model(model)
        torch.cuda.empty_cache()
    record_runtime("s3_features", time.perf_counter() - t0)


if __name__ == "__main__":
    main()
