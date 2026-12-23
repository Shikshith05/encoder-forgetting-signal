# Swap-probe forecast

Copy `experiments/` and `tests/` into a new branch cut from `main`.

```bash
python -m pytest -q tests/test_swap_forecast.py            # no GPU
python -m experiments.swap_forecast.run --out runs/stage1  # 24 runs, resumable
python -m experiments.swap_forecast.evaluate --dev runs/stage1
python -m experiments.swap_forecast.run --stage held-out --seeds 0 1 2 --out runs/stage2
python -m experiments.swap_forecast.evaluate --dev runs/stage1 --held-out runs/stage2
```

Smoke-test the runner first, in its own folder: `--out runs/smoke --lrs 3e-5 --steps 20 --source-steps 4`.

`audit_existing.py` recomputes the 12-pair diagnosis from two CSVs on `exp/early-probe-fp32`.

**Status.** The scoring code is tested. `run.py` was smoke-tested on a 4 GB T1200 (torch 2.6.0+cu124, open_clip 4.2.2):
three full-size 20-update runs, plus the other nine directions at both rates with 128 images and 3 updates. No Stage 1 run has been made.
