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

**Status.** The scoring code is tested. `run.py` has only been syntax-checked: it was written without PyTorch or a GPU.
Decide and commit `prereg.md` before running.
