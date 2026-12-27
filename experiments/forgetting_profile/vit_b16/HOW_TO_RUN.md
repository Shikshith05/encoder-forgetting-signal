# How to run the ViT-B/16 test on Kaggle

The rules are locked in `prereg.md`. New notebook, then turn on **GPU T4 x2** and **Internet**. Add these two cells.

```
%cd /tmp
!git clone -b exp/vit-b16-test https://github.com/Shikshith05/encoder-forgetting-signal.git
%cd /tmp/encoder-forgetting-signal/experiments/forgetting_profile/vit_b16
!pip install -q open_clip_torch==3.3.0 timm==1.0.22 pyarrow
%env FF_WORK=/tmp/work
!python run_b16.py --check
```

```
!python run_b16.py
```

The first cell must say `[ok]` twice and `found 2`. Then **Save Version > Save & Run All** once. You can close the laptop.

- **Time:** roughly 8 to 11 hours for 508 runs. This is an estimate; the log shows the time left after each run.
- **During the run** the log shows every finished run, and `RESULTS.md`, `all_runs.csv` and `progress.log` are kept up to date in
  `/kaggle/working/b16_results`. The verdicts appear only when all 508 runs are finished.
- **If it does not finish:** it stops by itself after 10.5 hours and keeps the finished runs. In the notebook choose
  **Add Input > Your Work**, add this notebook's output, and save a new version. It continues where it stopped.
- **Send back:** `b16_results.zip` from the **Output** tab, whatever the result.
- **Do not change** the batch size, learning rates, seed, precision, datasets or `prereg.md`.
