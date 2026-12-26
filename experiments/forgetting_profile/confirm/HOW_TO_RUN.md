# How to run the confirmation test on Kaggle

The rules are locked in `prereg.md`. Turn on **GPU T4 x2** and **Internet**, and add these three cells.

```
%cd /tmp
!git clone -b exp/forgetting-profile https://github.com/Shikshith05/encoder-forgetting-signal.git
%cd /tmp/encoder-forgetting-signal/experiments/forgetting_profile/confirm
!pip install -q open_clip_torch==3.3.0 timm==1.0.22 pyarrow
%env FF_WORK=/tmp/work
!python run_confirm.py --check
```

```
!python run_confirm.py
```

```
!cp -r RESULTS.md RESULTS.csv results /kaggle/working/
!cd /kaggle/working && zip -r confirm_results.zip RESULTS.md RESULTS.csv results
!cat RESULTS.md
```

Then **Save Version > Save & Run All** once. You can close the laptop.

- **Time:** about 7 to 8 hours: up to 1 hour of downloads, then 288 runs.
- **If it stops early:** it stops by itself after 10.5 hours and keeps the finished runs. In the notebook choose
  **Add Input > Your Work**, add this notebook's output, and save a new version. It continues where it stopped.
- **Send back:** `confirm_results.zip` from the **Output** tab, also if it says NOT SHOWN.
- **Do not change** the batch size, learning rates, seed, precision, datasets or `prereg.md`.
