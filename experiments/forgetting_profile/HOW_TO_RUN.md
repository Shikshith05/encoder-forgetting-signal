# How to run the forgetting profile test

This tests whether our new method beats the base paper on five new datasets. The rules are locked in `prereg.md`.

Branch: `exp/forgetting-profile`. You need one NVIDIA GPU with at least 4 GB of memory, 30 GB of free disk and internet.

## On Kaggle (recommended)

Turn on a GPU (T4 x2) and Internet, and add these three cells.

```
%cd /tmp
!git clone -b exp/forgetting-profile https://github.com/Shikshith05/encoder-forgetting-signal.git
%cd /tmp/encoder-forgetting-signal/experiments/forgetting_profile
!pip install -q open_clip_torch==3.3.0 timm==1.0.22
%env FF_WORK=/tmp/work
!python run_profile.py --check
```

```
!python run_profile.py
```

```
!cp -r RESULTS.md RESULTS.csv results /kaggle/working/
!cd /kaggle/working && zip -r profile_results.zip RESULTS.md RESULTS.csv results
!cat RESULTS.md
```

- Use **Save Version > Save & Run All** once. It keeps running with the page closed.
- The first part only downloads data and prints `ready` for each of the 16 datasets. Dropped connections are retried.
- The results are in the version's **Output** tab as `profile_results.zip`.

## On another computer

```bash
git clone -b exp/forgetting-profile https://github.com/Shikshith05/encoder-forgetting-signal.git
cd encoder-forgetting-signal
pip install -r requirements.txt
cd experiments/forgetting_profile
python run_profile.py --check
python run_profile.py
```

## Good to know

- **Time:** about 2 hours on a Kaggle T4, plus up to about 45 minutes of downloads. The last test did 130 runs in 2 hours 15 minutes; this one has 110.
- **Downloads:** about 13 GB, automatic. The largest is Food101 (5 GB).
- **If it stops:** run the same command again in the same session. Finished runs are kept.

## What to send back

`RESULTS.md`, `RESULTS.csv` and the `results` folder. The script writes them by itself. Download and send all three, or:

```bash
git add RESULTS.md RESULTS.csv results
git commit -m "Results of the forgetting profile test"
git push origin exp/forgetting-profile
```

## Please do not change

The batch size, learning rates, seed, precision, datasets or `prereg.md`. **Send the results even if they say NOT SHOWN.**
