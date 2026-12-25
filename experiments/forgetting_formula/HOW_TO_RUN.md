# How to run the final test

This tests whether our formula beats the base paper on five new datasets. The earlier 16 pairs are finished
(`RESULTS.md`), so you do not need `run_remaining.py` again.

Branch: `exp/forgetting-formula`. You need one NVIDIA GPU with at least 4 GB of memory, 16 GB of free disk and internet.

```bash
git clone -b exp/forgetting-formula https://github.com/Shikshith05/encoder-forgetting-signal.git
cd encoder-forgetting-signal
pip install -r requirements.txt
cd experiments/forgetting_formula
python final_test.py --check    # shows what is ready; trains nothing
python final_test.py            # runs everything
```

**On Kaggle (recommended):** turn on a GPU and Internet, put `!` before each command and use `%cd` for the two `cd`
lines. Kaggle already has PyTorch, so replace the requirements line with
`!pip install open_clip_torch==3.3.0 timm==1.0.22`. Use **Save Version > Save & Run All** so it keeps running with the
page closed.

- **Time:** about 3 hours on a Kaggle T4 plus downloads, estimated from the last run. A 4 GB laptop GPU would need more than a day.
- **Downloads:** about 6 GB, automatic. The largest is FGVC-Aircraft (2.8 GB).
- **If it stops:** run the same command again in the same folder. Finished runs are kept.

## What to send back

The script writes `FINAL_RESULTS.md` (verdict and tables) and `FINAL_RESULTS.csv` (one row per run) by itself. Push them
with the `results_final` folder, or download and send all three.

```bash
git add FINAL_RESULTS.md FINAL_RESULTS.csv results_final
git commit -m "Results of the final formula test"
git push origin exp/forgetting-formula
```

## Please do not change

The batch size, learning rates, seed, precision, datasets, `prereg_final.md` or `final_frozen.json`. They were fixed
before the run so the test is fair. **Send the results even if the verdict is NOT SHOWN.**
