# How to run the remaining 16 pairs

Branch: `exp/forgetting-formula`. You need one NVIDIA GPU with at least 4 GB of memory, 20 GB of free disk and internet.

```bash
git clone -b exp/forgetting-formula https://github.com/Shikshith05/encoder-forgetting-signal.git
cd encoder-forgetting-signal
pip install -r requirements.txt
cd experiments/forgetting_formula
python run_remaining.py --check    # shows what is ready; trains nothing
python run_remaining.py            # runs everything
```

If `--check` says no GPU was found, install the CUDA build of PyTorch from pytorch.org first.

**On Kaggle:** turn on a GPU and Internet, put `!` before each command and use `%cd` for the two `cd` lines. Use
**Save Version > Save & Run All** so it keeps running with the page closed. Kaggle already
has PyTorch, so replace the requirements line with `!pip install open_clip_torch==3.3.0 timm==1.0.22`.

- **Time:** about 7 hours on Shikshith's T1200 laptop GPU with the trained source models, about 9.5 without them, plus downloads. We have
  not timed other GPUs.
- **If it stops:** run the same command again in the same folder. Finished pairs are kept. Progress is in `chain.log`.
- **Optional:** to reuse the six trained source models (3.6 GB), ask Shikshith for the `ckpt` folder and put it at
  `experiments/forgetting_formula/work/ckpt/`. Without it they are retrained with the same settings. Either is fine;
  the results file records which was used.

## What to send back

The run writes these two files in this folder by itself:

- `RESULTS.md`: verdicts and tables, easy to read
- `RESULTS.csv`: one row per pair

Commit them with the `results/` folder, `analysis.md`, `pair_parameters_30.csv` and `chain.log`, and push to
`exp/forgetting-formula`. If you cannot push (for example from Kaggle), download and send those files.

```bash
git add RESULTS.md RESULTS.csv results analysis.md pair_parameters_30.csv chain.log
git commit -m "Results for the 16 remaining pairs"
git push origin exp/forgetting-formula
```

## Please do not change

The batch size, learning rates, seed, precision, `prereg.md`, `prereg_encoder.md` or `encoder_frozen.json`. They were
fixed before the run so the test is fair. **Send the results even if the verdict is NOT SHOWN or NO-WIN:** a negative
result still counts.
