# CLIP Update Checker

The checker evaluates a proposed CLIP update on labeled old-task and new-task images. It compares nine image/text blends and a separately trained text-frozen checkpoint. Set a maximum old-task accuracy drop, a minimum new-task gain, and a limit on previously correct old-task images that can become incorrect. It chooses a candidate on validation images and checks that choice on held-out images.

## Install and open the app

Run from this folder. Use Python 3.13 with a build supported by PyTorch.

```sh
python3.13 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m streamlit run app.py --server.address 127.0.0.1 --server.port 8507 --browser.gatherUsageStats false
```

The run picker reads `runs/*/predictions.json`. Run a benchmark first if the picker is empty.

## Benchmark images

Download the benchmark files into `downloads/` using the names below.

| File | Source |
|---|---|
| `pets-images.tar.gz` | [Oxford-IIIT Pet images](https://www.robots.ox.ac.uk/~vgg/data/pets/data/images.tar.gz) |
| `pets-annotations.tar.gz` | [Oxford-IIIT Pet annotations](https://www.robots.ox.ac.uk/~vgg/data/pets/data/annotations.tar.gz) |
| `EuroSAT_RGB.zip` | [EuroSAT RGB archive](https://zenodo.org/records/7711810/files/EuroSAT_RGB.zip) |
| `OfficeHomeDataset_10072016.zip` | [Office-Home research dataset](https://hemanthdv.github.io/officehome-dataset/) |

```sh
.venv/bin/python prepare_data.py pets-eurosat
.venv/bin/python prepare_data.py office-home
```

If Oxford's image archive is slow, place the timm train and test Parquet files
in `downloads/mirror/pets-train.parquet` and `downloads/mirror/pets-test.parquet`,
and the TorchGeo archive in `downloads/mirror/EuroSAT.zip`. Keep Oxford's own
`pets-annotations.tar.gz` in `downloads/`, then run
`.venv/bin/python prepare_data.py pets-eurosat --mirror`. This route checks every
mirrored filename against Oxford's original split lists.
[Oxford-IIIT Pet mirror](https://huggingface.co/datasets/timm/oxford-iiit-pet/tree/main/data)
· [EuroSAT mirror](https://huggingface.co/datasets/torchgeo/eurosat)

## Run a benchmark

Quick local run with class-balanced caps on actual benchmark images:

```sh
.venv/bin/python benchmark.py --benchmark office-home --output runs/office-home-pilot --train-images 260 --eval-images 260 --batch-size 16 --prompt-count 1
.venv/bin/python benchmark.py --benchmark pets-eurosat --output runs/pets-eurosat-pilot --train-images 240 --eval-images 240 --batch-size 16 --prompt-count 1
```

Omit image caps for full split evaluation. To evaluate the original Phase I weight files, pass `--checkpoints /absolute/path/to/checkpoints` to the Pets → EuroSAT command and omit `--train-images` and `--prompt-count`. The local copies of the shared training code and prompt templates come from [the Phase I repository](https://github.com/Shikshith05/encoder-forgetting-signal). A reduced prompt count speeds up the exploratory pilot. Training with a smaller prompt set, smaller batches, a different device, or fewer images produces a new run. The model loader uses the QuickGELU variant and can take an existing OpenCLIP-format base file via `--weights /absolute/path/to/open_clip_model.safetensors`.

The Pets → EuroSAT benchmark uses the team's recorded training and test image indices. The validation set comes from examples outside both sets. The previously examined Phase I test data supports reproduction and exploratory comparison. Office-Home uses deterministic per-class 60/20/20 train/validation/test splits and includes both Product and Real World in evaluation. The reported held-out scores depend on the run, sample size and limits. Use fresh evaluation data for independent confirmation if you adjust the limits after inspecting test results.

The “broken predictions” percentage divides the number of correct-to-wrong changes by the number of examples that the old model predicted correctly. Old-task accuracy drop and new-task accuracy gain are paired percentage-point differences against the current checkpoint. This public-benchmark pilot measures classification under known old and new test sets. Both Office-Home domains share the same label set.
