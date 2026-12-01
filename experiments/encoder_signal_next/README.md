# Encoder signal confirmation grid

The [preregistration](prereg.md) freezes the four benchmarks, short adaptation protocol, two primary signals, control models and two-candidate correction. The target is the signed vision-minus-text Shapley difference in old-task top-1 percentage points. The finite one-batch loss response is available before the first optimizer update. The margin probe reads the checkpoint after one update. CKA uses the fully adapted weights and is diagnostic.

[Grid runner](grid.py) obtains Shapley labels with the repository swap implementation and builds predictor inputs from training data. [Evaluator](evaluate.py) tests 36 registered directions and uses [joint vertex resampling](statistics.py), keeping the three seeds linked to each direction. Raw results are local. For the outcome and scope see [Findings](findings.md).

## Reproduce

Install the repository requirements and PyArrow. Put these files in `.run/data` from the research branch root.

- [CIFAR-10](https://huggingface.co/datasets/uoft-cs/cifar10/tree/main/plain_text) official train/test mirror as `cifar-train.parquet` and `cifar-test.parquet`. Index in mirror row order.
- [KMNIST](https://github.com/rois-codh/kmnist) official archives. Decompress the four IDX files into `KMNIST/raw/`.
- [USPS](https://docs.pytorch.org/vision/main/_modules/torchvision/datasets/usps.html) official torchvision-format archives `usps.bz2` and `usps.t.bz2`.
- [UCMerced Land Use](https://huggingface.co/datasets/torchgeo/ucmerced/tree/9b6b32f) via TorchGeo. Extract `UCMerced_LandUse/Images/`.

```sh
mkdir -p .run
git fetch origin cross-modal-implementation
git show 274f65fd87a2d6485b13b0bc35e29c8834203eb5:experiments/crossmodal_con/pair_parameters.csv > .run/development.csv
python -m experiments.encoder_signal_next.grid --data .run/data --weights /path/to/open_clip_model.safetensors --output .run/confirmation --device mps
MPLBACKEND=Agg python -m experiments.encoder_signal_next.evaluate --run .run/confirmation --development .run/development.csv --output .run/confirmation/analysis.json
```

Use OpenAI ViT-B/32 OpenCLIP-format weights. The recorded Mac environment used PyTorch 2.15.0, OpenCLIP 4.2.2, and torchvision 0.29.2. The grid saves the feature, split and pair rows inside the specified ignored output directory. It skips completed pair files if restarted with the same manifest and inputs. Use a fresh directory for a different experiment.

The data SHA-256 values below identify the mirror bytes used in this run. For KMNIST and USPS, the official torchvision archive MD5 values were verified.

| Archive | SHA-256 |
|---|---|
| CIFAR-10 train | `8428b53a88a11ac374111006708df51469e315a22ac6d66470afd9c78d2ae883` |
| CIFAR-10 test | `841389e6f2d64f28bf17310e430aebac20ec3ba611a3c5e231dc93c645ce84de` |
| UCMerced | `06c539ef28703a58fb07bd2837991ac7c48b813b00bb12ac197efd813a18daeb` |
