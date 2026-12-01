# Encoder-specific forgetting signals

Can a locked early signal predict whether the image or text encoder contributes more to old-task accuracy loss when CLIP learns a new dataset? This branch extends the existing B2-FP32 experiment with a dataset-disjoint feasibility block and evaluates one new early signal and a post-training diagnostic.

- [Preregistration](prereg.md) gives the formulas, split indices, locked dominance rule, outcome hierarchy, and limits on the claims.
- [Runner](run.py) reuses the inherited FP32 optimizer loop, the common feature extractor, and the exact four-hybrid Shapley implementation. It calculates the early probe before full adaptation. The one-batch loss response takes one temporary new-gradient step per tower and measures old training loss in nats. CKA drift uses reserved training-dataset images and pair-aligned text prompts after full adaptation.
- [Analysis](analyze.py) adds a train-only Fréchet-gap control and summarizes dominance metrics by source, target and delete-domain subset. Confidence bounds resample paired old-test predictions within one pair.

## Run

From the repository root, install the repository's requirements. Obtain the OpenAI ViT-B/32 OpenCLIP safetensors weights and download the official [MNIST](https://docs.pytorch.org/vision/main/generated/torchvision.datasets.MNIST.html) and [Fashion-MNIST](https://github.com/zalandoresearch/fashion-mnist) releases. Torchvision expects each dataset's decompressed IDX files under `.run/data/<dataset>/raw/`. The runner uses `download=False` to avoid modifying data while an experiment is running.

```sh
mkdir -p .run
git fetch origin cross-modal-implementation
git show 274f65fd87a2d6485b13b0bc35e29c8834203eb5:experiments/crossmodal_con/pair_parameters.csv > .run/development.csv
python -m experiments.encoder_specific_signal_methods.run --data .run/data --weights /path/to/open_clip_model.safetensors --output .run/feasibility-seed0 --device cuda
python -m experiments.encoder_specific_signal_methods.analyze --run .run/feasibility-seed0 --development .run/development.csv
```

On macOS select `--device mps`. In case of insufficient GPU memory run with `--accum 4` and a new output path, keeping that mode for both directions. The loader converts grayscale benchmark images to RGB for CLIP. The supplied safetensors must be the OpenAI checkpoint, and the manifest records its SHA-256, library versions and split indices.

Raw data, features, score rows, and analyses stay under ignored `.run/`. The run produces `manifest.json`, `initial_features.json` (pretrained, train-only inputs), `gap_features.npz`, and `targets_and_scores.json` (saved after each direction). Analysis adds `analysis.json`. The new results are summarized in [Findings](findings.md).
