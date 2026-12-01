# CLIP Retention Lab

Train a CLIP update for a new image-classification task while preserving the decisions for registered old tasks. Compare the update with unrestricted training, text freezing, joint distillation, and keeping the current classifier. Inspect all four image/text swaps, export the adapter, add another task, and classify real images.

## Launch locally

Use Python 3.11–3.13 and install the project dependencies.

```sh
python -m venv .venv
source .venv/bin/activate
pip install -r retention-requirements.txt
python -m streamlit run clip_retention/app.py --server.address 127.0.0.1 --server.port 8501
```

The **Benchmark demo** opens without weights or datasets. For training and prediction, download the pinned OpenAI ViT-B/32 QuickGELU OpenCLIP-format file and enter its local path in the app sidebar. The SHA-256 is `e6d1bd7789aa45192b3bf90570a789b478bae1b74ebcce7eddd908e83a2b7c31`. The benchmark used PyTorch 2.15.0, OpenCLIP 4.2.2, 224px frozen image inference on MPS, and FP32 CPU adapter fitting. The app also supports CPU or CUDA feature extraction. [Download the OpenCLIP-format weights](https://huggingface.co/timm/vit_base_patch32_clip_224.openai/blob/a6f597a30f7b82c51704746581f9a4e41421e878/open_clip_model.safetensors)

Each task folder uses this layout. Name class folders with words that describe the images. The program uses these names to make one text prompt per class.

```text
old_task/
  train/cat/…
  train/dog/…
  test/cat/…
  test/dog/…
new_task/
  train/forest/…
  train/river/…
  test/forest/…
  test/river/…
```

1. Open **Train an update**, enter both folders, and compare all five methods on their separate test sets. The local check rejects exact byte duplicates across fit and test folders.
2. Review the old and new accuracy, predicted labels changed, and separate Shapley contributions. Export the protected adapter.
3. Open **Predict**, provide the adapter and a file, and select its intended task vocabulary. You can also open **Add another task** to extend an exported bundle with a new vocabulary. That operation uses only the new task's images and verifies the old score operators algebraically.

The adapter is a small SafeTensors file with two composed maps and the registered text vectors. It uses the pinned frozen backbone at inference. A registered task means a fixed set of classes selected by the caller. Classification over the union of old and new classes, automatic task detection, and retrieval are outside the preservation claim.

## CLI

```sh
python -m clip_retention.cli --weights /path/to/open_clip_model.safetensors train --old /path/to/old_task --new /path/to/new_task --output .run/my-update
python -m clip_retention.cli --weights /path/to/open_clip_model.safetensors predict .run/my-update/protected.safetensors old_task /path/to/image.jpg
python -m clip_retention.cli --weights /path/to/open_clip_model.safetensors extend .run/my-update/protected.safetensors /path/to/third_task third_task .run/extended.safetensors
```

The training command exports all five candidates and an audit report. The extension command only trains the protected candidate. If saved vocabularies span the entire embedding space, the app reports that there are no directions available for a protected update. It still evaluates the current model on the new task.

## Research idea

Let `x` be the current image embedding and let `t_c` be the current embedding for an old class. Let `P` project onto the orthogonal complement of the span of differences `t_c − t_d` within each saved vocabulary. Stacking separately centered class vectors gives this span without forming every pair. Train a visual residual whose output lies in that complement and a text residual whose input comes only from the complement. For any old class pair, the new text vectors shift by the same amount, and the new visual residual has zero dot product with the old class difference.

Writing `V'` and `T'` for the updated embeddings and comparing old classes c and d gives:

```text
T'(c) − T'(d) = T(c) − T(d)
V' · [T(c) − T(d)] = V · [T(c) − T(d)]
```

Every old pairwise logit difference is therefore unchanged in exact arithmetic for both matched and crossed adapters. The project uses a fixed dot-product score on frozen CLIP features and centers logits within each task. Independently normalizing the adapted text vectors would invalidate this argument. The implemented FP64 composition and numerical drift checks bound floating-point error. Exact ties and nearly equal scores can be sensitive to finite precision.

The pre-update indicator reports the available embedding dimensions and the fraction of the first new-task gradient each adapter retains under the constraint. It is a feasibility measurement. The project tests learning and preservation directly with held-out data and the original four Shapley combinations.

Residual feature adapters and continual-learning null-space projections are established. Prior work uses adapter residuals or approximate null spaces from past activations. This project uses only **within-vocabulary CLIP text differences** to make the old classifier's score differences invariant for **each encoder swap**, without access to old images during protected training. The contribution is this targeted construction and its empirical test, with task identity and a frozen scoring architecture as explicit conditions. [CLIP-Adapter](https://arxiv.org/abs/2110.04544) · [Adam-NSCL](https://arxiv.org/abs/2103.07113) · [Null-space projection for vision-language continual learning](https://arxiv.org/abs/2507.19839)

[Preregistered evaluation](../experiments/boundary_preserving_adaptation/prereg.md) · [Benchmark reproduction](../experiments/boundary_preserving_adaptation/README.md) · [Findings](../experiments/boundary_preserving_adaptation/findings.md)
