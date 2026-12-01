# Stop labeling when the dominant CLIP encoder is clear

1. Run the source-vision/updated-text hybrid and the updated-vision/source-text hybrid on an old-task image pool.
2. Ask for labels only from images where the hybrids predict different classes.
3. Start with up to 32 labels. If the signed difference is still uncertain, label another batch. Stop once the uncertainty interval is entirely above or below zero. An unresolved audit eventually labels the whole disagreement set and gives the exact result, including a tie.

The result is the dominant encoder and an estimate of the signed Shapley difference in accuracy points. An early stop still leaves uncertainty about the exact magnitude. The full tagging budget is known before asking for the first label because the predictions already identify how many images disagree.

## Run an audit

Export `image_id,pf,fp` as a CSV, where `pf` means source vision with updated text and `fp` means updated vision with source text. Both use the same old-task class vocabulary. The command creates a private plan and a separate CSV with only the requested IDs and blank labels.

```sh
python -m experiments.sequential_encoder_audit.cli request predictions.csv demo-audit
python -m experiments.sequential_encoder_audit.cli score demo-audit demo-audit/requests-32.csv
```

Fill the first request file before scoring. Its name shows the cumulative label count and is printed by the program. If the result requests another batch, fill the new CSV and pass both completed files to `score`. A label can be a third class missed by both predictions. The output contains the current estimate and bounds, the number of labels used, and either the dominant encoder, a tie, or the next CSV to label. A 95% claim applies to the randomized labeling procedure for this audit pool. Accurate labels and an old-task pool representative of actual use remain important.

## Reproduce

Use the [same OpenAI ViT-B/32 weights](../encoder_release_gate/README.md). Prepare the official KMNIST IDX files under `KMNIST/raw`, the official-mirror STL-10 split files as `stl-train.parquet` and `stl-test.parquet`, FER-2013 as `fer.csv`, and the official 28px `dermamnist.npz`. The benchmark skips previously sampled images for the three reused datasets. [KMNIST archive](https://github.com/rois-codh/kmnist) · [STL-10 and FER-2013 mirror details](../encoder_reserve_next/README.md) · [FER mirror used here](https://huggingface.co/datasets/DerrickUnleashed/FER-2013) · [MedMNIST archive](https://zenodo.org/records/10519652)

```sh
python -m experiments.sequential_encoder_audit.grid --data .run/sequential-inputs --weights /path/to/open_clip_model.safetensors --output .run/sequential --device mps
python -m experiments.sequential_encoder_audit.evaluate --run .run/sequential --output .run/sequential/analysis.json
```

The [protocol](prereg.md) defines the fixed annotation schedule, baseline, error budget, and acceptance tests. See the [method code](sequence.py), [evaluation code](evaluate.py), and [findings](findings.md).
