# Reserved-image Shapley diagnostic

This follow-up tests whether a sample of labeled old-domain training images that was reserved before training can diagnose which encoder caused more forgetting **after** a CLIP update. For the primary score, apply the repository's four-hybrid Shapley evaluation to 256 reserved images and take the raw (F_V-F_L) in percentage points. Evaluate that prediction against the same quantity on separate old-test images. This method requires the pre- and post-update weights and old labels. It can support update triage before deployment once a candidate checkpoint exists.

[Preregistration](prereg.md) fixes the protocol, fresh datasets, baseline methods, and criterion. The earlier one-batch and one-update methods remain controls. The [runner](grid.py) uses the first grid's shared training code. The [evaluator](evaluate.py) uses joint vertex resampling and compares the diagnostic with every control. [Findings](findings.md) report the result.

## Reproduce

Use the first grid's dependencies and OpenAI ViT-B/32 weights. In `.run/diagnostic-data/` place:

- Official labeled [STL-10](https://cs.stanford.edu/~acoates/stl10/) splits from the [Parquet mirror](https://huggingface.co/datasets/tanganke/stl10/tree/main/data), named `stl-train.parquet` and `stl-test.parquet`.
- Official [EMNIST Letters](https://www.nist.gov/itl/products-and-services/emnist-dataset) IDX files from the [archive mirror](https://huggingface.co/datasets/Heliosoph/EMNIST/tree/main) as decompressed `EMNIST/raw/emnist-letters-*`. The loader transposes the raw column-major pixel layout.
- [Caltech-101](https://data.caltech.edu/records/mzrjq-6wc02) [Parquet mirror](https://huggingface.co/datasets/flwrlabs/caltech101/tree/main/data) named `caltech.parquet`. The mirror excludes background. The loader reorders its rows by category and original filename before the split.
- [PACS](https://dali-dl.github.io/project_iccv2017.html) from the [Parquet mirror](https://huggingface.co/datasets/flwrlabs/pacs/tree/main/data) as `pacs.parquet`. The loader selects the photo domain only.

```sh
git fetch origin cross-modal-implementation
git show 274f65fd87a2d6485b13b0bc35e29c8834203eb5:experiments/crossmodal_con/pair_parameters.csv > .run/development.csv
python -m experiments.encoder_reserve_next.grid --data .run/diagnostic-data --weights /path/to/open_clip_model.safetensors --output .run/diagnostic --device mps
MPLBACKEND=Agg python -m experiments.encoder_reserve_next.evaluate --run .run/diagnostic --development .run/development.csv --output .run/diagnostic/analysis.json
```

The output folder records source identity, split indices, training-only pretrained inputs, and one result per ordered pair and seed. The analysis file contains pooled, source and target dataset, seed, and delete-dataset metrics.
