# Boundary-preserving adaptation benchmark

Run the [locked protocol](prereg.md) using the pinned [CLIP weights and installation instructions](../../docs/CLIP_RETENTION_LAB.md). The benchmark builds reusable frozen embeddings, trains the matched candidates, and evaluates the old and new tasks on independent official test rows. Data and embeddings remain local.

Put these files in one data directory.

- `cifar100-train.parquet` and `cifar100-test.parquet`. [CIFAR-100 split mirror](https://huggingface.co/datasets/uoft-cs/cifar100/tree/main/cifar100)
- `EMNIST/raw/emnist-letters-train-images-idx3-ubyte`, its train labels, and the corresponding test files. [EMNIST official download](https://www.nist.gov/itl/products-and-services/emnist-dataset)
- `fer.csv` with original Training, PublicTest and PrivateTest labels. [FER-2013 mirror](https://huggingface.co/datasets/DerrickUnleashed/FER-2013)
- `organcmnist.npz`, official 28-pixel archive with MD5 `b9ceb9546e10131b32923c5bbeaea2b1`. [MedMNIST official release](https://zenodo.org/records/10519652)

```sh
python -m experiments.boundary_preserving_adaptation.benchmark --data .run/benchmark-data --weights /path/to/open_clip_model.safetensors --output .run/benchmark --device mps
```

Choose `--device cpu` or `--device cuda` on other platforms. Adapter training uses CPU by default. `analysis.json` contains the locked decision, dataset- and seed-level summaries, and pair rows. [Results](findings.md)
