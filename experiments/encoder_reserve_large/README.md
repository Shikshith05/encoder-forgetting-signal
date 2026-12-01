# Larger reserved-image Shapley diagnostic

This separate follow-up [preregistration](prereg.md) responds to the missed sign gate on the second cohort. It increases the old labeled reserve to 768 images and tests whether the same post-training estimator recognizes minority signs while estimating signed Shapley magnitude. It uses no images from the old test partition as inputs, but needs old labels and both model checkpoints. See the [grid runner](grid.py), [locked evaluator](evaluate.py), and [findings](findings.md).

## Reproduce

Install the [first grid's dependencies](../encoder_signal_next/README.md), obtain the same weights, and prepare the registered fresh images in `.run/reserve-large-data/`.

- [FER-2013 archive mirror](https://huggingface.co/datasets/DerrickUnleashed/FER-2013) as `fer.csv`, with the original Usage and emotion fields intact.
- [COIL-100](https://www.cs.columbia.edu/CAVE/databases/SLAM_coil-20_coil-100/coil-100/) as the 7,200 class-labeled PNGs under `coil/`. The run used the [archive mirror](https://www.kaggle.com/datasets/jessicali9530/coil100).
- [NWPU-RESISC45 benchmark](https://doi.org/10.1109/JPROC.2017.2675998) via the [public archive](https://huggingface.co/datasets/isaaccorley/resisc45) as `NWPU-RESISC45/<class>/`.
- [Omniglot background archive](https://github.com/brendenlake/omniglot) as `images_background/<alphabet>/<character>/`. The class subset is fixed by the sorted folder order.

```sh
python -m experiments.encoder_reserve_large.grid --data .run/reserve-large-data --weights /path/to/open_clip_model.safetensors --output .run/large-reserve --device mps
MPLBACKEND=Agg python -m experiments.encoder_reserve_large.evaluate --run .run/large-reserve --development .run/development.csv --output .run/large-reserve/analysis.json
```

Use the exact historical development export in the first grid README for the fixed controls. Keep all generated prediction rows, logs, weights, and datasets in ignored locations. The report gives the same units and separate coarsely grouped uncertainty as the preceding cohort.
