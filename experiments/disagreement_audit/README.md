# Label only the images where the two CLIP hybrids disagree

The original capstone asks whether the vision or text encoder contributed more to old-task forgetting. Its signed Shapley comparison simplifies to the accuracy of **old vision + updated text** minus the accuracy of **updated vision + old text**. When the two models predict the same class for an image, they are either both right or both wrong. That image contributes exactly zero to their difference.

Run both mixtures on an unlabeled audit pool and request labels only for disagreements. Labeling all disagreements recovers exactly the signed result you would get by labeling all images in that pool. If you have fewer labels to spend, the tool uniformly samples from the disagreements, scales by their known fraction in the pool, and reports a finite-pool interval. When the interval includes zero it reports inconclusive dominance, except for an exact tie.

The label savings depend on how often the models agree. Both checkpoint versions and two predictions per image are still needed. The shortcut answers which encoder contributed more and by how much. Recovering each individual Shapley component, overall forgetting, and new-task accuracy requires their own measurements.

[Active Comparison of Prediction Models](https://proceedings.neurips.cc/paper_files/paper/2012/hash/92fb0c6d1758261f10d052e6e2c1123c-Abstract.html) and [Active Testing](https://proceedings.mlr.press/v139/kossen21a.html) establish annotation-efficient model evaluation. This experiment applies their general idea to the signed Shapley contrast between mixed CLIP encoders, where agreement gives a known zero contribution.

## Why the same label budget goes further

For each image, the correctness difference is +1 if only the old-vision mixture is correct, −1 if only the new-vision mixture is correct, and zero otherwise. Let `r` be the fraction of images on which the predictions disagree. The signed difference is `100 × r × mean(difference on disagreements)`. Under uniform sampling within disagreements, this is unbiased for the particular audit pool.

At the same annotation budget, concentrating draws on disagreements cannot increase the variance of the estimate compared with uniform draws from the entire pool. If `S²` is the variance among disagreement scores using the population denominator and `μ` their mean, the variance across all images is `r S² + r(1−r)μ²`, which is at least `r² S²`. The finite-population correction is also at least as favorable in the smaller disagreement stratum. A full census of disagreements eliminates sampling error.

## Try it with your predictions

Provide a CSV with `image_id,pf,fp`. Each of `pf` and `fp` must contain one top-1 class ID or class name in the same label vocabulary. The first position refers to the vision checkpoint. The second refers to the text checkpoint. `p` means before the update and `f` means after.

```sh
python -m experiments.disagreement_audit.cli request predictions.csv audit-output --budget 64
python -m experiments.disagreement_audit.cli score audit-output/plan.json audit-output/label_requests.csv
```

Between these commands, fill in the `label` column in `label_requests.csv` with the correct class IDs or names. The file given to the labeler contains only image IDs and empty labels. A label can be a third class missed by both models. The score is in percentage points. Higher than zero favors vision dominance, and below zero favors text dominance.

## Reproduce the locked evaluation

Prepare the weights and four benchmark datasets using the [shared setup](../encoder_release_gate/README.md). Run the two-hybrid grid to record the mixed predictions and labels on the untouched old-task test examples. The evaluator compares against uniform and all-label annotation.

```sh
python -m experiments.disagreement_audit.grid --data .run/release-inputs --weights /path/to/open_clip_model.safetensors --output .run/audit --device mps
python -m experiments.disagreement_audit.evaluate --run .run/audit --output .run/audit/analysis.json
```

[Preregistration](prereg.md) · [Estimator](audit.py) · [Evaluation](evaluate.py) · [Findings](findings.md)

The evaluation used the following input archive SHA-256 values.

| File | SHA-256 |
|---|---|
| `bloodmnist.npz` | `062023e186f537e26b3c21ea3b2614ddfc475e8a14825dfd20663bbb7e37bddc` |
| `cifar100-test.parquet` | `98776c529bb146a9c791229df74a5cf076be9b43d82dbbd334b6a7788d73dc68` |
| `cifar100-train.parquet` | `694865d6b990e234804f01268586c41e88bcbbb75e20858432c05ad4081aca23` |
| `gtsrb-test.parquet` | `2f868c4e7ae887b3aee00c3c6348ac155287e5fb0497f1c7d7683694299c7e67` |
| `gtsrb-train.parquet` | `22f75b0cab6937dab1c82de33f8354ae14d4b42d42b08c94879027b26cb97cb6` |
| `svhn-test.parquet` | `d192ecc88ace148c87b907b11c7372647d09f3552ecf937021d8336be2efdbde` |
| `svhn-train.parquet` | `3f65cd79069d9d25048d58171cd729db01dd4aa7e7f597ce7fdd65efffe81013` |
