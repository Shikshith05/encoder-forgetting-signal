# Findings | IIMM formula comparison

The prior formula has been verified directly against equations 2–4 in the [ICCV publication](https://openaccess.thecvf.com/content/ICCV2025/html/Niss_The_Inter-Intra_Modal_Measure_A_Predictive_Lens_on_Fine-Tuning_Outcomes_ICCV_2025_paper.html) and the repository implementation. It is the mean of incorrect cross-modal similarity and distinct-image similarity. The paper’s main fitted outcome is gain over zero-shot error. The total and encoder-difference targets below are sequential CLIP accuracy changes in percentage points.

## Historical development, strictly dataset-disjoint folds

Only two training and two evaluation rows enter each fold. Each ordered evaluation pair contributes once. The 12 ordered rows share only four datasets and one seed.

| Model | Total MAE (pp) | Total Spearman | Encoder difference MAE (pp) | Encoder Spearman | Encoder sign accuracy | Encoder AUROC |
|---|---:|---:|---:|---:|---:|---:|
| Mean | 15.804 | -0.283 | 41.575 | -0.693 | 0.167 | 0.056 |
| Published IIMM | 37.806 | -0.021 | 53.943 | -0.888 | 0.083 | 0.000 |
| Zero-shot | 35.656 | -0.035 | 73.656 | -0.280 | 0.333 | 0.333 |
| Weighted IIMM | 415.885 | -0.056 | 9133.158 | -0.685 | 0.167 | 0.056 |
| IIMM + CMS | 28.393 | -0.021 | 49.821 | -0.867 | 0.083 | 0.000 |

### Total forgetting MAE by held-out block

| Held-out pair | Mean | Published IIMM | Zero-shot | Weighted IIMM | IIMM + CMS |
|---|---:|---:|---:|---:|---:|
| DTD + EuroSAT | 20.049 | 43.647 | 87.753 | 41.372 | 28.806 |
| DTD + Flowers102 | 14.498 | 18.017 | 12.362 | 15.552 | 16.844 |
| DTD + OxfordIIITPet | 7.877 | 89.650 | 34.155 | 48.772 | 57.141 |
| EuroSAT + Flowers102 | 27.175 | 32.680 | 24.812 | 27.484 | 30.845 |
| EuroSAT + OxfordIIITPet | 5.177 | 22.655 | 25.612 | 5.398 | 16.578 |
| Flowers102 + OxfordIIITPet | 20.049 | 20.188 | 29.243 | 2356.733 | 20.142 |

### Signed encoder difference MAE by held-out block

| Held-out pair | Mean | Published IIMM | Zero-shot | Weighted IIMM | IIMM + CMS |
|---|---:|---:|---:|---:|---:|
| DTD + EuroSAT | 60.639 | 59.236 | 47.138 | 56.387 | 59.704 |
| DTD + Flowers102 | 21.593 | 40.898 | 9.876 | 27.373 | 34.463 |
| DTD + OxfordIIITPet | 41.152 | 69.953 | 47.807 | 57.881 | 60.353 |
| EuroSAT + Flowers102 | 41.152 | 38.279 | 41.437 | 40.594 | 39.237 |
| EuroSAT + OxfordIIITPet | 24.275 | 51.426 | 20.460 | 15.946 | 42.375 |
| Flowers102 + OxfordIIITPet | 60.639 | 63.868 | 275.216 | 54600.768 | 62.792 |

### Sensitivity to deleting a dataset

| Dataset removed | Total MAE advantage of IIMM + CMS over IIMM (pp) | Encoder-difference advantage (pp) |
|---|---:|---:|
| DTD | 2.653 | 3.056 |
| EuroSAT | 11.243 | 5.704 |
| Flowers102 | 17.809 | 6.061 |
| OxfordIIITPet | 5.950 | 1.670 |

The mean baseline had the lowest pooled MAE for both targets. Fold-specific weighted IIMM is unstable because the inter-modal value can vary by very little in a two-row training fold. Standardization then makes out-of-fold extrapolation extreme. The locked results preserve the preregistered fit. The delete-domain values above describe sensitivity. With four datasets they cannot provide a precise confidence interval.

## Locked full-development equations

Coefficients use raw feature units. IIMM, CMS, S_inter and S_intra are cosine-based quantities. P is zero-shot top-1 percentage. Each equation predicts percentage points.

| Model | Total forgetting | Signed encoder difference |
|---|---|---|
| Mean | `52.19991135` | `1.78413121` |
| Published IIMM | `44.58676994 +15.81352750 I` | `-21.14116493 +47.61895010 I` |
| Zero-shot | `79.06060939 -0.47722413 P` | `10.41344603 -0.15331386 P` |
| Weighted IIMM | `-92.77061488 +717.18802037 S_inter -22.02829392 S_intra` | `-69.09198013 +277.69500976 S_inter +11.44681538 S_intra` |
| IIMM + CMS | `-27.73287529 +33.86815854 I +321.93169793 CMS` | `-208.46490232 +93.93739435 I +834.96253557 CMS` |

These are the full-development coefficients for feasibility scoring. The fold coefficients and individual predictions are emitted by the evaluator. No replacement formula qualifies for the preregistered superiority decision.

## Independent feasibility block

The evaluator used the same locked coefficients as the development-only run. Inputs were initial CLIP representations of training images. Targets came from two separate real CLIP adaptations on MNIST and Fashion-MNIST and four-hybrid Shapley swaps on the official old-test partitions.

| Model | Total MAE (pp) | Total Spearman | Encoder difference MAE (pp) | Encoder Spearman | Encoder sign accuracy |
|---|---:|---:|---:|---:|---:|
| Mean | 27.850 | Undefined | 40.291 | Undefined | 2/2 |
| Published IIMM | 26.282 | −1.000 | 35.570 | +1.000 | 2/2 |
| Zero-shot | 26.521 | −1.000 | 39.864 | +1.000 | 2/2 |
| Weighted IIMM | 16.691 | −1.000 | 32.429 | +1.000 | 2/2 |
| IIMM + CMS | 16.634 | −1.000 | 10.596 | +1.000 | 2/2 |

| Held-out direction | Actual total | IIMM total | IIMM + CMS total | Actual vision minus text | IIMM difference | IIMM + CMS difference |
|---|---:|---:|---:|---:|---:|---:|
| MNIST → Fashion-MNIST | 84.550 | 53.307 | 62.430 | +38.200 | +5.118 | +28.743 |
| Fashion-MNIST → MNIST | 75.550 | 54.228 | 64.403 | +45.950 | +7.892 | +34.215 |

IIMM + CMS reduced absolute error on this block by 9.649 pp for total forgetting and 24.974 pp for the encoder difference. It still put the two total outcomes in reverse order. All formulas gave the same dominance sign, and AUROC is undefined because both measured targets favor vision. The validation block has one unordered pair. Deleting either dataset leaves zero rows for uncertainty estimation. Its MAE improvements do not qualify for the preregistered decision, and the historical development folds favored the mean baseline. No replacement was selected.

For a broader study, add at least two development-only datasets and their missing ordered edges before fitting a new candidate. With six fully crossed development datasets, each strict two-dataset holdout leaves twelve training directions. Evaluate the locked fits on a separate block of four or more untouched datasets and three seeds, with both dominance signs represented before interpreting AUROC.
