# Findings | Frozen IIMM confirmation grid

All 36 directions completed over four new datasets and three seeds. The exact historical fits were evaluated unchanged. Total forgetting and signed encoder difference are distinct targets in percentage points.

| Model | Total MAE | Total Spearman | Difference MAE | Difference Spearman | Difference sign | Difference AUROC |
|---|---:|---:|---:|---:|---:|---:|
| Mean | 26.69 | Undefined | 26.46 | Undefined | 0.857 | 0.500 |
| Published IIMM | 26.60 | 0.447 | 24.77 | 0.327 | 0.857 | 0.673 |
| Zero-shot | 27.48 | 0.347 | 25.27 | 0.353 | 0.829 | 0.853 |
| Weighted IIMM | 33.67 | 0.374 | 23.26 | 0.358 | 0.829 | 0.853 |
| IIMM + CMS | 30.07 | 0.148 | 29.77 | 0.059 | 0.800 | 0.647 |

| Cohort | Total MAE IIMM → IIMM + CMS | Difference MAE IIMM → IIMM + CMS |
|---|---:|---:|
| source CIFAR10 | 20.33 → 16.22 | 53.08 → 42.76 |
| target CIFAR10 | 27.38 → 29.58 | 18.69 → 19.93 |
| source KMNIST | 49.86 → 57.39 | 3.93 → 27.29 |
| target KMNIST | 10.62 → 14.20 | 35.56 → 38.66 |
| source USPS | 15.08 → 23.34 | 21.70 → 23.80 |
| target USPS | 37.35 → 44.91 | 26.54 → 44.63 |
| source UCMerced | 21.13 → 23.35 | 20.39 → 25.22 |
| target UCMerced | 31.06 → 31.60 | 18.30 → 15.85 |
| seed 0 | 30.54 → 34.35 | 22.34 → 29.58 |
| seed 1 | 24.01 → 27.43 | 24.77 → 29.84 |
| seed 2 | 25.26 → 28.43 | 27.21 → 29.88 |

IIMM + CMS failed for both outcomes. Paired gains versus IIMM were −3.47 pp on total forgetting and −4.99 pp on encoder difference. Corrected vertex-resampling lower bounds were −19.43 and −40.33 pp. Its error was higher in all three seeds on both outcomes. Weighted IIMM had a descriptively lower signed MAE. It was exploratory and is not promoted. The models transferred from the earlier, longer, ten-template development protocol to a four-update, single-template protocol. [Next registered formula](../iimm_capacity_next/prereg.md).
