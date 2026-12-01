# Findings | Disagreement-only signed Shapley audit

The exact audit matched the conventional fully labeled signed Shapley score on all 36 runs across CIFAR-100, SVHN, GTSRB and BloodMNIST. It used an average of 291.25 of 384 labels per run, a **24.15% reduction**. The dataset-grouped fifth percentile was **12.33%**. Both results fell below the locked practical thresholds (50% average and 25% grouped fifth percentile). **The exact audit did not pass the overall preregistered gate.**

At a budget of at most 64 labels, disagreement sampling reduced mean finite-pool RMSE from 5.467 pp under uniform labeling to 4.614 pp, a 0.853 pp improvement. The gain remained positive after each dataset deletion (0.727 to 1.037 pp). In the locked 64-label draw, there were 28 correct calls, zero wrong calls and eight inconclusive results. The fixed-pool truth fell within all 36 partial-audit intervals. Ground truth was vision-dominant in 30 cases and text-dominant in six.

| Cohort | Exact matches | Exact labeling savings | Exact labels per pool | Uniform RMSE (pp) | Disagreement RMSE (pp) | Fixed-budget calls correct |
|---|---:|---:|---:|---:|---:|---:|
| pooled | 36/36 | 24.15% | 291.25 | 5.467 | 4.614 | 28/36 |
| source CIFAR100 | 9/9 | 7.49% | 355.22 | 5.763 | 5.225 | 9/9 |
| target CIFAR100 | 9/9 | 44.36% | 213.67 | 4.654 | 3.489 | 7/9 |
| source SVHN | 9/9 | 19.73% | 308.22 | 5.911 | 5.137 | 5/9 |
| target SVHN | 9/9 | 14.32% | 329.00 | 5.863 | 5.299 | 6/9 |
| source GTSRB | 9/9 | 11.37% | 340.33 | 5.936 | 5.369 | 9/9 |
| target GTSRB | 9/9 | 28.79% | 273.44 | 5.546 | 4.289 | 7/9 |
| source BloodMNIST | 9/9 | 58.02% | 161.22 | 4.256 | 2.724 | 5/9 |
| target BloodMNIST | 9/9 | 9.14% | 348.89 | 5.803 | 5.377 | 8/9 |
| seed 0 | 12/12 | 26.48% | 282.33 | 5.368 | 4.357 | 11/12 |
| seed 1 | 12/12 | 17.30% | 317.58 | 5.754 | 5.216 | 8/12 |
| seed 2 | 12/12 | 28.69% | 273.83 | 5.278 | 4.268 | 9/12 |

The exact method required between 20 and 383 labels depending on how many images the mixed predictions disagreed on. Label savings reported here count labels per audit, and some images recur across directions and seeds. The two historical software pilots reproduced the exact contrast with 30 of 240 Oxford-IIIT Pet labels and 61 of 260 Office-Home Product labels. Those pilots were excluded from acceptance. The next experiment tests whether stopping once the direction is clear can lower annotation time even where an exact result is costly.
