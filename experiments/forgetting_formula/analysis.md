# Forgetting formula: results

Pre-registration: `prereg.md`. Caveat: Single model (CLIP ViT-B/32), single seed, 6 datasets, pairs share datasets (not independent).

## Primary result (F5 vs F1, 18 test pairs)

- MAE F1 (IIMM) = 14.300; MAE F5 = 9.980; MAE(F1) - MAE(F5) = 4.320
- paired bootstrap 95% CI (10,000 resamples, seed 0): [-0.455, 8.540]
- **Verdict: NO-WIN** (WIN = F5 MAE < F1 MAE and CI excludes 0)

## All formulas (constants fitted on the 12 dev pairs)

| formula | description | test_MAE | test_R2 | test_Spearman | dev_MAE |
|---|---|---|---|---|---|
| F0 | dev mean | 14.781 | -0.036 | nan | 13.908 |
| F1 | IIMM (paper) | 14.300 | 0.026 | 0.717 | 13.810 |
| F2 | pretrained zero-shot acc on B | 9.446 | 0.592 | 0.806 | 11.384 |
| F3 | weighted IIMM | 17.060 | -0.236 | 0.290 | 11.328 |
| F4 | Sekeh & Wisell Thm 4.6 | 11.365 | 0.382 | 0.672 | 10.389 |
| F5 | PRIMARY Acc_A(1-exp(-k U_B S_intra_A)) | 9.980 | 0.543 | 0.856 | 14.992 |
| F6 | F5 with 1/margin_A | 15.295 | -0.056 | 0.420 | 15.459 |
| F7 | F5 x steps/32 | 7.073 | 0.699 | 0.851 | 11.415 |
| F8 | thA IIMM_B + thA CMS | 17.857 | -0.465 | -0.585 | 13.412 |

Fitted constants: `results/fitted_constants.json`. F5 k=2.28; F6 k=0.05875; F7 k=2.844

Formulas with test MAE below F1: F2, F4, F5, F7.

## Leave-one-dataset-out (30 pairs, MAE per held-out dataset)

| held_out | n_train | n_test | F0 | F1 | F2 | F3 | F4 | F5 | F6 | F7 | F8 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| OxfordIIITPet | 20 | 10 | 13.127 | 9.400 | 12.596 | 9.920 | 9.767 | 16.253 | 17.429 | 14.224 | 11.175 |
| Flowers102 | 20 | 10 | 19.780 | 19.722 | 15.664 | 19.523 | 14.650 | 14.978 | 19.485 | 8.964 | 23.796 |
| EuroSAT | 20 | 10 | 15.056 | 11.207 | 9.934 | 10.935 | 13.320 | 11.713 | 13.183 | 8.111 | 13.538 |
| DTD | 20 | 10 | 12.812 | 14.081 | 10.099 | 26.665 | 9.054 | 9.410 | 15.559 | 10.456 | 12.846 |
| CIFAR100 | 20 | 10 | 11.562 | 8.114 | 10.635 | 12.746 | 11.672 | 11.128 | 12.776 | 9.353 | 10.219 |
| SVHN | 20 | 10 | 18.508 | 15.656 | 8.178 | 15.396 | 12.475 | 8.166 | 15.921 | 4.425 | 23.254 |
| MEAN of 6 folds |  |  | 15.141 | 13.030 | 11.184 | 15.864 | 11.823 | 11.941 | 15.725 | 9.256 | 15.805 |

## Pairs IIMM (F1) misses most (test)

| O | N | total | pred_F1 | abs_err_F1 | pred_F5 | abs_err_F5 | thA_zs_acc_A_train | thA_S_intra_A | U_B | pre_IIMM_B |
|---|---|---|---|---|---|---|---|---|---|---|
| EuroSAT | SVHN | 83.950 | 53.385 | 30.565 | 68.847 | 15.103 | 94.900 | 0.635 | 0.893 | 0.556 |
| OxfordIIITPet | SVHN | 83.550 | 53.385 | 30.165 | 69.359 | 14.191 | 94.950 | 0.705 | 0.816 | 0.556 |
| CIFAR100 | Flowers102 | 26.000 | 52.395 | 26.395 | 43.496 | 17.496 | 88.800 | 0.657 | 0.449 | 0.494 |
| Flowers102 | SVHN | 79.050 | 53.385 | 25.665 | 71.745 | 7.305 | 93.333 | 0.735 | 0.873 | 0.556 |
| DTD | CIFAR100 | 33.351 | 52.220 | 18.869 | 45.472 | 12.120 | 84.681 | 0.649 | 0.520 | 0.483 |
| CIFAR100 | SVHN | 71.300 | 53.385 | 17.915 | 64.550 | 6.750 | 88.800 | 0.657 | 0.866 | 0.556 |

Mean abs error on these 6 pairs: F1 24.929, F5 12.161.

## Per-pair predictions (all 30 pairs)

| O | N | set | total | steps | F0 | F1 | F2 | F3 | F4 | F5 | F6 | F7 | F8 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| OxfordIIITPet | Flowers102 | dev | 27.80 | 16 | 52.20 | 52.40 | 48.13 | 48.40 | 47.70 | 51.16 | 47.15 | 36.35 | 45.95 |
| OxfordIIITPet | EuroSAT | dev | 54.65 | 32 | 52.20 | 52.89 | 62.02 | 57.91 | 57.02 | 67.46 | 63.32 | 74.72 | 46.86 |
| OxfordIIITPet | DTD | dev | 48.10 | 30 | 52.20 | 51.61 | 58.88 | 61.86 | 60.10 | 67.61 | 63.48 | 72.81 | 57.24 |
| OxfordIIITPet | CIFAR100 | test | 49.70 | 32 | 52.20 | 52.22 | 48.90 | 34.28 | 48.58 | 50.17 | 46.19 | 57.77 | 52.95 |
| OxfordIIITPet | SVHN | test | 83.55 | 32 | 52.20 | 53.38 | 73.84 | 52.67 | 64.79 | 69.36 | 65.26 | 76.45 | 43.94 |
| Flowers102 | OxfordIIITPet | dev | 62.15 | 32 | 52.20 | 51.90 | 39.76 | 40.63 | 41.57 | 28.40 | 26.30 | 33.98 | 52.11 |
| Flowers102 | EuroSAT | dev | 79.90 | 32 | 52.20 | 52.89 | 62.02 | 57.91 | 65.49 | 65.41 | 62.29 | 72.62 | 48.73 |
| Flowers102 | DTD | dev | 69.90 | 30 | 52.20 | 51.61 | 58.88 | 61.86 | 66.39 | 63.36 | 60.21 | 68.60 | 59.92 |
| Flowers102 | CIFAR100 | test | 63.25 | 32 | 52.20 | 52.22 | 48.90 | 34.28 | 48.44 | 51.06 | 48.01 | 58.58 | 52.73 |
| Flowers102 | SVHN | test | 79.05 | 32 | 52.20 | 53.38 | 73.84 | 52.67 | 70.14 | 71.75 | 68.78 | 78.30 | 43.19 |
| EuroSAT | OxfordIIITPet | dev | 45.80 | 32 | 52.20 | 51.90 | 39.76 | 40.63 | 46.73 | 30.38 | 26.97 | 36.25 | 54.05 |
| EuroSAT | Flowers102 | dev | 25.55 | 16 | 52.20 | 52.40 | 48.13 | 48.40 | 52.16 | 49.40 | 44.72 | 34.90 | 49.56 |
| EuroSAT | DTD | dev | 65.90 | 30 | 52.20 | 51.61 | 58.88 | 61.86 | 57.99 | 57.64 | 52.69 | 63.09 | 60.90 |
| EuroSAT | CIFAR100 | test | 51.30 | 32 | 52.20 | 52.22 | 48.90 | 34.28 | 50.08 | 54.18 | 49.32 | 61.87 | 54.61 |
| EuroSAT | SVHN | test | 83.95 | 32 | 52.20 | 53.38 | 73.84 | 52.67 | 55.67 | 68.85 | 63.95 | 75.98 | 45.41 |
| DTD | OxfordIIITPet | dev | 41.60 | 32 | 52.20 | 51.90 | 39.76 | 40.63 | 41.83 | 25.06 | 36.81 | 30.02 | 55.09 |
| DTD | Flowers102 | dev | 40.90 | 16 | 52.20 | 52.40 | 48.13 | 48.40 | 41.21 | 40.87 | 55.67 | 28.54 | 48.33 |
| DTD | EuroSAT | dev | 64.15 | 32 | 52.20 | 52.89 | 62.02 | 57.91 | 48.22 | 58.82 | 72.36 | 65.39 | 47.64 |
| DTD | CIFAR100 | test | 33.35 | 32 | 52.20 | 52.22 | 48.90 | 34.28 | 47.60 | 45.47 | 60.45 | 52.27 | 52.25 |
| DTD | SVHN | test | 65.96 | 32 | 52.20 | 53.38 | 73.84 | 52.67 | 57.80 | 59.65 | 72.99 | 66.16 | 44.49 |
| CIFAR100 | OxfordIIITPet | test | 50.25 | 32 | 52.20 | 51.90 | 39.76 | 40.63 | 41.79 | 24.37 | 29.01 | 29.28 | 54.09 |
| CIFAR100 | Flowers102 | test | 26.00 | 16 | 52.20 | 52.40 | 48.13 | 48.40 | 41.78 | 43.50 | 50.08 | 30.44 | 47.41 |
| CIFAR100 | EuroSAT | test | 70.60 | 32 | 52.20 | 52.89 | 62.02 | 57.91 | 46.93 | 55.45 | 62.26 | 62.63 | 48.76 |
| CIFAR100 | DTD | test | 45.55 | 30 | 52.20 | 51.61 | 58.88 | 61.86 | 57.50 | 56.92 | 63.70 | 62.00 | 59.48 |
| CIFAR100 | SVHN | test | 71.30 | 32 | 52.20 | 53.38 | 73.84 | 52.67 | 63.12 | 64.55 | 70.88 | 71.21 | 47.92 |
| SVHN | OxfordIIITPet | test | 34.55 | 32 | 52.20 | 51.90 | 39.76 | 40.63 | 39.01 | 33.64 | 61.34 | 38.89 | 53.88 |
| SVHN | Flowers102 | test | 36.20 | 16 | 52.20 | 52.40 | 48.13 | 48.40 | 38.16 | 47.46 | 65.56 | 36.07 | 47.94 |
| SVHN | EuroSAT | test | 58.75 | 32 | 52.20 | 52.89 | 62.02 | 57.91 | 41.96 | 52.40 | 65.99 | 56.83 | 46.50 |
| SVHN | DTD | test | 39.30 | 30 | 52.20 | 51.61 | 58.88 | 61.86 | 42.12 | 47.60 | 65.58 | 51.20 | 55.59 |
| SVHN | CIFAR100 | test | 55.85 | 32 | 52.20 | 52.22 | 48.90 | 34.28 | 40.85 | 50.26 | 65.85 | 54.99 | 49.91 |

## Measured runtimes

- s1_data: 1774s (finished 2026-11-12 23:40:30)
- s2_pairs: 1706s (finished 2026-12-25 06:42:54)
- s3_features: 774s (finished 2026-12-25 06:55:53)
- s4_params: 124s (finished 2026-12-25 06:58:02)
- source theta_CIFAR100: train 97s, batch 64, steps 32
- source theta_SVHN: train 18s, batch 64, steps 32
- source theta_OxfordIIITPet: train 46s, batch 64, steps 32
- source theta_Flowers102: train 51s, batch 64, steps 16
- source theta_EuroSAT: train 18s, batch 64, steps 32
- source theta_DTD: train 48s, batch 64, steps 30
- 18 test-pair fine-tunes: total 3751s train time (min 18s, max 2513s)

## DEVIATIONS

- GTSRB failed (AttributeError("type object 'GTSRB' has no attribute '_download'")); replaced by SVHN (digit names). a.py", line 80, in main
    gtsrb(info)
  File "D:\CAPSTONE\encoder-forgetting-signal\experiments\forgetting_formula\s1_data.py", line 46, in gtsrb
    expected = set(re.findall(r'md5="([0-9a-f]{32})"', inspect.getsource(tv.GTSRB._download)))
                                                                         ^^^^^^^^^^^^^^^^^^
AttributeError: type object 'GTSRB' has no attribute '_download'


## Notes

- New datasets: ['CIFAR100', 'SVHN']; MD5 records and class-name sources in `results/datasets.json`.
- Ground truth for test pairs: `results/test_pairs_results.csv`; parameters: `pair_parameters_30.csv`.