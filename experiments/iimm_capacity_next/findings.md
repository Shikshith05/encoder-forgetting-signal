# Findings | IIMM with source-task headroom

The first 36-run short-update grid was development for all four models below. The next 36 directions on STL-10, EMNIST Letters, Caltech-101 and PACS photo were held out. Exact original-unit fits are in [the immutable lock](frozen_coefficients.json). (I) is new-task IIMM, and (A_O) is initial old-training accuracy in percent.

The two headroom equations are:

- Total pp = −31.12370386 + 69.26507777 I + 0.58833072 A_O
- Signed encoder difference pp = −37.46826105 + 62.95465288 I + 0.62120092 A_O

| Model | Total MAE (pp) | Total rho | Signed MAE (pp) | Signed rho | Sign accuracy | AUROC |
|---|---:|---:|---:|---:|---:|---:|
| Mean | 26.013 | Undefined | 20.400 | Undefined | 0.889 | 0.500 |
| Published IIMM | 14.417 | -0.112 | 12.198 | -0.176 | 0.861 | 0.617 |
| Zero shot | 16.042 | -0.168 | 11.083 | -0.166 | 0.889 | 0.395 |
| IIMM + headroom | 39.252 | -0.441 | 35.658 | -0.468 | 0.889 | 0.398 |

| Cohort | Total MAE IIMM → headroom | Signed MAE IIMM → headroom |
|---|---:|---:|
| source STL10 | 13.727 → 48.441 | 12.787 → 43.069 |
| target STL10 | 7.498 → 34.833 | 4.885 → 31.728 |
| source EMNISTLetters | 11.289 → 13.754 | 12.309 → 8.032 |
| target EMNISTLetters | 34.049 → 57.339 | 28.717 → 53.320 |
| source Caltech101 | 12.894 → 37.889 | 11.795 → 40.852 |
| target Caltech101 | 6.808 → 34.711 | 6.062 → 30.513 |
| source PACSPhoto | 19.757 → 56.922 | 11.902 → 50.679 |
| target PACSPhoto | 9.311 → 30.123 | 9.130 → 27.070 |
| seed 0 | 12.833 → 37.599 | 13.400 → 34.505 |
| seed 1 | 15.787 → 36.830 | 11.639 → 36.183 |
| seed 2 | 14.629 → 43.326 | 11.556 → 36.286 |

**Headroom failed both gates.** IIMM minus candidate paired MAE gains were −24.83 pp for total forgetting and −23.46 pp for signed difference. The corrected vertex lower bounds were −39.32 and −39.88 pp respectively. Every seed and every dataset deletion gave higher error for the candidate on both targets. Source competence alone is insufficient to describe the training-induced change in these new domains. The prior IIMM + CMS candidate also failed on both targets. No pre-update replacement qualifies from these studies.
