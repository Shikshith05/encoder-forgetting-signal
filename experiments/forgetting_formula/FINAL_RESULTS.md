# Final test: does our formula beat the base paper?

**Status:** 130 of 130 runs finished.

**Verdict: NOT SHOWN**

| Method | Error (points) | R2 | Spearman | Our gain (95% interval) | We beat it |
|---|---|---|---|---|---|
| **Our formula (F7)** | 22.53 | -0.408 | 0.438 | - | - |
| IIMM (base paper) | 21.72 | -0.214 | 0.402 | -0.81 (-10.77 to 9.51) | not shown |
| Zero-shot accuracy on the new dataset | 19.30 | 0.020 | 0.382 | -3.23 (-10.86 to 4.41) | not shown |
| IIMM with our shape and training steps | 18.10 | 0.066 | 0.462 | -4.43 (-10.81 to 3.17) | not shown |
| Always guess the average | 20.73 | -0.000 | - | -1.79 (-11.43 to 7.81) | not shown |

Lower error is better. A win needs the whole interval above 0.

## Gain over the base paper with one dataset removed

| Removed | Gain (points) |
|---|---|
| OxfordIIITPet | -0.56 |
| Flowers102 | -1.00 |
| EuroSAT | -0.77 |
| DTD | 0.06 |
| CIFAR100 | -0.52 |
| SVHN | -1.60 |
| GTSRB | -0.91 |
| FGVCAircraft | -6.10 |
| FashionMNIST | 1.91 |
| MNIST | 0.49 |
| Imagenette | 0.06 |

## Error by group (points)

| Group | Runs | Our formula (F7) | IIMM (base paper) | Zero-shot accuracy on the new dataset | IIMM with our shape and training steps | Always guess the average |
|---|---|---|---|---|---|---|
| Usual size (80 runs) | 80 | 19.08 | 21.90 | 20.04 | 14.64 | 21.72 |
| 1,000 images (50 runs) | 50 | 28.04 | 21.43 | 18.12 | 23.62 | 19.15 |
| Both datasets new | 40 | 25.28 | 25.76 | 22.76 | 17.71 | 22.82 |

Vision forgot more in 94 of 130 runs with more than 1 point lost.

## How it was run

- 2026-12-25 16:03:32: Tesla T4, torch 2.11.0+cu130, open_clip 3.3.0
- Rules fixed in advance: `prereg_final.md`. Every run is in `FINAL_RESULTS.csv`.
