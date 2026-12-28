# Does a forgetting profile beat the base paper?

**Status:** 288 of 288 runs finished.

Model: **CLIP ViT-B/16**. Everything else is the same as in the ViT-B/32 test. On ViT-B/32 the first test (five datasets) was NOT SHOWN and the second (nine datasets) beat the base paper; both must be reported.

**How much is forgotten: BEATS THE BASE PAPER**

**Which encoder forgets more: NOT SHOWN**

## How much is forgotten (252 predicted runs)

| Method | Error (points) | R2 | Spearman | Our gain (95% interval) | We beat it |
|---|---|---|---|---|---|
| **Our method (forgetting profile)** | 12.46 | 0.606 | 0.830 | - | - |
| IIMM (base paper) | 18.14 | 0.290 | 0.564 | 5.7 (1.5 to 10.2) | yes |
| Zero-shot accuracy on the new task | 18.40 | 0.253 | 0.531 | 5.9 (2.2 to 9.8) | yes |
| Always guess the average | 22.32 | 0.003 | 0.239 | 9.9 (5.7 to 14.7) | yes |
| Average of the reference runs | 17.70 | 0.225 | 0.658 | 5.2 (0.4 to 10.4) | yes |
| Our method without reference runs | 16.35 | 0.364 | 0.589 | 3.9 (0.0 to 7.7) | yes |
| IIMM corrected by the reference runs | 17.00 | 0.299 | 0.672 | 4.5 (0.6 to 8.6) | yes |

Lower error is better. A win needs the whole interval above 0.

## Which encoder forgets more (190 runs with a clear difference)

| Method | Correct |
|---|---|
| **Our method** | 93% |
| Always say vision | 82% |

- Our gain in percentage points: 11.1 (0.0 to 29.7).
- Language-led runs found: 29 of 34.
- Error on the vision part 11.75 points, language part 7.30 points.

## Error per new dataset (points)

| New dataset | Our method | IIMM |
|---|---|---|
| StanfordCars | 11.94 | 12.77 |
| CUB200 | 10.60 | 11.75 |
| RESISC45 | 10.57 | 13.85 |
| Caltech101 | 10.17 | 19.63 |
| EMNISTLetters | 12.07 | 12.55 |
| FER2013 | 14.57 | 28.06 |
| PathMNIST | 13.63 | 16.02 |
| DermaMNIST | 18.20 | 20.71 |
| OrganAMNIST | 10.39 | 27.95 |

## Smallest gain with one dataset removed

| Test | Removed | Gain |
|---|---|---|
| How much | OrganAMNIST | 4.20 points |
| Which encoder | CUB200 | 6.43 percentage points |

With only two reference runs (MNIST): error 12.48 points, encoder correct 91% (270 runs).

## How it was run

- 2026-12-27 18:22:21: Tesla T4, torch 2.11.0+cu130, open_clip 3.3.0
- Rules fixed in advance: `prereg.md`. Every run is in `RESULTS.csv`.

## No-training version (all 288 runs, no training on the test dataset)

**How much is forgotten, against IIMM: PASS**

**Which encoder forgets more, against always saying vision: NOT SHOWN**

| Method | Error (points) | Our gain (95% interval) |
|---|---|---|
| **No-training version** | 11.10 | - |
| IIMM (base paper) | 18.51 | 7.4 (3.7 to 11.7) |
| IIMM given the same extra information | 13.19 | 2.1 (0.1 to 4.1) |

- Encoder correct: 94% against 83% for always vision (218 runs); gain in percentage points 10.6 (-0.5 to 28.9).
- No verdict, for information: with the values learned on ViT-B/32 the error is 11.51 points (IIMM fitted on ViT-B/32: 19.13), encoder correct 93%.
