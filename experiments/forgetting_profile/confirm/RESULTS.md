# Does a forgetting profile beat the base paper?

**Status:** 288 of 288 runs finished.

This is the second test of the same method. The first one (`../RESULTS.md`, five datasets) was NOT SHOWN; both must be reported.

**How much is forgotten: BEATS THE BASE PAPER**

**Which encoder forgets more: BEATS ALWAYS SAYING VISION**

## How much is forgotten (252 predicted runs)

| Method | Error (points) | R2 | Spearman | Our gain (95% interval) | We beat it |
|---|---|---|---|---|---|
| **Our method (forgetting profile)** | 10.00 | 0.719 | 0.878 | - | - |
| IIMM (base paper) | 15.45 | 0.301 | 0.598 | 5.5 (1.9 to 9.7) | yes |
| Zero-shot accuracy on the new task | 16.14 | 0.257 | 0.572 | 6.1 (2.7 to 10.1) | yes |
| Always guess the average | 19.33 | 0.002 | 0.390 | 9.3 (5.9 to 13.2) | yes |
| Average of the reference runs | 14.87 | 0.247 | 0.650 | 4.9 (1.9 to 8.1) | yes |
| Our method without reference runs | 15.39 | 0.328 | 0.568 | 5.4 (2.1 to 8.9) | yes |
| IIMM corrected by the reference runs | 15.22 | 0.238 | 0.705 | 5.2 (2.4 to 8.0) | yes |

Lower error is better. A win needs the whole interval above 0.

## Which encoder forgets more (191 runs with a clear difference)

| Method | Correct |
|---|---|
| **Our method** | 96% |
| Always say vision | 85% |

- Our gain in percentage points: 10.5 (1.0 to 26.7).
- Language-led runs found: 22 of 28.
- Error on the vision part 9.13 points, language part 6.65 points.

## Error per new dataset (points)

| New dataset | Our method | IIMM |
|---|---|---|
| StanfordCars | 9.77 | 11.73 |
| CUB200 | 8.11 | 12.12 |
| RESISC45 | 6.59 | 13.21 |
| Caltech101 | 12.97 | 18.23 |
| EMNISTLetters | 7.67 | 10.66 |
| FER2013 | 9.06 | 26.83 |
| PathMNIST | 10.33 | 11.06 |
| DermaMNIST | 15.87 | 23.86 |
| OrganAMNIST | 9.63 | 11.36 |

## Smallest gain with one dataset removed

| Test | Removed | Gain |
|---|---|---|
| How much | FER2013 | 3.91 points |
| Which encoder | FGVCAircraft | 6.67 percentage points |

With only two reference runs (MNIST): error 11.40 points, encoder correct 93% (270 runs).

## How it was run

- 2026-12-26 11:20:24: Tesla T4, torch 2.11.0+cu130, open_clip 3.3.0
- Rules fixed in advance: `prereg.md`. Every run is in `RESULTS.csv`.
