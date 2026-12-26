# Does a forgetting profile beat the base paper?

**Status:** 110 of 110 runs finished.

**How much is forgotten: NOT SHOWN**

**Which encoder forgets more: NOT SHOWN**

## How much is forgotten (90 predicted runs)

| Method | Error (points) | R2 | Spearman | Our gain (95% interval) | We beat it |
|---|---|---|---|---|---|
| **Our method (forgetting profile)** | 11.74 | 0.597 | 0.825 | - | - |
| IIMM (base paper) | 15.99 | 0.206 | 0.483 | 4.3 (-0.8 to 8.9) | not shown |
| Zero-shot accuracy on the new task | 16.16 | 0.200 | 0.422 | 4.4 (-0.4 to 9.1) | not shown |
| Always guess the average | 18.42 | -0.004 | 0.219 | 6.7 (1.9 to 11.4) | yes |
| Average of the reference runs | 17.84 | -0.162 | 0.573 | 6.1 (-0.2 to 11.4) | not shown |
| Our method without reference runs | 13.62 | 0.358 | 0.618 | 1.9 (-2.9 to 6.8) | not shown |
| IIMM corrected by the reference runs | 18.72 | -0.191 | 0.590 | 7.0 (1.0 to 12.0) | yes |

Lower error is better. A win needs the whole interval above 0.

## Which encoder forgets more (78 runs with a clear difference)

| Method | Correct |
|---|---|
| **Our method** | 92% |
| Always say vision | 85% |

- Our gain in percentage points: 7.7 (-4.1 to 27.0).
- Language-led runs found: 9 of 12.
- Error on the vision part 10.40 points, language part 7.19 points.

## Error per new dataset (points)

| New dataset | Our method | IIMM |
|---|---|---|
| Food101 | 8.46 | 11.71 |
| STL10 | 17.02 | 23.12 |
| CIFAR10 | 11.47 | 16.84 |
| KMNIST | 8.93 | 16.79 |
| BloodMNIST | 12.79 | 11.51 |

## Smallest gain with one dataset removed

| Test | Removed | Gain |
|---|---|---|
| How much | FGVCAircraft | 3.21 points |
| Which encoder | STL10 | 3.28 percentage points |

With only two reference runs (MNIST): error 12.19 points, encoder correct 80% (100 runs).

## How it was run

- 2026-12-26 05:27:50: Tesla T4, torch 2.11.0+cu130, open_clip 3.3.0
- Rules fixed in advance: `prereg.md`. Every run is in `RESULTS.csv`.
