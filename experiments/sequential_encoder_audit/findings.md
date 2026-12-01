# Findings | Sequential exact-sign audit

The locked evaluation covered 36 newly paired KMNIST, STL-10, FER-2013 and DermaMNIST runs, with 16 simulated annotation orders per trained run. It used verified fresh old-test and fitting rows for the three reused domains.

The method averaged **128.26 labels** per audit, compared with **230.44** for all disagreements and **204.50** for matched uniform sequential labeling. Its **44.34%** saving relative to all disagreements missed the locked 50% target. Its **24.49%** dataset-grouped fifth percentile missed the locked 25% floor. **The exact-sign audit did not pass the overall gate.**

The uniform comparison favored the disagreement audit by **76.24 labels** on average, with a **12.33-label** grouped fifth percentile. The gain remained positive after each dataset deletion (42.0 to 98.8). Neither staged method made a wrong call across 576 label-order replays, and all finite-pool reference scores fell in their intervals. These replays are repeated annotation orders on 36 trained runs. The references were 28 vision, five text, and three exact ties. The disagreement policy required a full disagreement census for 184 of 576 orders.

| Cohort | Runs | Disagreement census labels | Staged disagreement labels | Staged uniform labels | Disagreement vs census savings |
|---|---:|---:|---:|---:|---:|
| pooled | 36 | 230.44 | 128.26 | 204.50 | 44.34% |
| source KMNIST | 9 | 371.11 | 357.11 | 370.67 | 3.77% |
| target KMNIST | 9 | 181.89 | 41.78 | 135.56 | 77.03% |
| source STL10 | 9 | 154.33 | 32.00 | 59.11 | 79.27% |
| target STL10 | 9 | 207.56 | 151.56 | 270.00 | 26.98% |
| source FER2013 | 9 | 287.44 | 100.22 | 149.11 | 65.13% |
| target FER2013 | 9 | 220.56 | 147.04 | 234.22 | 33.33% |
| source DermaMNIST | 9 | 108.89 | 23.71 | 239.11 | 78.23% |
| target DermaMNIST | 9 | 311.78 | 172.67 | 178.22 | 44.62% |
| seed 0 | 12 | 215.50 | 135.86 | 238.00 | 36.95% |
| seed 1 | 12 | 220.50 | 123.58 | 207.83 | 43.95% |
| seed 2 | 12 | 255.33 | 125.33 | 167.67 | 50.91% |

The staged audit's signed-magnitude MAE was 2.15 pp, and its average stopped interval width was 16.39 pp. The matching uniform figures were 3.41 and 25.71 pp. These magnitude results are descriptive. Among the registered orders, DermaMNIST to FER-2013 seed 2 reached the vision decision after 32 labels in the first replay, from 370 disagreements. KMNIST to DermaMNIST seed 0 exhausted all 384 labels to measure a 1.04-point contrast. These cases motivate distinguishing a difference small enough to treat as a tie from the exact algebraic sign.
