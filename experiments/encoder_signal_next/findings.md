# Findings | First four-dataset grid

All 36 independent-from-development directions completed on CIFAR-10, KMNIST, USPS and UCMerced over three seeds. The 35 non-tied Shapley differences favored vision in 30 cases and text in 5.

| Method | Sign correct | AUROC | Spearman | Signed difference MAE (pp) |
|---|---:|---:|---:|---:|
| One-batch loss response | 30/35 | 0.467 | 0.137 | 22.09 |
| One-update margin probe | 30/35 | 0.640 | 0.327 | 20.87 |
| Train-only gap | 9/35 | 0.563 | 0.062 | 33.38 |
| Always vision | 30/35 | 0.500 | Undefined | 21.41 |
| IIMM difference | 30/35 | 0.673 | 0.327 | 24.77 |
| CKA (post-training) | 29/35 | 0.607 | 0.304 | 22.13 |

| Cohort | Loss response | Margin probe | Always vision | Gap | IIMM |
|---|---:|---:|---:|---:|---:|
| source CIFAR10 | 9/9 | 9/9 | 9/9 | 3/9 | 9/9 |
| target CIFAR10 | 5/9 | 6/9 | 5/9 | 5/9 | 5/9 |
| source KMNIST | 4/8 | 4/8 | 4/8 | 4/8 | 4/8 |
| target KMNIST | 9/9 | 9/9 | 9/9 | 0/9 | 9/9 |
| source USPS | 9/9 | 9/9 | 9/9 | 0/9 | 9/9 |
| target USPS | 8/8 | 7/8 | 8/8 | 0/8 | 8/8 |
| source UCMerced | 8/9 | 8/9 | 8/9 | 2/9 | 8/9 |
| target UCMerced | 8/9 | 8/9 | 8/9 | 4/9 | 8/9 |
| seed 0 | 10/12 | 11/12 | 10/12 | 4/12 | 10/12 |
| seed 1 | 10/11 | 10/11 | 10/11 | 3/11 | 10/11 |
| seed 2 | 10/12 | 9/12 | 10/12 | 2/12 | 10/12 |

Neither early signal passed. Both matched the fixed and held-out majority rule overall. The corrected lower bounds on the minimum paired accuracy gain against the three fixed controls were 0 and −20 percentage points for the one-batch response and the margin probe respectively. Both trials used 252 nonempty vertex draws. The margin probe had a smaller signed MAE than always vision, but signed MAE was a secondary metric. The joint analysis keeps seeds linked and removes every incident pair when a dataset is omitted. With four dataset vertices, its uncertainty is approximate.

The run estimates forgetting under four full FP32 AdamW steps. It leaves the older eight-step probe and longer-adaptation results in their own protocol. [Next registered diagnostic](../encoder_reserve_next/prereg.md).
