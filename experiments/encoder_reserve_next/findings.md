# Findings | Reserved-image Shapley diagnostic

The second fresh grid ran all 36 directions across STL-10, EMNIST Letters, Caltech-101 and PACS photo. The measured signs were 32 vision and 4 text.

| Method | Sign correct | AUROC | Spearman | Signed MAE (pp) |
|---|---:|---:|---:|---:|
| Always vision | 32/36 | 0.500 | Undefined | 18.476 |
| Train-only gap | 28/36 | 0.672 | -0.135 | 6.608 |
| IIMM difference | 11/36 | 0.617 | -0.176 | 8.888 |
| One-batch response | 32/36 | 0.469 | -0.089 | 14.633 |
| One-update margin | 22/36 | 0.617 | 0.474 | 14.548 |
| CKA (exploratory) | 27/36 | 0.547 | 0.326 | 8.440 |
| 256-image reserve | 31/36 | 0.863 | 0.885 | 2.009 |

| Cohort | Reserve sign | Majority sign | Reserve MAE (pp) |
|---|---:|---:|---:|
| source STL10 | 8/9 | 9/9 | 1.085 |
| target STL10 | 8/9 | 9/9 | 2.793 |
| source EMNISTLetters | 9/9 | 9/9 | 3.342 |
| target EMNISTLetters | 7/9 | 8/9 | 1.583 |
| source Caltech101 | 8/9 | 7/9 | 2.054 |
| target Caltech101 | 8/9 | 7/9 | 1.735 |
| source PACSPhoto | 6/9 | 7/9 | 1.554 |
| target PACSPhoto | 8/9 | 8/9 | 1.924 |
| seed 0 | 11/12 | 10/12 | 1.534 |
| seed 1 | 11/12 | 11/12 | 1.867 |
| seed 2 | 9/12 | 11/12 | 2.625 |

Paired MAE gains were positive after all four dataset exclusions. The smallest pooled gain was 4.60 pp (against the gap baseline). The lower bound of the minimum paired gain was 1.19 pp over 252 joint vertex draws. **The diagnostic failed its locked sign requirement**, with 31/36 versus 32/36 for always vision. It is informative about magnitude in this grid, but the preregistered claim requires more than improved magnitude here. These observations motivated a separately registered, larger-reserve study on fresh data. [Protocol](../encoder_reserve_large/prereg.md).
