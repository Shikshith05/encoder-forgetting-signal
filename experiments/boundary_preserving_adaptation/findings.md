# Findings | Boundary-preserving CLIP adaptation

**The protected update passed every locked criterion.** It achieved 59.48% mean new-task test accuracy, up from 15.86% without an update. Old-task accuracy remained at 61.98%. None of the old predictions changed in the four Shapley combinations across all 36 paired runs. The maximum centered logit change was `7.28e-14`, below the locked `1e-8` tolerance.

The unrestricted update reached 59.55% on the new task and lost 36.00 points on the old task. The protected update was 0.07 points behind on average and the dataset-grouped fifth percentile was −1.61 points, above the −4-point noninferiority threshold. The 43.63-point mean gain over no update had a +22.96-point grouped fifth percentile. Both comparisons used 252 joint dataset-vertex draws with directions and seeds kept together.

## Matched held-out comparison

| Method | Old top-1 | New top-1 | Old loss (pp) | Vision contribution (pp) | Text contribution (pp) | Fully updated old predictions changed |
|---|---:|---:|---:|---:|---:|---:|
| No update | 61.98% | 15.86% | 0.00 | 0.00 | 0.00 | 0 |
| Protected adapters | 61.98% | 59.48% | 0.00 | 0.00 | 0.00 | 0 |
| Unrestricted adapters | 25.98% | 59.55% | 36.00 | 17.04 | 18.96 | 9,671 |
| Text frozen | 37.15% | 57.91% | 24.83 | 24.83 | 0.00 | 7,515 |
| Joint distillation | 59.67% | 59.24% | 2.31 | 0.80 | 1.51 | 2,522 |

The benchmark covered all 12 ordered pairings of CIFAR-100, EMNIST Letters, FER-2013 and OrganCMNIST with three seeds. Each method used the same 384 training and 384 held-out test images per task and seed. The protected candidate used old prompts only during its update. Joint distillation could use 384 old training embeddings, with weight one. The shared OpenAI CLIP ViT-B/32 backbone stayed frozen. The old-change column counts evaluated predictions across repeated directions and seeds.

## Dataset and seed comparisons

| Cohort | New top-1 without update | New top-1 protected | New top-1 unrestricted | Old loss unrestricted (pp) | Old loss joint distillation (pp) |
|---|---:|---:|---:|---:|---:|---:|
| source CIFAR100 | 15.65% | 62.53% | 63.45% | 31.83 | 6.45 |
| target CIFAR100 | 15.51% | 47.77% | 48.67% | 36.26 | -0.46 |
| source EMNISTLetters | 13.80% | 52.72% | 52.08% | 48.06 | 0.90 |
| target EMNISTLetters | 19.47% | 76.10% | 75.78% | 37.64 | 4.63 |
| source FER2013 | 23.99% | 65.22% | 64.81% | 24.54 | -0.32 |
| target FER2013 | 17.82% | 50.26% | 50.49% | 27.84 | 2.00 |
| source OrganCMNIST | 9.98% | 57.47% | 57.84% | 39.58 | 2.20 |
| target OrganCMNIST | 10.62% | 63.80% | 63.25% | 42.27 | 3.07 |
| seed 0 | 15.00% | 58.40% | 59.22% | 35.13 | 2.91 |
| seed 1 | 15.60% | 60.31% | 60.11% | 37.20 | 2.08 |
| seed 2 | 16.97% | 59.74% | 59.31% | 35.68 | 1.93 |

## What this establishes

The protected basis left 413–506 directions out of 512. The new task retained 45.2%–94.2% of its first-step gradient under the protection for both adapters in these runs. This describes available directions before training. The benchmark validates the resulting update using old and new test accuracy.

The old decision guarantee applies within saved task vocabularies, with a fixed backbone and the project's bilinear scoring function. The method leaves prior mistakes in place. New accuracy still varies between domains. Adding many or very large vocabularies can exhaust the available subspace. Unknown task identity, a combined class list, retrieval, and arbitrary full-backbone updates remain outside the result. The product tests include adding a third task and checking the two old sets of score differences.

The [demo results](../../results/boundary-adaptation/demo.json) provide every pair, seed and swap. The [benchmark README](README.md) gives the commands and official sources.
