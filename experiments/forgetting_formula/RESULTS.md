# Results: predicting forgetting before training

**Status:** 18 of 18 pairs finished.

## 1. Can we predict which encoder forgets more?

**Verdict: NOT SHOWN** (all three needed)

- Smaller error than the base paper, the gap signal and the average: yes
- Right encoder more often than always guessing one (10 against 15 of 16): no
- Unlikely to be chance (p = 0.158, needs 0.05 or less): no

| Method | Error (points) | Right encoder | AUROC | Spearman |
|---|---|---|---|---|
| **Old-dataset accuracy (our main signal)** | 20.08 | 10/16 | 0.967 | 0.398 |
| Gap_V - Gap_L (Phase-1 signal) | 20.85 | 9/16 | 0.567 | 0.237 |
| IIMM (base paper) | 20.21 | 15/16 | 0.633 | -0.362 |
| Always guess the average | 21.11 | 15/16 | 0.500 | - |
| Old-dataset accuracy + gap | 18.09 | 11/16 | 0.800 | 0.294 |
| Text overlap + text similarity | 16.90 | 15/16 | 0.933 | 0.400 |

Uses 16 pairs. The two Pets pairs were seen before the plan was locked, so they are left out.

## 2. Can we predict the total forgetting better than the base paper?

**Verdict: NO-WIN** for our formula (F5) against IIMM, on all 18 pairs

- Error: ours 9.98, base paper 14.30 points
- Base paper error minus ours: 4.32 (95% interval -0.46 to 8.54; a win needs all of it above 0)
- Also better than guessing the average (14.78): yes

| Method | Error (points) | R2 | Spearman |
|---|---|---|---|
| **Our formula (F5)** | 9.98 | 0.543 | 0.856 |
| IIMM (base paper) | 14.30 | 0.026 | 0.717 |
| Always guess the average | 14.78 | -0.036 | - |
| Zero-shot accuracy on the new dataset | 9.45 | 0.592 | 0.806 |
| Weighted IIMM | 17.06 | -0.236 | 0.290 |

## Every pair

| Old dataset | New dataset | Old accuracy before (%) | After (%) | Total lost | Vision part | Language part | Forgot more | Predicted |
|---|---|---|---|---|---|---|---|---|
| OxfordIIITPet | CIFAR100 | 86.20 | 36.50 | 49.70 | 13.50 | 36.20 | language | language |
| OxfordIIITPet | SVHN | 86.20 | 2.65 | 83.55 | 55.48 | 28.07 | vision | language |
| Flowers102 | CIFAR100 | 81.25 | 18.00 | 63.25 | 26.50 | 36.75 | language | language |
| Flowers102 | SVHN | 81.25 | 2.20 | 79.05 | 43.88 | 35.17 | vision | language |
| EuroSAT | CIFAR100 | 93.55 | 42.25 | 51.30 | 45.23 | 6.08 | vision | vision |
| EuroSAT | SVHN | 93.55 | 9.60 | 83.95 | 53.88 | 30.07 | vision | vision |
| DTD | CIFAR100 | 68.08 | 34.73 | 33.35 | 20.35 | 13.01 | vision | vision |
| DTD | SVHN | 68.08 | 2.13 | 65.96 | 39.52 | 26.44 | vision | vision |
| CIFAR100 | OxfordIIITPet | 72.30 | 22.05 | 50.25 | 37.80 | 12.45 | vision | language |
| CIFAR100 | Flowers102 | 72.30 | 46.30 | 26.00 | 25.27 | 0.72 | vision | language |
| CIFAR100 | EuroSAT | 72.30 | 1.70 | 70.60 | 44.67 | 25.93 | vision | language |
| CIFAR100 | DTD | 72.30 | 26.75 | 45.55 | 38.17 | 7.38 | vision | language |
| CIFAR100 | SVHN | 72.30 | 1.00 | 71.30 | 47.52 | 23.77 | vision | language |
| SVHN | OxfordIIITPet | 66.35 | 31.80 | 34.55 | 29.75 | 4.80 | vision | vision |
| SVHN | Flowers102 | 66.35 | 30.15 | 36.20 | 26.60 | 9.60 | vision | vision |
| SVHN | EuroSAT | 66.35 | 7.60 | 58.75 | 52.10 | 6.65 | vision | vision |
| SVHN | DTD | 66.35 | 27.05 | 39.30 | 36.05 | 3.25 | vision | vision |
| SVHN | CIFAR100 | 66.35 | 10.50 | 55.85 | 36.42 | 19.43 | vision | vision |

Vision part + language part = total lost, in accuracy points. The same table with more columns is in `RESULTS.csv`.

## How it was run

- 2026-12-25 06:24:58: Tesla T4, torch 2.11.0+cu130, open_clip 3.3.0; source models trained here: OxfordIIITPet, Flowers102, EuroSAT, DTD, CIFAR100, SVHN
- Pets->CIFAR100, Pets->SVHN and the 12 development pairs were run earlier on an NVIDIA T1200 laptop GPU.
- One model (CLIP ViT-B/32), one seed. New datasets: CIFAR100, SVHN. Rules fixed in advance: `prereg.md`, `prereg_encoder.md`.
