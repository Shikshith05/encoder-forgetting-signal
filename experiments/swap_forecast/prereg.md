# Preregistration draft | Swap-probe forecast

Commit this file before the first run. Edit it only before that commit.

**Question.** After the first 16 of 160 updates, can we forecast final old-task forgetting F = A_pp − A_ff and
the signed encoder difference S = A_pf − A_fp (= F_V − F_L) better than scores computed from frozen embeddings?

**Primary forecast.** Mean of F and mean of S over updates 8, 12 and 16, on 512 old-domain reserve images that
neither training run used. No fitted parameters. The window averages three snapshots because the earlier single
snapshot at update 8 missed Pets→EuroSAT by 31 points on F and 70 on S.

**Protocol.** CLIP ViT-B/32 (OpenAI, QuickGELU), FP32 AdamW, weight decay 0.1, batch 64, ten templates, logit
scale 100. Source: 32 updates at 1e-5. Adaptation: 160 updates at 1e-5 and 3e-5, constant rate. Targets use 2,000
old-domain test images (1,880 for DTD), read only at update 160.

**Stage 1, development.** Pets, Flowers102, EuroSAT, DTD: 12 directions × 2 rates × seed 0 = 24 runs.
Continue only if, across the two learning rates of the same direction, the probe's error on the change in F is
below half the error of predicting no change. If this fails, stop and report the negative result.

**Stage 2, held out.** Food101, FGVC-Aircraft, Imagenette, CIFAR-100, STL-10, SVHN: 30 directions × 2 rates ×
seeds 0–2 = 180 runs. CIFAR-100, STL-10 and SVHN appeared in earlier four-update studies in this repo; disclose it.
Controls are fitted on Stage 1 only and all receive log learning rate: recipe mean, IIMM, zero-shot accuracy,
Gap_V + Gap_L.

**Pass, separately for F and S.** MAE at least 3 points below the best control, and the 2.5th percentile of the
smallest gain over all controls above zero when datasets (not rows) are resampled.

**Reported without a verdict.** MAE at every snapshot, Spearman, per-dataset and per-seed results, and the sign of S
with |S| ≤ 5 counted as a tie. Sign accuracy is not a gate.

**Not allowed after seeing Stage 2.** Changing the window, controls, margin or datasets.
