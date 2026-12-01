# Findings | Encoder-specific forgetting signals

The [preregistration](prereg.md) was committed before running either direction. This study measures the two orders of MNIST and Fashion-MNIST with source and adapted checkpoints trained for the experiment. Both datasets are absent from the tracked development grid. The old-test target uses the existing Shapley swap, with the repo's rule that dominance is undefined when total forgetting is at most one point. The two directions comprise one unordered pair.

## Historical development reference

| Prior method | Sign correct | AUROC | Spearman |
|---|---:|---:|---:|
| [B2-FP32 margin probe](../early_probe_fp32/analysis.md) | 7/12 | 0.861 | +0.636 |
| Gap difference, development-tuned cutoff | 10/12 | 0.833 | +0.501 |
| [Adam gradient interference](https://github.com/Shikshith05/encoder-forgetting-signal/blob/1dbc9cdc5085f24120e1db86c9873e38317b2fbf/experiments/gradient_interference/analysis.md) | 7/12 | 0.486 | +0.018 |
| [Fisher × consistency](https://github.com/Shikshith05/encoder-forgetting-signal/blob/5789ce75a9452d44fd4c5fe2613a9eb1b4ca4a9a/experiments/fisher_consistency/analysis.md) | 7/12 | 0.778 | +0.573 |
| [Fragility](https://github.com/Shikshith05/encoder-forgetting-signal/blob/e0446f32ae694fa973ecb98f489e89ee4417f62d/experiments/fragility/analysis.md) | 6/12 | 0.167 | −0.626 |

These values came from four datasets and one seed reused across methods. The FP32 probe was a second attempt on that grid. The gap threshold was tuned there, and the original gap used test embeddings. The new gap control uses training embeddings and a fixed scale from training-only development features. The one-batch loss response and linear CKA are exploratory. The latter uses post-adaptation representations, with CKA defined as in [Kornblith et al.](https://proceedings.mlr.press/v97/kornblith19a.html).

## New held-out feasibility block

Official dataset archives matched torchvision's published MD5s. The two source runs and two full adaptations each consumed 2,000 training images, and each target used 2,000 official old-test images. Both probes completed eight actual updates. The Mac run used batch 64 without accumulation, PyTorch 2.15.0 and OpenCLIP 4.2.2 on MPS. This is an FP32, single-seed platform rerun of the probe recipe with new data and newly trained source weights.

| Source → new dataset | Old accuracy before → after (%) | Total drop (pp) | Vision Shapley (pp) | Text Shapley (pp) | Vision minus text, paired image 95% CI (pp) |
|---|---:|---:|---:|---:|---:|
| MNIST → Fashion-MNIST | 95.00 → 10.45 | 84.55 | 61.375 | 23.175 | +38.20 [35.45, 40.85] |
| Fashion-MNIST → MNIST | 85.35 → 9.80 | 75.55 | 60.750 | 14.800 | +45.95 [43.05, 48.75] |

| Source → new dataset | Target D | FP32 probe D | One-batch D | Vision/Text response (nats) | CKA drift D | Vision/Text drift |
|---|---:|---:|---:|---:|---:|---:|
| MNIST → Fashion-MNIST | +.452 | +.036 | +.724 | 2.7513 / .4400 | +.021 | .8539 / .8181 |
| Fashion-MNIST → MNIST | +.608 | +.625 | +1.000 | 3.3514 / −.0235 | +.656 | .7909 / .1643 |

| Method | Pooled sign correct | MNIST as source | Fashion-MNIST as source | Spearman against D |
|---|---:|---:|---:|---:|
| FP32 probe, primary | 2/2 | 1/1 | 1/1 | +1.000 |
| One-batch loss response, exploratory | 2/2 | 1/1 | 1/1 | +1.000 |
| CKA drift, exploratory post-training | 2/2 | 1/1 | 1/1 | +1.000 |
| Fixed train-only gap, score −.527 | 0/2 | 0/1 | 0/1 | Undefined |
| Always vision | 2/2 | 1/1 | 1/1 | Undefined |
| Always text | 0/2 | 0/1 | 0/1 | Undefined |

Each new dataset appears as a target once, in the other row's direction, so the target-wise counts are the corresponding reverse of the source columns. Random orientation expects 1/2 correct. AUROC is undefined for every method because both labels are vision-dominant. The separate vision and text CKA drifts each had Spearman +1 against their corresponding contribution across the two rows. A two-point rank correlation and the image-bootstrap intervals provide no dataset-level precision. Deleting either dataset removes both directions, leaving zero rows for a dataset-level sensitivity estimate.

**Result:** the primary probe matched both observed directions, as did both exploratory signals and the always-vision baseline. A confirmatory test still needs at least four untouched datasets, all twelve ordered directions, and three seeds. That calls for 12 source trainings and 36 full adaptations plus their FP32 probes. Include both dominance classes before interpreting AUROC.
