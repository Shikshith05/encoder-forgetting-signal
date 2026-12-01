# Findings | Larger reserved-image Shapley diagnostic

**The 768-image diagnostic passed the preregistered criteria on this held-out cohort.** It estimated the signed difference between the two encoders' contributions with a mean absolute error of 1.986 percentage points (pp) and a balanced sign accuracy of 74.8%. Ordinary sign accuracy tied the always-vision baseline at 29/34. The diagnostic correctly identified 26 of the 29 vision-dominant runs and 3 of the 5 text-dominant runs. The always-vision baseline identified all 29 vision-dominant runs and zero text-dominant runs.

## Formula and protocol

The diagnostic estimates old-task encoder dominance from the separate reserve. In the two-character accuracy subscripts, the first character denotes the vision encoder and the second the text encoder. A `p` denotes the source checkpoint and an `f` the checkpoint after adaptation. All four accuracies are top-1 percentages on the same 768 labeled reserve images.

```text
F_V,reserve = [(A_pf - A_ff) + (A_pp - A_fp)] / 2
F_L,reserve = [(A_fp - A_ff) + (A_pp - A_pf)] / 2
D_hat       = F_V,reserve - F_L,reserve = A_pf - A_fp
```

A positive value indicates vision dominance and a negative value indicates text dominance. The subtraction uses unnormalized percentage points and has no fitted parameters or decision threshold beyond zero. The two mixed accuracies suffice for signed dominance. The implementation computes all four, which also give both Shapley components and total old-task accuracy loss. The run reused the two sets of image embeddings and text prototypes across the four combinations.

The grid used FER-2013, COIL-100, NWPU-RESISC45, and an 80-class Omniglot subset. It covered all 12 source-to-target directions across seeds 0, 1, and 2. For each task the run used 256 fitting images, batch size 64, one prompt template per class, and four FP32 AdamW steps for both source fitting and target adaptation. Learning rates were 1e-5 and 3e-5 respectively, with weight decay 0.1. Inputs were 224 px using OpenAI ViT-B/32 with QuickGELU, PyTorch 2.15.0, and OpenCLIP 4.2.2 on MPS. See the [data and reproduction instructions](README.md) and [preregistration](prereg.md).

Ground truth is the same Shapley difference measured separately on 384 held-out source examples, or 320 for Omniglot. No old-test examples enter the reserve or the calibration. The held-out signs were 29 vision, 5 text, and 2 exact ties. Both signs appeared in every seed (vision/text/ties by seed were 10/2/0, 9/1/2, and 10/2/0). The sign and AUROC calculations omit the two ties. MAE and Spearman include all 36 runs.

## Pooled results

| Method | Sign correct | Balanced accuracy | AUROC | Spearman | Signed MAE (pp) |
|---|---:|---:|---:|---:|---:|
| Always vision | 29/34 | 0.500 | 0.500 | — | 18.455 |
| Train-only gap | 17/34 | 0.459 | 0.403 | 0.064 | 15.431 |
| IIMM score with fixed signed calibration | 29/34 | 0.500 | 0.666 | 0.483 | 11.496 |
| One-batch response | 28/34 | 0.483 | 0.690 | 0.514 | 10.044 |
| One-update margin | 24/34 | 0.662 | 0.566 | 0.015 | 17.666 |
| CKA drift (exploratory) | 29/34 | 0.500 | 0.772 | 0.032 | 15.128 |
| 768-image reserve | 29/34 | 0.748 | 0.917 | 0.939 | 1.986 |

## By source, target, and seed

A dash indicates that the metric was undefined, for example because only one sign occurred in the subgroup.

| Cohort | Reserve sign correct | Always-vision sign correct | Reserve balanced accuracy | Reserve AUROC | Reserve Spearman | Reserve signed MAE (pp) |
|---|---:|---:|---:|---:|---:|---:|
| Source FER-2013 | 9/9 | 7/9 | 1.000 | 1.000 | 0.917 | 2.517 |
| Source COIL-100 | 6/9 | 7/9 | 0.429 | 0.714 | 0.778 | 0.868 |
| Source NWPU-RESISC45 | 9/9 | 9/9 | — | — | 0.933 | 3.602 |
| Source Omniglot | 5/7 | 6/7 | 0.833 | 0.667 | 0.254 | 0.958 |
| Target FER-2013 | 8/9 | 8/9 | 0.938 | 0.875 | 0.933 | 1.745 |
| Target COIL-100 | 8/8 | 8/8 | — | — | 0.912 | 1.956 |
| Target NWPU-RESISC45 | 6/8 | 5/8 | 0.733 | 0.867 | 0.817 | 1.033 |
| Target Omniglot | 7/9 | 8/9 | 0.438 | 0.875 | 0.950 | 3.212 |
| Seed 0 | 9/12 | 10/12 | 0.450 | 0.900 | 0.972 | 2.012 |
| Seed 1 | 9/10 | 9/10 | 0.944 | 1.000 | 0.939 | 1.879 |
| Seed 2 | 11/12 | 10/12 | 0.950 | 0.950 | 0.872 | 2.068 |

## Locked decision and scope

The reserve diagnostic exceeded 0.5 balanced accuracy and the best fixed comparator (one-update margin, 0.662). Its pooled signed MAE improved by more than 1 pp versus every fixed comparator. The minimum improvement stayed positive on each dataset deletion. The paired fifth percentile of the minimum improvement across fixed controls was +1.899 pp over 252 joint dataset-vertex draws. These draws keep correlated directions and seeds linked and reflect sensitivity within four benchmark domains.

| Comparison | Reserve MAE improvement (pp) |
|---|---:|
| vs. Always vision | 16.469 |
| vs. Train-only gap | 13.444 |
| vs. IIMM score with fixed signed calibration | 9.510 |
| vs. One-batch response | 8.058 |
| vs. One-update margin | 15.680 |
| Lowest gain after excluding FER-2013 | 8.016 |
| Lowest gain after excluding COIL-100 | 12.109 |
| Lowest gain after excluding NWPU-RESISC45 | 5.693 |
| Lowest gain after excluding Omniglot | 4.806 |

The sign result was uneven. Balanced accuracy was 0.450 in seed 0 and 0.429 when FER-2013 was excluded. The leave-one-dataset requirement was preregistered for MAE. COIL-100 used anonymous object IDs and the Omniglot subset used alphabet and character identifiers as class prompts. The result validates a post-training audit for this four-update regime. It needs the source and adapted checkpoints and labeled examples representative of the old task. Longer updates, other model families, and deployments without old-task labels remain untested. The [256-image results](../encoder_reserve_next/findings.md) are a separate cohort and do not establish that increasing the reserve alone caused the difference.

The weight file SHA-256 is `e6d1bd7789aa45192b3bf90570a789b478bae1b74ebcce7eddd908e83a2b7c31`. Re-running the [grid](grid.py) and [locked evaluator](evaluate.py) recreates the pair-level data and the full subgroup baseline breakdown.
