# Pre-registration: does our formula beat the base paper on new datasets?

Committed before any pair below was trained. Earlier tests (`prereg.md`, `prereg_encoder.md`) and their results stay as
they are: F5 did not pass against IIMM. F7 was a secondary formula there and did best, so it is tested here on new data.

**Question.** Before training on B, does F7 predict the total forgetting on A better than IIMM?

## Formulas
All constants are fitted on the 30 finished pairs and frozen in `final_frozen.json`. `steps` is the number of training
steps on B. Everything is known before training on B, and A's test split is never read.

| id | prediction of total forgetting (points) | role |
|---|---|---|
| **F7** | Acc_A * (1 - exp(-k * U_B * S_intra_A * steps / 32)) | **ours** |
| F1 | a + b * IIMM_B | **base paper** |
| F2 | a + b * zero-shot accuracy on B | simple rule |
| F1s | Acc_A * (1 - exp(-k * IIMM_B * steps / 32)) | base paper given our extra information |
| F0 | mean of the 30 pairs | simple rule |

Acc_A, S_intra_A and U_B = 1 - accuracy on B come from the model after A; IIMM_B and zero-shot accuracy from pretrained
CLIP. All use up to 2,000 train images.

## Data
- **New datasets:** GTSRB, FGVC-Aircraft, FashionMNIST, MNIST, Imagenette (320px). None was used to choose or fit F7.
- **Known datasets:** Pets, Flowers102, EuroSAT, DTD, CIFAR-100, SVHN.
- **130 runs.** Every ordered pair with at least one new dataset at the usual size (up to 2,000 train images): 80 runs.
  Every pair whose new task B is a new dataset, again with 1,000 train images (16 steps): 50 runs. The second set is
  there because `steps` barely varied before, so its role was hardly tested.
- Same training as before: source lr 1e-5, pair lr 3e-5, batch 64, one epoch, seed 0, at most 2,000 test images.

## Verdicts
Gain = mean absolute error of the other method minus that of F7. Intervals resample whole datasets (11 datasets,
10,000 draws, seed 0), because pairs that share a dataset are not independent.

- **BEATS THE BASE PAPER** needs both: the 95% interval of the gain over F1 is entirely above 0, and the gain stays
  above 0 when any one dataset is removed. Otherwise **NOT SHOWN**.
- **Also beats the simpler rules** is reported separately for F2, F1s and F0: yes only if that interval is above 0.
  If F7 beats F1 but not F1s or F2, the report must say so.

Also reported, no verdict: R2, Spearman, results by training size, the 80 usual-size runs alone, pairs where both
datasets are new, and which encoder forgot more.

## Known limits
One model (CLIP ViT-B/32), one seed. Some of these datasets appear in other branches under different training. Two of
them (Aircraft, Imagenette) are also planned held-out sets for `exp/swap-forecast`; that must be disclosed there.

**Not allowed after the first run finishes:** changing formulas, constants, datasets, runs or verdict rules. The result
is reported either way.
