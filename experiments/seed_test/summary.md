# ViT-B/32 training seeds and calibration

[Private Kaggle run, version 2](https://www.kaggle.com/code/shreyaskm06/kaggle?scriptVersionId=390446326) completed in 8 h 34 min 39 s on two T4 GPUs. The three successful pilots from version 1 count once. The [combined CSV](all_runs.csv) contains 576 new confirmation runs, the 288 original seed 0 rows, and 12 calibration runs. All 876 rows passed the coverage and consistency checks.

## Shuffled training order

[The follow-up on Kaggle](https://www.kaggle.com/code/shreyaskm06/vit-b32-shuffled-training-seeds?scriptVersionId=390810572) finished in 7 h 51 min 29 s on two T4 GPUs. [The new CSV](shuffled_runs.csv) contains all 288 pairs per seed, including each pilot once. **The profile beat IIMM at both shuffled seeds, even though forgetting varied substantially by pair.**

The MNIST → StanfordCars pilot lost 19.90 points at seed 0, 21.55 at seed 1 and 32.40 at seed 2. Both training stages passed the order checks before the remaining pairs started. Across 25 datasets the same images were used in three distinct orders. Test IDs and order matched the prior fixed-order export. In the CSV, O and N denote the first and second training stages. The original, order and members columns hash the seed 0 sequence, shuffled sequence and sorted image IDs respectively.

| Seed | Profile MAE | IIMM MAE | Gain in points (95% interval) | Encoder accuracy vs always vision |
|---|---:|---:|---:|---:|
| 0, original | 9.999 | 15.451 | 5.452 (1.94 to 9.72) | 96% vs 85% |
| 1, shuffled | 10.536 | 15.128 | 4.592 (1.13 to 8.53) | 92.9% vs 82.7% |
| 2, shuffled | 9.127 | 16.145 | 7.018 (3.38 to 11.08) | 92.9% vs 83.2% |

Each seed used the same 220 known rows and 36 reference pairs to predict 252 pairs. Both shuffled seeds passed the original bootstrap and leave-one-dataset-out rules for total forgetting and encoder choice. The encoder comparison covered 197 clear cases per shuffled seed and 191 at seed 0. These intervals resample datasets within a seed. The three orders share datasets and images.

Mean change from seed 0 in percentage points, with mean absolute change in parentheses, across all 288 pairs per seed.

| Seed | Total | Vision | Language |
|---|---:|---:|---:|
| 1 | −0.220 (7.267) | −0.623 (7.097) | +0.404 (6.511) |
| 2 | −1.934 (7.383) | −1.043 (7.254) | −0.892 (6.017) |

Total forgetting changed on 288 pairs at seed 1 and 285 at seed 2. All 576 rows differed from seed 0 on at least one swap accuracy or forgetting measure.

## Fixed-order repeatability

**The first 576 runs show only that the Kaggle runs are repeatable with identical batches. They do not establish that the method is stable across training seeds.**

For every ordered pair, seeds 1 and 2 matched seed 0 on all four swap accuracies and on total, vision and language forgetting. Mean signed and absolute changes were **0.000 percentage points** for each forgetting measure and each new seed. The two new runs had different training times for every pair.

Both training stages used the selected training seed. Image selection and order stayed fixed at seed 0 with up to 2,000 images per split, batch size 64, one epoch per stage and learning rates of 1e-5 then 3e-5. The loaders do not shuffle and use deterministic preprocessing.

Each seed used the original 220 known rows and 36 references to predict 252 pairs. The forgetting profile had **9.999 points MAE** versus **15.451 for IIMM** for all three seeds. The original bootstrap gave a 95% interval of 1.94 to 9.72 points for the improvement. The encoder test also beat always predicting vision under the original decision rule. The matching repetitions should not be treated as additional independent evidence.

## Calibration

The [pair table](ece_12_pairs.csv) covers both directions between Pets, Flowers, EuroSAT and DTD. Each seed 0 run used 15 equal-width confidence bins on the old test set. The table below averages the 12 pair-level ECE values equally. Lower is better.

| Image encoder | Text encoder | Swap | Mean ECE |
|---|---|---|---:|
| Before stage two | Before stage two | pp | 0.02162 |
| Before stage two | After stage two | pf | 0.12137 |
| After stage two | Before stage two | fp | 0.12725 |
| After stage two | After stage two | ff | 0.08760 |

Mean ECE rose by 0.06598 after both encoders were updated. Both single-encoder swaps had higher average ECE than the fully updated model. Blank ECE fields in the historical confirmation rows indicate unavailable measurements.
