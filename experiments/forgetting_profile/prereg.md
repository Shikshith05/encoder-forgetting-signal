# Pre-registration: does a forgetting profile beat the base paper on new datasets?

Committed before any run below was trained. It follows the failed test of F7 (`../forgetting_formula/FINAL_RESULTS.md`).
The idea was found in the 110 finished runs between 11 datasets, so those runs cannot confirm it.

**Question.** After four short reference runs with a new dataset, can we predict how much CLIP forgets on that dataset's
other pairs, and which encoder is responsible, better than IIMM? No pair is trained before it is predicted.

## Method
Share of old accuracy lost on O->N = c + fragility[O] + damage[N].

- Fitted by ridge regression (0.3, constant not penalised), separately for the vision and language Shapley parts.
- Multiplied by the accuracy on O before training on N (O's train images) to give points. The two parts add up to the total.
- Fitted on the 110 known runs plus the new dataset's four reference runs: from and to **MNIST** and **Imagenette**.
- These two references were chosen on the known runs: second-lowest error of all 55 choices, opposite kinds of data, small
  downloads. Every one of the 55 choices beat IIMM there.

## Data
- **New datasets:** Food101, STL-10, CIFAR-10, KMNIST, BloodMNIST. None was used to find or fit this method.
- **110 runs:** each new dataset to and from each of the 11 known datasets. 20 are reference runs and 90 are predicted.
  Each new dataset is predicted alone, without using the other new ones.
- Same training as before: source lr 1e-5, pair lr 3e-5, batch 64, one epoch, seed 0, at most 2,000 train and 2,000 test
  images. All source models are retrained if they are missing.

## Compared methods
All are fitted on exactly the same runs as our method, including the four reference runs.

| Method | Prediction |
|---|---|
| **IIMM (base paper)** | a + b * IIMM of the new task, from pretrained CLIP |
| Zero-shot accuracy | a + b * accuracy on the new task, from pretrained CLIP |
| Average | mean of the runs |
| Average of the reference runs | mean of the two reference runs where the new dataset has the same role |
| Profile without reference runs | our method knowing only the partner dataset |
| IIMM corrected by the reference runs | IIMM plus its mean error on those two reference runs |

## Verdicts
Gain = mean absolute error of the other method minus ours, over the 90 predicted runs. The 95% interval resamples whole
datasets: the 5 new ones and the 9 partners, separately, 10,000 draws, seed 0.

1. **Total forgetting: BEATS THE BASE PAPER** if the interval of the gain over IIMM is entirely above 0 and the gain stays
   above 0 when any one new or partner dataset is removed. Otherwise **NOT SHOWN**.
2. **Which encoder forgets more: BEATS ALWAYS SAYING VISION** if the same two conditions hold for the gain in correct
   answers over always answering "vision". Only runs where the encoders differ by more than 5 points count.
   Otherwise **NOT SHOWN**.

For every other method we report "yes" only if its interval is above 0. If our method beats IIMM but not one of these, the
report must say so. Also reported, no verdict: R2, Spearman, error of each encoder's part, results per new dataset, and
the version with only the two MNIST reference runs.

## Known limits
- Our method needs four short training runs per new dataset; IIMM needs none. The claim is "before fine-tuning on that
  pair", not "before any fine-tuning".
- In simulations on the known runs, test 1 with four or more new datasets nearly always passes if the pattern holds. Test
  2 has only about a 1 in 3 chance even if the effect is real, so NOT SHOWN there would not mean there is no effect.
- Five new datasets is few for this kind of interval. One model (CLIP ViT-B/32), one seed.
- CIFAR-10 resembles CIFAR-100, and STL-10 resembles Imagenette. STL-10, CIFAR-10, KMNIST and BloodMNIST appear in other
  branches under much shorter training; those results were not used here.

**Not allowed after the first run finishes:** changing the method, references, datasets, runs or verdict rules. The result
is reported either way.
