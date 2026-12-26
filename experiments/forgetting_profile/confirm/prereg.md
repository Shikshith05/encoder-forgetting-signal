# Pre-registration: confirmation test of the forgetting profile

Committed before any run below was trained. This is the **second** test of the same method. The first
(`../prereg.md`, `../RESULTS.md`) used five new datasets and was **NOT SHOWN**: error 11.74 points against 15.99 for IIMM,
gain 4.3 (95% interval -0.8 to 8.9). Whatever happens here, both results are reported.

**Question.** With more datasets, is the method's error lower than that of IIMM (the base paper)?

## Unchanged from the first test
- The method, `../method.py`: ridge 0.3, separate vision and language parts, four reference runs per new dataset (from and
  to MNIST and Imagenette).
- Training, image choice, seed, batch size, precision, compared methods, and scoring code.

## What is different
- **New datasets (9):** StanfordCars, CUB200, RESISC45, Caltech101, EMNISTLetters, FER2013, PathMNIST, DermaMNIST,
  OrganAMNIST. Exact files, checksums and class names are in `datasets.json`.
- **Known data:** 220 finished runs, which are the 110 used before plus the 110 of the first test. Its five datasets are now
  known datasets, so there are 14 partners instead of 9.
- **288 runs:** each new dataset to and from each of the 16 known datasets. 36 are reference runs and 252 are predicted.

## Verdicts (same rules)
Gain = mean absolute error of the other method minus ours, over the 252 predicted runs. The 95% interval resamples the 9 new
datasets and the 14 partners separately, 10,000 draws, seed 0. Only the new runs are scored; the first test is not pooled in.

1. **Main test, total forgetting: BEATS THE BASE PAPER** if the interval of the gain over IIMM is entirely above 0 and the
   gain stays above 0 when any one new or partner dataset is removed. Otherwise **NOT SHOWN**.
2. **Second test, which encoder forgets more: BEATS ALWAYS SAYING VISION** under the same two conditions, on runs where the
   encoders differ by more than 5 points. Otherwise **NOT SHOWN**.

If our method beats IIMM but not one of the other compared methods, the report must say so.

## Chances, worked out in advance from the 220 finished runs
| | Main test passes |
|---|---|
| The advantage is as large as in the finished runs | about 89% |
| It is 60% as large | about 32% |
| There is no advantage | below 1% |

The first row is optimistic: the idea was found in half of those runs, where its advantage was larger than in the first test.
The second test passes only about 1 time in 4 even if the effect is real.

## How the datasets were chosen
Common public benchmarks not used in the 220 runs, with openly downloadable files and complete class names. Chosen before any
model was run on them for this test. Left out: SUN397 (too large), PCam and Rendered SST2 (no suitable source found, two
classes), Tiny ImageNet (class names incomplete), USPS (nearly the same as the reference MNIST).

## Known limits
- Our method needs four short training runs per new dataset; IIMM as published needs none.
- Three datasets are medical, the kind where the method lost to IIMM in the first test (BloodMNIST).
- EMNISTLetters resembles MNIST, and Caltech101 overlaps some object classes of other datasets.
- Caltech101, RESISC45, DermaMNIST, EMNIST and FER2013 appear in other branches of this project under other training
  settings. Those results were not used to choose or adjust anything here.
- One model (CLIP ViT-B/32), one seed.

**Not allowed after the first run finishes:** changing the method, references, datasets, runs or verdict rules, or running a
third test because this one failed.
