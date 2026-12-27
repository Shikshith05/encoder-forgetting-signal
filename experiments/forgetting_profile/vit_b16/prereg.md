# Pre-registration: the forgetting profile on a second model (CLIP ViT-B/16)

Committed before any ViT-B/16 run was trained. The method passed one test and did not pass a smaller earlier one, both on CLIP
ViT-B/32 (`../confirm/RESULTS.md`, `../RESULTS.md`).

**Question.** Does the same method also beat IIMM (the base paper) on another CLIP model?

## What stays the same
- The method, `../method.py`, with the same settings and four reference runs per new dataset (from and to MNIST and Imagenette).
- Datasets, pairs, images, class names, prompts, seed 0, learning rates, batch size 64, precision, one epoch, scoring code.

## What changes
- The model is OpenAI CLIP ViT-B/16. Every run is trained again on it; no ViT-B/32 result is used for verdicts 1 to 4.
- **508 runs:** the same 220 pairs between the 16 known datasets, which the method learns from, and the same 288 pairs between
  the nine test datasets and the known ones (36 reference runs, 252 predicted).

## Verdicts
Gain = mean absolute error of the other method minus ours. The 95% interval resamples test datasets and partners separately,
10,000 draws, seed 0. A verdict passes if the interval is entirely above 0 and the gain stays above 0 when any one dataset is
removed. Otherwise it is **NOT SHOWN**.

1. **Main verdict.** Total forgetting, our method against IIMM, 252 predicted runs.
2. Which encoder forgets more, against always saying vision, on predicted runs where the encoders differ by more than 5 points.
3. **No-training version**, total forgetting against IIMM, all 288 runs.
4. **No-training version**, which encoder forgets more, same rule as 2, all 288 runs.

Verdict 1 answers the question. The other three are secondary and are reported whatever they show.

**No-training version.** As in `../confirm/no_training/RULES.md`: a test dataset's fragility and damage are estimated from its
zero-shot accuracy, IIMM and log number of classes, with no training on that dataset (ridge 0.3 and 2). Its values are learned
from the 220 ViT-B/16 runs. On ViT-B/32 its rules were fixed late; here they are fixed before any run.

**Also reported, without a verdict:** the no-training version against IIMM given the same extra information, and the
values learned on ViT-B/32 applied directly to ViT-B/16.

## Known limits
- The nine test datasets were already used on ViT-B/32. This tests a new **model**, not new datasets. The method was fixed before
  their ViT-B/32 results were seen and has not changed since.
- ViT-B/16 is close to ViT-B/32: same training data, same text encoder size, smaller image patches.
- One seed, one short training pass.

If fewer than 508 runs finish, or any run used another batch size, there is no verdict.

**Not allowed after the first run finishes:** changing the method, datasets, runs or rules, or reporting only the verdicts that pass.
