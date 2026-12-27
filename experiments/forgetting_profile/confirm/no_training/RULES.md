# No-training version of the forgetting profile: rules

**When this was fixed.** After the Kaggle confirmation run had finished and its zip had been downloaded, but before the zip was
opened by the author of this file. It is therefore **weaker evidence than a pre-registration**, and must be described that way.
It is separate from `../prereg.md`, whose verdicts do not change.

**Formula.** Share of old accuracy lost = c + fragility(old) + damage(new), separately for vision and language, times the
accuracy on the old dataset. For a new dataset, fragility and damage are estimated from three things known without training:
zero-shot accuracy, IIMM and the log of the number of classes. No reference runs. Everything is fitted on the 220 known runs
only and saved in `frozen.json` (ridge 0.3 for the effects, 2 for the features).

**Scored on** all 288 new runs. Same rules as the main test: PASS if the 95% interval of the gain is above 0 and the gain stays
above 0 when any one dataset is removed. 1: against IIMM. 2: encoder, against always saying vision. Also reported: IIMM given the
same extra information, and the 252 runs of the main test.
