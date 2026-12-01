# Audit meaningful vision or text dominance

Set a practical margin before looking at labels. With a 5-percentage-point margin, the report returns **vision**, **text**, or **practical tie**. A practical tie means the signed difference falls inside the chosen margin. It may be numerically nonzero.

Run the two crossed CLIP models on the same old-task images. Ask for labels only where their predictions disagree, and start with at most 16 labels. When every possibility left by the interval gives the same decision, stop. In close cases the tool requests more labels. It can eventually score all disagreements for an exact signed contrast. If the disagreement fraction itself fits inside the margin, it can return a practical tie without asking for any labels.

The two input columns are `pf` (source vision plus updated text) and `fp` (updated vision plus source text). Along with an `image_id` column, provide either class names or IDs in a consistent vocabulary. The audit still needs both checkpoints and predictions throughout a representative old-task pool. It uses the same signed Shapley quantity as the original project. It does not measure total old accuracy change or make a deployment choice.

## Run from a prediction export

```sh
python -m experiments.practical_encoder_audit.cli request predictions.csv demo-audit --margin 5
python -m experiments.practical_encoder_audit.cli score demo-audit demo-audit/requests-16.csv
```

If the first command returns a next file, fill its `label` column before running `score`. Use the filename produced by the tool, which may contain fewer than 16 requests. A label may be a third class missed by both models. If another batch is requested, pass both completed files to `score`. The labeling CSV contains only image IDs and empty labels. The stored plan contains the predictions and should be kept separate from the labeler.

## How the confidence interval works

Every labeled disagreement scores +1 if only the first crossed model is correct, −1 if only the second is correct, and 0 if both are wrong. A whole-pool accuracy difference is the signed total divided by the number of old images. The point estimate scales the observed mean by the known disagreement fraction.

For a fixed-size random sample, let `r` be the observed count of scores with magnitude 1. Conditional on `r`, the count of +1s among those scores is hypergeometric. If the entire disagreement set has `H` nonzero scores and sum `S`, there are `(H+S)/2` positive scores. The evaluator checks every feasible H for a null bound on S. It uses the largest one-sided tail probability and inverts the test. Each allowed probabilistic look has two tails and spends 0.005 per tail, totaling at most 0.05. At zero labels the disagreement count gives deterministic bounds. At census the answer is exact. Confidence concerns random label selection in the fixed pool.

This design applies established ideas in active testing and sampling without replacement to the signed two-encoder Shapley contrast. The [preregistration](prereg.md) locks the user decision, stages, comparator, and acceptance checks. [Active Comparison of Prediction Models](https://proceedings.neurips.cc/paper_files/paper/2012/hash/92fb0c6d1758261f10d052e6e2c1123c-Abstract.html) · [Active Testing](https://proceedings.mlr.press/v139/kossen21a.html) · [Confidence sequences without replacement](https://proceedings.neurips.cc/paper/2020/hash/e96c7de8f6390b1e6c71556e4e0a4959-Abstract.html)

## Reproduce

Use the [same OpenAI ViT-B/32 weights](../encoder_release_gate/README.md). Under one directory put `usps.bz2` and `usps.t.bz2`, `caltech.parquet`, the complete class-labeled COIL-100 PNG archive extracted to `coil/`, and the official 28px `pneumoniamnist.npz`. The loader removes previously sampled fit, reserve, and test rows from reused datasets before drawing the new splits. [USPS format](../encoder_signal_next/README.md) · [Caltech mirror](../encoder_reserve_next/README.md) · [COIL-100 archive](../encoder_reserve_large/README.md) · [MedMNIST archives](https://zenodo.org/records/10519652)

```sh
python -m experiments.practical_encoder_audit.grid --data .run/practical-inputs --weights /path/to/open_clip_model.safetensors --output .run/practical --device mps
python -m experiments.practical_encoder_audit.evaluate --run .run/practical --output .run/practical/analysis.json
```

[Method code](sequence.py) · [Evaluation code](evaluate.py) · [Findings](findings.md)
