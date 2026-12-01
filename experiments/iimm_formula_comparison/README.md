# IIMM formula comparison

Can a formula derived entirely from pretrained features predict a model's total old-task accuracy loss, and can the same feature family predict the signed vision-versus-text Shapley difference? These are separately fitted and evaluated targets.

[Niss, Vogt-Lowell and Tsiligkaridis, ICCV 2025](https://openaccess.thecvf.com/content/ICCV2025/html/Niss_The_Inter-Intra_Modal_Measure_A_Predictive_Lens_on_Fine-Tuning_Outcomes_ICCV_2025_paper.html), equations 2–4, define IIMM as one half of the sum of two statistics.

- **Inter-modal** is the average, over each labeled image, of cosine similarity to all incorrect class text embeddings.
- **Intra-modal** is mean pairwise cosine among distinct image pairs. The paper's unordered-pair normalization and the repo's ordered-pair normalization give the same value.
- `src/signal_gap.py::compute_iimm_score` implements this formula using one normalized, prompt-ensembled prototype per class. Its old docstring uses a different expansion of the acronym. The published name is Inter-Intra Modal Measure.

The paper's fitted headline target is in-domain gain divided by zero-shot error. It also relates IIMM to mean accuracy change across eight other datasets and reports weaker evidence for that relationship in CLIP. Our total target is the prior domain's top-1 accuracy loss after sequential adaptation, in percentage points. The difference target is the vision contribution minus the text contribution from the four-hybrid Shapley swap, also in points. The publication does not provide a predictor for that difference.

[Preregistration](prereg.md) defines the five formulas and the decision rule. `IIMM + CMS` uses CMS to represent pretrained cross-domain image/text alignment. The [evaluator](evaluate.py) uses a feature allowlist, fits scalers and coefficients inside each training partition, and discards edges that cross the train/validation dataset boundary. All alternatives are fixed. See [Findings](findings.md) for comparison and confidence limits.

## Run

From the repository root, install NumPy and pandas, then:

```sh
mkdir -p .run
git fetch origin cross-modal-implementation
git show 274f65fd87a2d6485b13b0bc35e29c8834203eb5:experiments/crossmodal_con/pair_parameters.csv > .run/development.csv
python -m experiments.iimm_formula_comparison.evaluate --development .run/development.csv --output .run/development-comparison
```

To score the registered feasibility block, add `--heldout-features /path/to/initial_features.json --heldout-targets /path/to/targets_and_scores.json` and select a fresh output path. The two files are read-only artifacts from the encoder-signal run, containing pretrained training-only features and independently measured Shapley targets respectively. The evaluator fits on development before reading those files. It does not import code from that branch.

Outputs include original-unit fold coefficients, locked full-development coefficients, per-direction predictions and JSON summaries for pooled, per-fold and delete-domain metrics. Keep these machine-generated outputs under ignored `.run/`. The earlier `experiments/forgetting_formula` protocol is independent.
