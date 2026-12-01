# IIMM confirmation on four new datasets

This study asks whether adding cross-modal alignment to IIMM improves prediction of two distinct outcomes, the total old-domain accuracy drop and the signed vision-minus-text Shapley difference. See the [formula audit from the previous branch](../iimm_formula_comparison/README.md) for the exact published IIMM definition and the paper's separate original outcome. The [preregistration](prereg.md) sets the two corrected acceptance gates, and the [frozen formulas](frozen_coefficients.json) record exact original-unit coefficients fitted using only the prior 12 development directions. Their SHA-256 was recorded before the new grid ran.

[Evaluator](evaluate.py) reads only the registered initial geometry and training-accuracy columns. It joins the Shapley targets by old dataset, new dataset and seed, verifies the 36 registered keys, and applies the locked coefficients without fitting. [Vertex resampling](statistics.py) preserves the dependence between directions and between seeds sharing datasets. See [Findings](findings.md) for results.

## Reproduce

Install NumPy and pandas. From this worktree pass the output of the registered measurement grid on the [encoder branch](https://github.com/Shikshith05/encoder-forgetting-signal/tree/exp/encoder-signal-next/experiments/encoder_signal_next). Input geometry files were captured using the initial checkpoint on training images. Target pair files contain the established four-hybrid old-test Shapley decomposition.

```sh
python -m experiments.iimm_formula_next.evaluate --source /path/to/confirmation --locked experiments/iimm_formula_next/frozen_coefficients.json --output .run/confirmation
```

The ignored output folder holds per-direction predictions for both outcomes and a JSON analysis covering pooled, dataset, seed, delete-dataset and paired uncertainty statistics. To reproduce development fitting, follow the instructions in the [prior comparison](../iimm_formula_comparison/README.md). The checked-in coefficients let evaluation use the exact original floating-point values even when linear algebra libraries differ.
