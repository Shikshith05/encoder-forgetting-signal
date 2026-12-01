# IIMM plus source-task headroom

The first short-update grid found higher error for frozen IIMM + CMS. This follow-up fits one two-variable ridge to those 36 rows and evaluates on four different datasets. The additional input is initial-checkpoint accuracy on old training images, a proxy for how much old accuracy is available to lose. Both predictor inputs are available before the update. Total forgetting and signed encoder difference have separate coefficients and outcomes.

[Preregistration](prereg.md) fixes fit, baseline, and decision rules. [Exact coefficient lock](frozen_coefficients.json) is the version produced before the new runs. [Fitter](fit_frozen.py) uses the previous grid only. [Evaluator](evaluate.py) accepts the exact lock by SHA-256 and never fits to the new targets. See [Findings](findings.md).

```sh
python -m experiments.iimm_capacity_next.fit_frozen --development /path/to/first-grid --output .run/rebuilt_coefficients.json
python -m experiments.iimm_capacity_next.evaluate --source /path/to/second-grid --locked experiments/iimm_capacity_next/frozen_coefficients.json --output .run/headroom
```

For the separate [measurement pipeline](https://github.com/Shikshith05/encoder-forgetting-signal/tree/exp/encoder-signal-next/experiments/encoder_reserve_next), use the registered second grid in `--source`. The evaluator scores 36 fresh directions and writes per-direction predictions and grouped, paired uncertainty summaries in the ignored output directory.
