# Checkpoint release study status

The preregistered comparison of a shared versus a separate interpolation coefficient did not reach its 36-run target. Three first-seed CIFAR-100 directions finished in the combined runner. Their two mixed-model prediction arrays were identical to the focused audit runner's arrays. The combined runner was then paused to finish the label-efficiency experiment required for the capstone's original signed attribution question.

The partial run makes no claim about held-out checkpoint selection or recovery. Keep the [protocol](prereg.md), [runner](grid.py), and [evaluator](evaluate.py) for a separately completed study. The [disagreement audit](../disagreement_audit/README.md) can be assessed without benchmarking any intermediate checkpoint weights.
