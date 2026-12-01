"""Measure the four Shapley hybrids on labeled reference examples."""
import numpy as np

from clip_retention.core import logits
from src.swap_shapley import shapley_split


def accuracy(data, vocab, state, scale=20.0):
    scores = logits(data.image, vocab.text_features, state.vision, state.text, scale)
    return float((scores.argmax(axis=1) == data.labels).mean() * 100)


def audit(data, vocab, before, after, scale=20.0):
    pairs = {"pp": (before.vision, before.text), "pf": (before.vision, after.text),
             "fp": (after.vision, before.text), "ff": (after.vision, after.text)}
    scores = {key: logits(data.image, vocab.text_features, *state, scale)
              for key, state in pairs.items()}
    predicted = {key: matrix.argmax(axis=1) for key, matrix in scores.items()}
    acc = {key: float((classes == data.labels).mean() * 100)
           for key, classes in predicted.items()}
    attributed = shapley_split(*(acc[key] for key in pairs))
    return {
        "samples": len(data.labels),
        "accuracies": acc,
        "old_loss_pp": attributed["total"],
        "vision_pp": attributed["F_V"],
        "text_pp": attributed["F_L"],
        "signed_pp": attributed["F_V"] - attributed["F_L"],
        "interaction_pp": attributed["interaction"],
        "max_centered_logit_change": max(float(np.max(np.abs(matrix - scores["pp"])))
                                          for matrix in scores.values()),
        "changed_predictions": {key: int(np.count_nonzero(classes != predicted["pp"]))
                                for key, classes in predicted.items()},
        "newly_wrong": {key: int(np.count_nonzero((predicted["pp"] == data.labels) & (classes != data.labels)))
                        for key, classes in predicted.items()},
    }
