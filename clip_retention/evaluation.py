"""Measure the four Shapley hybrids on labeled reference examples."""
import numpy as np

from clip_retention.core import centered, logits
from src.swap_shapley import shapley_split


def accuracy(data, vocab, state, scale=20.0):
    scores = logits(data.image, vocab.text_features, state.vision, state.text, scale)
    return float((scores.argmax(axis=1) == data.labels).mean() * 100)


def boundary_drift(vocab, before, after, scale=20.0):
    reference = centered(vocab.text_features @ before.text).T
    updated = centered(vocab.text_features @ after.text).T
    old = before.vision @ reference
    return scale * max(float(np.max(np.abs(matrix - old))) for matrix in (
        before.vision @ updated, after.vision @ reference, after.vision @ updated,
    ))


def confidence(scores, labels):
    shifted = scores - scores.max(axis=1, keepdims=True)
    exp = np.exp(shifted)
    prediction = exp.argmax(axis=1)
    correct = prediction == labels
    probability = exp.max(axis=1) / exp.sum(axis=1)
    bins = np.minimum((probability * 15).astype(int), 14)
    ece = 0.0
    for index in range(15):
        members = bins == index
        if members.any():
            ece += members.mean() * abs(correct[members].mean() - probability[members].mean())
    return {"ece_pp": float(ece * 100),
            "confident_wrong_pp": float((~correct & (probability > .90)).mean() * 100)}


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
        "confidence": {key: confidence(matrix, data.labels) for key, matrix in scores.items()},
        "newly_wrong": {key: int(np.count_nonzero((predicted["pp"] == data.labels) & (classes != data.labels)))
                        for key, classes in predicted.items()},
    }
