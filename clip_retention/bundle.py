"""Portable, non-pickle adapter checkpoints tied to one frozen CLIP backbone."""
from dataclasses import dataclass
import json

import numpy as np
from safetensors.numpy import load, save

from clip_retention.backbone import MODEL, WEIGHTS_SHA256
from clip_retention.core import Adapter, Vocabulary


@dataclass(frozen=True)
class Bundle:
    state: Adapter
    vocabularies: tuple[Vocabulary, ...]
    scale: float


def encode(bundle):
    manifest = {"version": 1, "backbone": MODEL, "weights_sha256": WEIGHTS_SHA256,
                "scale": bundle.scale,
                "tasks": [{"name": task.name, "classes": task.classes} for task in bundle.vocabularies]}
    return save({"metadata": np.frombuffer(json.dumps(manifest).encode(), dtype=np.uint8),
                 "vision": np.ascontiguousarray(bundle.state.vision),
                 "text": np.ascontiguousarray(bundle.state.text),
                 **{f"vocab_{i}": np.ascontiguousarray(task.text_features)
                    for i, task in enumerate(bundle.vocabularies)}})


def decode(data):
    arrays = load(data)
    info = json.loads(arrays["metadata"].tobytes())
    if (info["version"], info["backbone"], info["weights_sha256"]) != (1, MODEL, WEIGHTS_SHA256):
        raise ValueError("This adapter bundle needs a different format or CLIP backbone.")
    vision, text = arrays["vision"], arrays["text"]
    if vision.shape != (512, 512) or text.shape != vision.shape:
        raise ValueError("The adapter matrices must both have shape 512×512.")
    vocabularies = tuple(Vocabulary(item["name"], tuple(item["classes"]), arrays[f"vocab_{i}"])
                         for i, item in enumerate(info["tasks"]))
    names = set()
    for vocab in vocabularies:
        if not vocab.name or vocab.name in names or len(vocab.classes) < 2 or len(set(vocab.classes)) != len(vocab.classes):
            raise ValueError("Invalid or duplicate vocabulary in the adapter bundle.")
        if vocab.text_features.shape != (len(vocab.classes), 512) or not np.isfinite(vocab.text_features).all():
            raise ValueError("Invalid prompt vectors in the adapter bundle.")
        names.add(vocab.name)
    scale = float(info["scale"])
    if not vocabularies or not np.isfinite(scale) or scale <= 0 or not np.isfinite(vision).all() or not np.isfinite(text).all():
        raise ValueError("The adapter bundle has invalid parameters.")
    return Bundle(Adapter(vision.astype(np.float64), text.astype(np.float64)), vocabularies, scale)
