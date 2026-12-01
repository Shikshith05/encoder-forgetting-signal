"""Create, compare, and extend a sequential CLIP classification project."""
from dataclasses import dataclass
from hashlib import file_digest
from pathlib import Path

from clip_retention.backbone import ImageFiles
from clip_retention.bundle import Bundle
from clip_retention.core import Adapter, Features, METHODS, Settings, Vocabulary, logits, train
from clip_retention.evaluation import accuracy, audit, boundary_drift

IMAGE_TYPES = {".jpg", ".jpeg", ".png", ".webp", ".tif", ".tiff", ".bmp"}


@dataclass(frozen=True)
class Task:
    vocab: Vocabulary
    fit: Features
    test: Features


def samples(path, classes, *, required=True):
    folders = {p.name for p in path.iterdir() if p.is_dir() and not p.name.startswith(".")}
    if folders != set(classes):
        raise ValueError(f"Class folders in {path} differ from the requested vocabulary.")
    result = []
    for i, name in enumerate(classes):
        files = [p for p in sorted((path / name).rglob("*")) if p.is_file() and p.suffix.lower() in IMAGE_TYPES]
        if required and not files:
            raise ValueError(f"Class {name!r} has no images in {path}.")
        result.extend((file, i) for file in files)
    if not result:
        raise ValueError(f"No supported images in {path}.")
    return result


def fingerprint(rows):
    values = set()
    for path, _ in rows:
        with path.open("rb") as handle:
            values.add(file_digest(handle, "sha256").digest())
    return values


def task_files(root):
    root = Path(root).expanduser()
    train_path, test_path = root / "train", root / "test"
    classes = tuple(sorted(p.name for p in train_path.iterdir() if p.is_dir() and not p.name.startswith(".")))
    if len(classes) < 2:
        raise ValueError(f"Provide at least two class folders under {train_path}.")
    return classes, samples(train_path, classes), samples(test_path, classes)


def prepare(name, classes, fit, test, backbone):
    return Task(backbone.vocabulary(name, classes),
                backbone.images(ImageFiles(fit, backbone.preprocess)),
                backbone.images(ImageFiles(test, backbone.preprocess)))


def compare(old_dir, new_dir, backbone, *, settings=Settings(), seed=0):
    old, new = task_files(old_dir), task_files(new_dir)
    old_train, old_test, new_train, new_test = map(fingerprint, (old[1], old[2], new[1], new[2]))
    cross_split = (old_train | new_train) & (old_test | new_test)
    if cross_split:
        raise ValueError(f"Found {len(cross_split)} byte-identical images across training and test data.")
    old_name, new_name = Path(old_dir).resolve().name, Path(new_dir).resolve().name
    if old_name == new_name:
        old_name, new_name = "Old task", "New task"
    source = prepare(old_name, *old, backbone)
    target = prepare(new_name, *new, backbone)
    initial, _ = train(Adapter.identity(target.vocab.text_features.shape[1]), source.vocab, source.fit,
                       method="unrestricted", settings=settings, seed=seed)
    result, bundles = {}, {}
    for method in ("no-update", *METHODS):
        updated, preview = initial, {}
        if method != "no-update":
            updated, preview = train(initial, target.vocab, target.fit, method=method, settings=settings,
                                     seed=seed, old_tasks=(source.vocab,),
                                     anchors=(source.fit,) if method == "joint-distillation" else ())
        if method == "protected" and boundary_drift(source.vocab, initial, updated, settings.scale) >= 1e-8:
            raise ArithmeticError("The protected update exceeded the logit preservation tolerance.")
        result[method] = {"target_accuracy": accuracy(target.test, target.vocab, updated, settings.scale),
                          "source_audit": audit(source.test, source.vocab, initial, updated, settings.scale),
                          "preview": preview}
        names = (source.vocab,) if method == "no-update" else (source.vocab, target.vocab)
        bundles[method] = Bundle(updated, names, settings.scale)
    return result, bundles


def extend(bundle, name, root, backbone, *, epochs=12, seed=0):
    if not name.strip() or name.strip() in {v.name for v in bundle.vocabularies}:
        raise ValueError("Use a nonempty task name distinct from the saved tasks.")
    classes, fit, test = task_files(root)
    if fingerprint(fit) & fingerprint(test):
        raise ValueError("Training and test sets contain byte-identical images.")
    target = prepare(name.strip(), classes, fit, test, backbone)
    settings = Settings(epochs=epochs, scale=bundle.scale)
    updated, preview = train(bundle.state, target.vocab, target.fit, method="protected",
                             settings=settings, seed=seed, old_tasks=bundle.vocabularies)
    old_drift = {vocab.name: boundary_drift(vocab, bundle.state, updated, bundle.scale)
                 for vocab in bundle.vocabularies}
    if max(old_drift.values()) >= 1e-8:
        raise ArithmeticError("The extended update exceeded the protected logit tolerance.")
    report = {"task": target.vocab.name,
              "new_before": accuracy(target.test, target.vocab, bundle.state, bundle.scale),
              "new_after": accuracy(target.test, target.vocab, updated, bundle.scale),
              "max_centered_coefficient_change": old_drift, "preview": preview}
    return report, Bundle(updated, (*bundle.vocabularies, target.vocab), bundle.scale)


def classify(bundle, task, image, backbone, top=5):
    vocab = next((v for v in bundle.vocabularies if v.name == task), None)
    if vocab is None:
        raise ValueError("Choose a vocabulary included in the bundle.")
    score = logits(backbone.image(image), vocab.text_features, bundle.state.vision,
                   bundle.state.text, bundle.scale)[0]
    return [{"class": vocab.classes[i], "score": float(score[i])} for i in score.argsort()[::-1][:top]]
