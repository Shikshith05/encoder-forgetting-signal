"""Train two residual CLIP adapters while retaining known task boundaries."""
from dataclasses import dataclass
from math import isfinite

import numpy as np
import torch
import torch.nn.functional as F


@dataclass(frozen=True)
class Adapter:
    vision: np.ndarray
    text: np.ndarray

    @classmethod
    def identity(cls, dimensions):
        identity = np.eye(dimensions)
        return cls(identity, identity.copy())


@dataclass(frozen=True)
class Vocabulary:
    name: str
    classes: tuple[str, ...]
    text_features: np.ndarray


@dataclass(frozen=True)
class Features:
    image: np.ndarray
    labels: np.ndarray


@dataclass(frozen=True)
class Settings:
    epochs: int = 12
    lr: float = 0.002
    batch_size: int = 64
    kl_weight: float = 1.0
    scale: float = 20.0

    def __post_init__(self):
        if not isinstance(self.epochs, int) or not isinstance(self.batch_size, int):
            raise ValueError("Epoch and batch counts must be integers.")
        if not 1 <= self.epochs <= 200 or not 1 <= self.batch_size <= 4096:
            raise ValueError("Use 1–200 epochs and a batch size of 1–4096.")
        if any(not isfinite(x) or x <= 0 for x in (self.lr, self.scale, self.kl_weight)):
            raise ValueError("Learning rate, logit scale, and distillation weight must be positive.")


METHODS = ("protected", "unrestricted", "text-frozen", "joint-distillation")


def centered(vectors):
    return vectors - vectors.mean(axis=0, keepdims=True)


def protected_basis(vocabularies, adapter):
    """Span the differences within each old vocabulary, in its current coordinates."""
    dimensions = adapter.text.shape[0]
    groups = [centered(task.text_features @ adapter.text) for task in vocabularies]
    if not groups:
        return np.empty((dimensions, 0))
    matrix = np.concatenate(groups)
    _, singular, right = np.linalg.svd(matrix, full_matrices=False)
    tolerance = 8 * np.finfo(np.float64).eps * max(matrix.shape) * singular[0]
    return np.ascontiguousarray(right[singular > tolerance].T)


def logits(images, text, vision, language, scale=20.0):
    """Center text scores within the chosen vocabulary and use bilinear logits."""
    return scale * ((np.asarray(images, dtype=np.float64) @ vision)
                    @ centered(np.asarray(text, dtype=np.float64) @ language).T)


def train(initial, vocab, train_data, *, method, settings=Settings(), seed=0,
          old_tasks=(), anchors=(), device="cpu"):
    """Learn one update from the same starting state. Old images are optional anchors for the KL baseline."""
    if method not in METHODS:
        raise ValueError(f"Unknown adaptation method {method!r}.")
    if not len(train_data.image) or len(train_data.image) != len(train_data.labels):
        raise ValueError("Training requires aligned images and labels.")
    if method == "joint-distillation" and len(anchors) != len(old_tasks):
        raise ValueError("Joint distillation requires one anchor set per old vocabulary.")
    basis = protected_basis(old_tasks, initial) if method == "protected" else np.empty((initial.text.shape[0], 0))
    dims, rank = basis.shape
    # Learn in coordinates of the remaining space. This makes projected updates exact
    # by construction and avoids repeatedly projecting dense matrices in the optimizer.
    if rank:
        complete, _ = np.linalg.qr(basis, mode="complete")
        available = np.ascontiguousarray(complete[:, rank:])
    else:
        available = np.eye(dims)
    if not available.shape[1]:
        return initial, {"protected_rank": rank, "free_dimensions": 0,
                         "vision_gradient_retained": 0.0, "text_gradient_retained": 0.0}

    def tensor(array):
        return torch.as_tensor(array, dtype=torch.float32, device=device)

    q = tensor(available)
    source_images = tensor(train_data.image @ initial.vision)
    source_text = tensor(vocab.text_features @ initial.text)
    labels = torch.as_tensor(train_data.labels, dtype=torch.long, device=device)
    free = available.shape[1]
    dv = torch.zeros((dims, free), device=device, requires_grad=True)
    dt = torch.zeros((free, dims), device=device, requires_grad=method != "text-frozen")
    optimizer = torch.optim.AdamW([dv] if method == "text-frozen" else [dv, dt],
                                  lr=settings.lr, weight_decay=0.01)

    def score(images, text):
        image_next = images + (images @ dv) @ q.T
        text_next = text + (text @ q) @ dt
        return settings.scale * (image_next @ (text_next - text_next.mean(dim=0)).T)

    rng = np.random.default_rng(seed)
    anchor_rng = np.random.default_rng(seed + 1)
    probe = np.random.default_rng(seed).permutation(len(labels))[:settings.batch_size]
    probe_ids = torch.as_tensor(probe, device=device)
    preview = {}
    if method == "protected":
        with torch.enable_grad():
            # The gradient before any optimizer step, with each full update restricted
            # to its allowed side of the same orthogonal projector.
            images = source_images[probe_ids]
            text_zero = source_text.detach().clone().requires_grad_()
            image_zero = images.detach().clone().requires_grad_()
            start = settings.scale * (image_zero @ (text_zero - text_zero.mean(dim=0)).T)
            di, dt_feature = torch.autograd.grad(F.cross_entropy(start, labels[probe_ids]), (image_zero, text_zero))
            for name, gradient, projected in (
                ("vision", images.T @ di, images.T @ (di @ q)),
                ("text", source_text.T @ dt_feature, (source_text @ q).T @ dt_feature),
            ):
                norm = torch.linalg.vector_norm(gradient).item()
                preview[f"{name}_gradient_retained"] = float(torch.linalg.vector_norm(projected).item() / norm) if norm else None

    prepared = []
    if method == "joint-distillation":
        for old, data in zip(old_tasks, anchors, strict=True):
            x = tensor(data.image @ initial.vision)
            t = tensor(old.text_features @ initial.text)
            reference = settings.scale * (x @ (t - t.mean(dim=0)).T)
            prepared.append((x, t, reference.softmax(dim=-1)))

    for _ in range(settings.epochs):
        order = rng.permutation(len(labels))
        for offset in range(0, len(order), settings.batch_size):
            batch = torch.as_tensor(order[offset:offset + settings.batch_size], device=device)
            optimizer.zero_grad(set_to_none=True)
            loss = F.cross_entropy(score(source_images[batch], source_text), labels[batch])
            if prepared:
                distances = []
                for x, t, teacher in prepared:
                    ids = torch.as_tensor(anchor_rng.integers(len(x), size=len(batch)), device=device)
                    distances.append(F.kl_div(score(x[ids], t).log_softmax(dim=-1), teacher[ids],
                                              reduction="batchmean"))
                loss = loss + settings.kl_weight * torch.stack(distances).mean()
            if not torch.isfinite(loss):
                raise FloatingPointError("Adaptation diverged. Use a smaller learning rate.")
            loss.backward()
            torch.nn.utils.clip_grad_norm_([dv, dt], 5.0)
            optimizer.step()

    with torch.no_grad():
        # Compose in FP64 using the original orthogonal basis, not its training approximation.
        v_delta = dv.detach().cpu().numpy().astype(np.float64) @ available.T
        t_delta = available @ dt.detach().cpu().numpy().astype(np.float64)
    identity = np.eye(dims)
    return Adapter(initial.vision @ (identity + v_delta),
                   initial.text @ (identity + t_delta)), {
                       "protected_rank": rank, "free_dimensions": free, **preview,
                   }
