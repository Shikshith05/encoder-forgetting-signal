"""Load the pinned CLIP backbone and extract reusable task embeddings."""
from hashlib import file_digest
from pathlib import Path

import numpy as np
import open_clip
from PIL import Image
from safetensors.torch import load_file
import torch
from torch.nn.functional import normalize
from torch.utils.data import DataLoader, Subset

from clip_retention.core import Features, Vocabulary

MODEL = "ViT-B-32"
WEIGHTS_SHA256 = "e6d1bd7789aa45192b3bf90570a789b478bae1b74ebcce7eddd908e83a2b7c31"
TEMPLATE = "a photo of a {}."


def best_device():
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


class Backbone:
    def __init__(self, weights, device=None):
        path = Path(weights).expanduser()
        with path.open("rb") as handle:
            digest = file_digest(handle, "sha256").hexdigest()
        if digest != WEIGHTS_SHA256:
            raise ValueError("Supply the pinned OpenAI ViT-B/32 OpenCLIP-format weights described in the setup.")
        self.device = device or best_device()
        model, _, self.preprocess = open_clip.create_model_and_transforms(MODEL, force_quick_gelu=True)
        model.load_state_dict(load_file(str(path)), strict=True)
        self.model = model.to(self.device).eval().requires_grad_(False)
        self.tokenizer = open_clip.get_tokenizer(MODEL)

    @torch.inference_mode()
    def vocabulary(self, name, classes, prompts=None):
        classes = tuple(classes)
        texts = [TEMPLATE.format(label.replace("_", " ")) for label in classes] if prompts is None else prompts
        if len(classes) < 2 or len(classes) != len(texts) or len(set(classes)) != len(classes):
            raise ValueError("A vocabulary needs two or more unique classes with one prompt each.")
        features = []
        for part in self.tokenizer(texts).split(64):
            features.append(normalize(self.model.encode_text(part.to(self.device)).float(), dim=-1).cpu())
        return Vocabulary(name, classes, torch.cat(features).numpy())

    @torch.inference_mode()
    def images(self, dataset, indices=None):
        if indices is not None:
            dataset = Subset(dataset, indices)
        loader = DataLoader(dataset, batch_size=64, shuffle=False, num_workers=0)
        vectors, labels = [], []
        for values, targets in loader:
            vectors.append(normalize(self.model.encode_image(values.to(self.device)).float(), dim=-1).cpu())
            labels.append(targets.cpu())
        if not vectors:
            raise ValueError("The image dataset is empty.")
        return Features(torch.cat(vectors).numpy(), torch.cat(labels).numpy())

    @torch.inference_mode()
    def image(self, image):
        values = self.preprocess(image.convert("RGB")).unsqueeze(0).to(self.device)
        vector = normalize(self.model.encode_image(values).float(), dim=-1)
        return vector.cpu().numpy()


class ImageFiles:
    def __init__(self, samples, transform):
        self.samples = samples
        self.transform = transform

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        path, target = self.samples[index]
        with Image.open(path) as image:
            return self.transform(image.convert("RGB")), target
