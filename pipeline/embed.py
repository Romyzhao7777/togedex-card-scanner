"""
Card image embedder using EfficientNet-B0.

Extracts a 1280-dim feature vector from a card image.
The vector captures visual appearance (artwork, colours, layout)
without relying on text/OCR.

Usage:
    from pipeline.embed import Embedder
    embedder = Embedder()
    vec = embedder.encode_file("path/to/card.jpg")   # numpy (1280,)
    vec = embedder.encode_pil(pil_image)
    vec = embedder.encode_batch([pil1, pil2, ...])   # numpy (N, 1280)
"""

from __future__ import annotations

import numpy as np
import torch
import torchvision.transforms as T
from PIL import Image
from torchvision.models import efficientnet_b0, EfficientNet_B0_Weights


# ── Model ────────────────────────────────────────────────────────────────────

class Embedder:
    """EfficientNet-B0 feature extractor. Singleton-safe — load once, reuse."""

    # ImageNet normalisation (EfficientNet was pretrained on ImageNet)
    _TRANSFORM = T.Compose([
        T.Resize(256),
        T.CenterCrop(224),
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406],
                    std=[0.229, 0.224, 0.225]),
    ])

    DIM = 1280  # EfficientNet-B0 penultimate layer output dimension

    def __init__(self):
        weights = EfficientNet_B0_Weights.IMAGENET1K_V1
        model = efficientnet_b0(weights=weights)

        # Remove the classification head — keep only the feature extractor
        # Output of avgpool: (batch, 1280, 1, 1) → flatten → (batch, 1280)
        model.classifier = torch.nn.Identity()

        # MPS (Apple Silicon) > CPU
        if torch.backends.mps.is_available():
            self._device = torch.device("mps")
        else:
            self._device = torch.device("cpu")

        self._model = model.to(self._device).eval()

    # ── Public API ───────────────────────────────────────────────────────────

    def encode_file(self, path: str) -> np.ndarray:
        """Load image from disk and return embedding."""
        img = Image.open(path).convert("RGB")
        return self.encode_pil(img)

    def encode_pil(self, img: Image.Image) -> np.ndarray:
        """Return 1280-dim embedding for a single PIL image."""
        return self.encode_batch([img])[0]

    def encode_bytes(self, data: bytes) -> np.ndarray:
        """Return embedding from raw image bytes (e.g. HTTP response content)."""
        import io
        img = Image.open(io.BytesIO(data)).convert("RGB")
        return self.encode_pil(img)

    def encode_batch(self, images: list[Image.Image]) -> np.ndarray:
        """
        Return (N, 1280) embeddings for a list of PIL images.
        Runs on MPS/CPU; batch size limited by RAM not VRAM.
        """
        tensors = torch.stack([self._TRANSFORM(img) for img in images])
        tensors = tensors.to(self._device)

        with torch.no_grad():
            feats = self._model(tensors)  # (N, 1280)

        vec = feats.cpu().numpy().astype(np.float32)
        # L2-normalise so cosine similarity == dot product
        norms = np.linalg.norm(vec, axis=1, keepdims=True)
        norms = np.where(norms == 0, 1, norms)
        return vec / norms


# ── Convenience singleton ─────────────────────────────────────────────────────
_instance: Embedder | None = None

def get_embedder() -> Embedder:
    """Return a module-level singleton Embedder (loaded once)."""
    global _instance
    if _instance is None:
        _instance = Embedder()
    return _instance
