"""Reusable Canny transformations for normalized RGB histology images."""

from dataclasses import dataclass

import cv2
import numpy as np
import torch
from torch import Tensor


@dataclass(frozen=True)
class CannyConfig:
    """Parameters shared by the edge-only and grayscale overlay modes."""

    low_threshold: int = 20
    high_threshold: int = 40
    edge_strength: float = 0.25

    def __post_init__(self) -> None:
        if not 0 <= self.low_threshold < self.high_threshold <= 255:
            raise ValueError("Canny thresholds must satisfy 0 <= low < high <= 255")
        if not 0 <= self.edge_strength <= 1:
            raise ValueError("Canny edge_strength must be between 0 and 1")


def canny_image(image: Tensor, mode: str, config: CannyConfig) -> Tensor:
    """Transform a CPU RGB tensor in [-1, 1] into a three-channel Canny image.

    ``canny_edges`` returns the binary edge map. ``canny`` preserves grayscale
    intensities and darkens detected edges by the configured strength.
    """
    if mode not in ("canny", "canny_edges"):
        raise ValueError(f"Unsupported Canny mode: {mode}")
    if image.ndim != 3 or image.shape[0] != 3 or image.device.type != "cpu":
        raise ValueError("Expected an RGB tensor of shape (3, H, W) on CPU")
    rgb = ((image.permute(1, 2, 0).numpy() + 1) * 127.5).clip(0, 255)
    gray = cv2.cvtColor(rgb.astype(np.uint8), cv2.COLOR_RGB2GRAY)
    edges = cv2.Canny(gray, config.low_threshold, config.high_threshold)
    if mode == "canny_edges":
        result = edges.astype(np.float32) / 255.0
    else:
        result = gray.astype(np.float32) / 255.0
        result *= 1.0 - config.edge_strength * (edges > 0)
    return torch.from_numpy(result).unsqueeze(0).repeat(3, 1, 1) * 2 - 1
