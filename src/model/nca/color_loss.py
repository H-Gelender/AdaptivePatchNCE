"""Differentiable CIE Lab conversion and color reconstruction loss."""

import torch
from torch import Tensor, nn


def rgb_to_lab(rgb: Tensor) -> Tensor:
    """Convert sRGB [0, 1] tensors of shape N x 3 x H x W to CIE Lab (D65)."""
    if rgb.ndim != 4 or rgb.shape[1] != 3:
        raise ValueError("Expected an RGB tensor of shape (N, 3, H, W)")
    rgb = rgb.clamp(0, 1)
    linear_rgb = torch.where(
        rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055).pow(2.4)
    )
    matrix = rgb.new_tensor([
        [0.4124564, 0.3575761, 0.1804375],
        [0.2126729, 0.7151522, 0.0721750],
        [0.0193339, 0.1191920, 0.9503041],
    ])
    xyz = torch.einsum("ij,bjhw->bihw", matrix, linear_rgb)
    white = rgb.new_tensor([0.95047, 1.0, 1.08883]).view(1, 3, 1, 1)
    ratio = xyz / white
    delta = 6.0 / 29.0
    transformed = torch.where(
        ratio > delta ** 3,
        ratio.clamp_min(1e-10).pow(1.0 / 3.0),
        ratio / (3 * delta ** 2) + 4.0 / 29.0,
    )
    x, y, z = transformed.unbind(dim=1)
    return torch.stack((116 * y - 16, 500 * (x - y), 200 * (y - z)), dim=1)


class LabColorLoss(nn.Module):
    """Weighted L1 error in normalized Lab lightness and chroma channels."""

    def __init__(self, lightness_weight: float = 1.0, chroma_weight: float = 2.0) -> None:
        super().__init__()
        if lightness_weight < 0 or chroma_weight < 0:
            raise ValueError("Lab weights must be non-negative")
        if lightness_weight + chroma_weight == 0:
            raise ValueError("At least one Lab weight must be positive")
        self.lightness_weight = lightness_weight
        self.chroma_weight = chroma_weight

    def forward(self, prediction: Tensor, target: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """Return weighted loss, normalized lightness error and chroma error."""
        prediction_lab = rgb_to_lab((prediction + 1) / 2)
        target_lab = rgb_to_lab((target + 1) / 2)
        lightness = (prediction_lab[:, :1] - target_lab[:, :1]).abs().mean() / 100
        chroma = (prediction_lab[:, 1:] - target_lab[:, 1:]).abs().mean() / 128
        total = self.lightness_weight * lightness + self.chroma_weight * chroma
        return total, lightness, chroma
