"""Spatially invariant color summaries for IHC domain adaptation."""

import torch
from torch import Tensor
from torch.nn import functional as F

from src.model.nca.color_loss import rgb_to_lab


def lab_color_moments(image: Tensor) -> Tensor:
    """Return batch-level Lab mean and standard deviation, independent of position."""
    rgb = ((image + 1) / 2).clamp(0, 1)
    lab = rgb_to_lab(rgb)
    scale = lab.new_tensor([100.0, 128.0, 128.0]).view(1, 3, 1, 1)
    lab = lab / scale
    return torch.cat((lab.mean(dim=(0, 2, 3)), lab.std(dim=(0, 2, 3), unbiased=False)))


def ihc_color_moment_loss(generated: Tensor, real: Tensor) -> Tensor:
    """Match color summaries; no generated/real pixels are aligned or paired."""
    return F.l1_loss(lab_color_moments(generated), lab_color_moments(real).detach())
