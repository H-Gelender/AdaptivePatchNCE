"""Losses for CycleGAN images and intermediate feature maps."""

from pydantic import BaseModel, ConfigDict, Field
from torch import nn
from torch.nn import functional as F
from torchmetrics.functional.image import structural_similarity_index_measure


class GlobalLossConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    content_consistency: float = Field(default=0.0, ge=0)
    ssim: float = Field(default=0.0, ge=0)
    gradient: float = Field(default=0.0, ge=0)
    edge: float = Field(default=0.0, ge=0)


class GANLoss(nn.Module):
    def __init__(self, gan_mode):
        super().__init__()
        if gan_mode not in ("lsgan", "vanilla"):
            raise ValueError(f"Unsupported GAN loss: {gan_mode}")
        self.loss = nn.MSELoss() if gan_mode == "lsgan" else nn.BCEWithLogitsLoss()

    def forward(self, prediction, target_is_real):
        return self.loss(prediction, prediction.new_full(prediction.shape, float(target_is_real)))


class ContentConsistencyLoss(nn.Module):
    """Pointwise consistency for images or corresponding feature maps."""

    def forward(self, generated, target):
        return F.l1_loss(generated, target)


class FeatureMatchingLoss(ContentConsistencyLoss):
    """L1 matching of aligned feature maps produced by the same block."""


class EmbeddingDistributionLoss(nn.Module):
    """Match per-image, per-channel means and standard deviations."""

    def forward(self, generated, target):
        dimensions = tuple(range(2, generated.ndim))
        generated_mean, target_mean = generated.mean(dim=dimensions), target.mean(dim=dimensions)
        generated_std = (generated.var(dim=dimensions, unbiased=False) + 1e-8).sqrt()
        target_std = (target.var(dim=dimensions, unbiased=False) + 1e-8).sqrt()
        return F.l1_loss(generated_mean, target_mean) + F.l1_loss(generated_std, target_std)


def spatial_gradients(x):
    return x[..., 1:] - x[..., :-1], x[..., 1:, :] - x[..., :-1, :]


class GradientLoss(nn.Module):
    """Compare signed horizontal and vertical finite differences."""

    def forward(self, generated, target):
        generated_gradients, target_gradients = spatial_gradients(generated), spatial_gradients(target)
        return sum(F.l1_loss(a, b) for a, b in zip(generated_gradients, target_gradients)) / 2


class EdgeLoss(nn.Module):
    """Compare edge strength without constraining gradient polarity."""

    def forward(self, generated, target):
        generated_gradients, target_gradients = spatial_gradients(generated), spatial_gradients(target)
        return sum(F.l1_loss(a.abs(), b.abs()) for a, b in zip(generated_gradients, target_gradients)) / 2


class SSIMLoss(nn.Module):
    """SSIM loss for images in the CycleGAN range [-1, 1]."""

    def forward(self, generated, target):
        return 1 - structural_similarity_index_measure(generated, target, data_range=2.0)


LOCAL_LOSSES = {
    "cycle_features": FeatureMatchingLoss,
    "feature_matching": FeatureMatchingLoss,
    "embedding_distribution": EmbeddingDistributionLoss,
    "gradient": GradientLoss,
    "edge": EdgeLoss,
}

GLOBAL_LOSSES = {
    "content_consistency": ContentConsistencyLoss,
    "ssim": SSIMLoss,
    "gradient": GradientLoss,
    "edge": EdgeLoss,
}
