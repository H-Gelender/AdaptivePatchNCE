"""Patch-wise contrastive loss for source-preserving image translation."""

import torch
from torch import Tensor, nn
from torch.nn import functional as F


class PatchFeatureEncoder(nn.Module):
    """Learn multiscale features and project each sampled patch independently."""

    def __init__(self, base_channels: int = 32, projection_dim: int = 64) -> None:
        super().__init__()
        if base_channels < 1 or projection_dim < 1:
            raise ValueError("Feature and projection sizes must be positive")
        sizes = (base_channels, base_channels * 2, base_channels * 4)
        self.blocks = nn.ModuleList([
            nn.Sequential(nn.Conv2d(3, sizes[0], 3, padding=1), nn.ReLU()),
            nn.Sequential(nn.Conv2d(sizes[0], sizes[1], 3, stride=2, padding=1), nn.ReLU()),
            nn.Sequential(nn.Conv2d(sizes[1], sizes[2], 3, stride=2, padding=1), nn.ReLU()),
        ])
        self.projections = nn.ModuleList([
            nn.Sequential(nn.Linear(size, projection_dim), nn.ReLU(),
                          nn.Linear(projection_dim, projection_dim))
            for size in sizes
        ])

    def forward(self, image: Tensor) -> list[Tensor]:
        features = []
        for block in self.blocks:
            image = block(image)
            features.append(image)
        return features


class PatchNCELoss(nn.Module):
    """Match corresponding locations against other locations of the same image."""

    def __init__(
        self, num_patches: int = 128, temperature: float = 0.07,
        base_channels: int = 32, projection_dim: int = 64,
    ) -> None:
        super().__init__()
        if num_patches < 2 or temperature <= 0:
            raise ValueError("PatchNCE needs at least two patches and a positive temperature")
        self.num_patches = num_patches
        self.temperature = temperature
        self.encoder = PatchFeatureEncoder(base_channels, projection_dim)

    def forward(self, generated: Tensor, source: Tensor) -> Tensor:
        if generated.shape != source.shape or generated.ndim != 4:
            raise ValueError("Generated and source images must have matching BCHW shapes")
        queries = self.encoder(generated)
        with torch.no_grad():
            keys = self.encoder(source)
        losses = []
        for query, key, projection in zip(queries, keys, self.encoder.projections):
            batch, channels, height, width = query.shape
            count = min(self.num_patches, height * width)
            if count < 2:
                raise ValueError("Feature maps must contain at least two spatial locations")
            indices = torch.randperm(height * width, device=query.device)[:count]
            query = query.flatten(2).transpose(1, 2)[:, indices, :]
            key = key.flatten(2).transpose(1, 2)[:, indices, :]
            query = F.normalize(projection(query), dim=-1)
            with torch.no_grad():
                key = F.normalize(projection(key), dim=-1)
            # Each row has one positive on the diagonal and negatives from its own image.
            logits = torch.bmm(query, key.transpose(1, 2)) / self.temperature
            labels = torch.arange(count, device=logits.device).repeat(batch)
            losses.append(F.cross_entropy(logits.reshape(batch * count, count), labels))
        return torch.stack(losses).mean()
