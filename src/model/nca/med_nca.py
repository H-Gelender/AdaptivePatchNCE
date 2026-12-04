"""Two-scale Med-NCA architecture adapted for dense prediction.

The backbone follows Kalkhof et al. (2023), using two learned 3x3
perception filters, a pointwise update network, and asynchronous updates.
"""

import torch
from torch import Tensor, nn
from torch.nn import functional as F


class MedNCABackbone(nn.Module):
    """One Med-NCA backbone with immutable input channels."""

    def __init__(
        self,
        channels: int = 32,
        hidden: int = 128,
        input_channels: int = 4,
        fire_rate: float = 0.5,
    ) -> None:
        super().__init__()
        if channels <= input_channels or hidden < 1:
            raise ValueError("Invalid Med-NCA channel dimensions")
        if not 0 < fire_rate <= 1:
            raise ValueError("fire_rate must be in (0, 1]")
        self.channels = channels
        self.input_channels = input_channels
        self.fire_rate = fire_rate
        self.perception_a = nn.Conv2d(
            channels, channels, 3, padding=1, padding_mode="reflect"
        )
        self.perception_b = nn.Conv2d(
            channels, channels, 3, padding=1, padding_mode="reflect"
        )
        self.update = nn.Sequential(
            nn.Conv2d(channels * 3, hidden, 1),
            nn.ReLU(),
            nn.Conv2d(hidden, channels, 1, bias=False),
        )
        nn.init.zeros_(self.update[-1].weight)

    def forward(self, state: Tensor, steps: int, stochastic: bool = True) -> Tensor:
        if steps < 1 or state.shape[1] != self.channels:
            raise ValueError("Invalid state channels or number of steps")
        for _ in range(steps):
            perception = torch.cat(
                (state, self.perception_a(state), self.perception_b(state)), dim=1
            )
            delta = self.update(perception)
            if stochastic:
                delta = delta * (torch.rand_like(state[:, :1]) < self.fire_rate)
            updated = state + delta
            state = torch.cat(
                (state[:, :self.input_channels], updated[:, self.input_channels:]),
                dim=1,
            )
        return state


def crop_batch(
    tensor: Tensor, size: tuple[int, int], positions: list[tuple[int, int]]
) -> Tensor:
    """Crop each batch element at its corresponding spatial position."""
    height, width = size
    if len(positions) != tensor.shape[0]:
        raise ValueError("Expected one crop position per batch element")
    return torch.stack([
        tensor[index, :, top:top + height, left:left + width]
        for index, (top, left) in enumerate(positions)
    ])


class MedNCA(nn.Module):
    """Low-resolution context NCA followed by a high-resolution detail NCA."""

    def __init__(
        self,
        channels: int = 32,
        hidden: int = 128,
        fire_rate: float = 0.5,
        scale_factor: int = 4,
        input_channels: int = 4,
        output_channels: int = 3,
    ) -> None:
        super().__init__()
        if scale_factor < 1 or channels < input_channels + output_channels:
            raise ValueError("Invalid scale or insufficient output channels")
        self.channels = channels
        self.input_channels = input_channels
        self.output_channels = output_channels
        self.scale_factor = scale_factor
        self.low = MedNCABackbone(channels, hidden, input_channels, fire_rate)
        self.high = MedNCABackbone(channels, hidden, input_channels, fire_rate)

    def initial_state(self, image: Tensor) -> Tensor:
        hidden = image.new_zeros(
            (image.shape[0], self.channels - self.input_channels, *image.shape[-2:])
        )
        return torch.cat((image, hidden), dim=1)

    def forward(
        self,
        image: Tensor,
        mask: Tensor,
        steps: int,
        patch_size: int | None = None,
        stochastic: bool = True,
    ) -> tuple[Tensor, list[tuple[int, int]] | None]:
        """Return a full prediction or random training patches and positions."""
        if image.shape[1] + mask.shape[1] != self.input_channels:
            raise ValueError("Input and mask channels do not match model configuration")
        height, width = image.shape[-2:]
        low_size = (height // self.scale_factor, width // self.scale_factor)
        if min(low_size) < 2:
            raise ValueError("Downsampled dimensions must be at least 2")
        inputs = torch.cat((image, mask), dim=1)
        low_image = F.interpolate(inputs, size=low_size, mode="bilinear", align_corners=False)
        low_state = self.low(self.initial_state(low_image), steps, stochastic)
        upsampled = F.interpolate(low_state, size=(height, width), mode="nearest")
        state = torch.cat((inputs, upsampled[:, self.input_channels:]), dim=1)
        positions = None
        if patch_size is not None:
            if patch_size < 11 or patch_size > min(height, width):
                raise ValueError("patch_size must be at least 11 and fit the input")
            positions = [
                (int(torch.randint(height - patch_size + 1, ()).item()),
                 int(torch.randint(width - patch_size + 1, ()).item()))
                for _ in range(image.shape[0])
            ]
            state = crop_batch(state, (patch_size, patch_size), positions)
        state = self.high(state, steps, stochastic)
        start = self.input_channels
        return state[:, start:start + self.output_channels].clamp(-1, 1), positions
