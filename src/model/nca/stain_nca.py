"""Input-conditioned neural cellular automaton for image restoration."""

import torch
from torch import Tensor, nn
from torch.nn import functional as F


class StainNCA(nn.Module):
    """Apply a shared local update rule to an image and hidden cell states."""

    def __init__(
        self, channels: int = 12, hidden: int = 64, fire_rate: float = 0.5
    ) -> None:
        super().__init__()
        if channels < 3 or hidden < 1 or not 0 < fire_rate <= 1:
            raise ValueError("Invalid NCA channels, hidden size or fire rate")
        self.channels = channels
        self.fire_rate = fire_rate
        filters = torch.tensor(
            [
                [[0, 0, 0], [0, 1, 0], [0, 0, 0]],
                [[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]],
                [[-1, -2, -1], [0, 0, 0], [1, 2, 1]],
                [[0, 1, 0], [1, -4, 1], [0, 1, 0]],
            ],
            dtype=torch.float32,
        )
        filters[1:3] /= 8
        self.register_buffer("filters", filters[:, None])
        self.update = nn.Sequential(
            nn.Conv2d(channels * 4 + 4, hidden, 1),
            nn.ReLU(),
            nn.Conv2d(hidden, channels, 1),
        )
        nn.init.zeros_(self.update[-1].weight)
        nn.init.zeros_(self.update[-1].bias)

    def forward(
        self,
        image: Tensor,
        steps: int = 8,
        damage_mask: Tensor | None = None,
        stochastic: bool | None = None,
    ) -> Tensor:
        if steps < 1:
            raise ValueError("steps must be positive")
        if damage_mask is None:
            damage_mask = image.new_zeros((image.shape[0], 1, *image.shape[-2:]))
        hidden = image.new_zeros(
            (image.shape[0], self.channels - 3, *image.shape[-2:])
        )
        state = torch.cat((image, hidden), dim=1)
        condition = torch.cat((image, damage_mask), dim=1)
        stochastic = self.training if stochastic is None else stochastic
        for _ in range(steps):
            perception = F.conv2d(
                state,
                self.filters.repeat(self.channels, 1, 1, 1),
                padding=1,
                groups=self.channels,
            )
            delta = self.update(torch.cat((perception, condition), dim=1))
            if stochastic and self.fire_rate < 1:
                delta = delta * (torch.rand_like(state[:, :1]) < self.fire_rate)
            state = state + delta
        return state[:, :3].clamp(-1, 1)
