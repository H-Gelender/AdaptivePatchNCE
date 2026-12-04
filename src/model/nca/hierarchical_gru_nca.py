"""Hierarchical gated NCA inspired by TextNCA, adapted to two-dimensional images."""

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from src.model.nca.med_nca import crop_batch


class GatedNCAStage(nn.Module):
    """Share one local perception and GRU-style rule across stage iterations."""

    def __init__(
        self, channels: int, hidden: int, dilation: int,
        steps_per_stage: int | None = None,
    ) -> None:
        super().__init__()
        if steps_per_stage is not None and steps_per_stage < 1:
            raise ValueError("steps_per_stage must be positive")
        self.step_embeddings = (
            nn.Embedding(steps_per_stage, channels)
            if steps_per_stage is not None else None
        )
        if self.step_embeddings is not None:
            nn.init.normal_(self.step_embeddings.weight, std=0.01)
        self.perception = nn.Conv2d(
            channels + 4, hidden, 3, padding=dilation, dilation=dilation
        )
        self.ffn = nn.Sequential(nn.ReLU(), nn.Conv2d(hidden, channels, 1))
        self.update_gate = nn.Conv2d(channels * 2, channels, 1)
        self.reset_gate = nn.Conv2d(channels * 2, channels, 1)
        self.candidate = nn.Conv2d(channels * 2, channels, 1)

    def forward(self, state: Tensor, condition: Tensor, steps: int) -> Tensor:
        if self.step_embeddings is not None and steps != self.step_embeddings.num_embeddings:
            raise ValueError("The stage must use exactly its trained number of steps")
        for step in range(steps):
            perceived_state = state
            if self.step_embeddings is not None:
                embedding = self.step_embeddings.weight[step].view(1, -1, 1, 1)
                perceived_state = state + embedding
            perception = self.ffn(
                self.perception(torch.cat((perceived_state, condition), dim=1))
            )
            features = torch.cat((state, perception), dim=1)
            update = torch.sigmoid(self.update_gate(features))
            reset = torch.sigmoid(self.reset_gate(features))
            candidate = torch.tanh(self.candidate(torch.cat((reset * state, perception), dim=1)))
            state = (1 - update) * state + update * candidate
        return state


class HierarchicalGRUNCA(nn.Module):
    """Three gated stages; the propagated hidden state is never reinitialized."""

    def __init__(
        self, channels: int = 12, hidden: int = 64, fire_rate: float = 0.5,
        scale_factor: int = 4, input_channels: int = 4, output_channels: int = 3,
        steps_per_stage: int | None = None,
    ) -> None:
        super().__init__()
        if channels < 1 or hidden < 1 or scale_factor < 1 or input_channels != 4:
            raise ValueError("Invalid hierarchical NCA dimensions")
        self.scale_factor = scale_factor
        self.steps_per_stage = steps_per_stage
        self.initial = nn.Conv2d(input_channels, channels, 1)
        self.stages = nn.ModuleList(
            [
                GatedNCAStage(channels, hidden, dilation, steps_per_stage)
                for dilation in (1, 2, 4)
            ]
        )
        self.output = nn.Conv2d(channels, output_channels, 1)

    @staticmethod
    def stage_steps(steps: int) -> tuple[int, int, int]:
        if steps < 3:
            raise ValueError("At least one step per stage is required")
        quotient, remainder = divmod(steps, 3)
        return tuple(quotient + int(i < remainder) for i in range(3))

    def forward(
        self, image: Tensor, mask: Tensor, steps: int, patch_size: int | None = None,
        stochastic: bool = True,
    ) -> tuple[Tensor, list[tuple[int, int]] | None]:
        """Propagate a single state from coarse to fine and through all stages."""
        counts = self.stage_steps(steps)
        if self.steps_per_stage is not None and counts != (self.steps_per_stage,) * 3:
            raise ValueError("Total steps must equal three times steps_per_stage")
        height, width = image.shape[-2:]
        low_size = (height // self.scale_factor, width // self.scale_factor)
        if min(low_size) < 2:
            raise ValueError("Downsampled dimensions must be at least two")
        condition = torch.cat((image, mask), dim=1)
        low_condition = F.interpolate(condition, size=low_size, mode="bilinear", align_corners=False)
        state = self.initial(low_condition)
        state = self.stages[0](state, low_condition, counts[0])
        state = F.interpolate(state, size=(height, width), mode="nearest")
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
            condition = crop_batch(condition, (patch_size, patch_size), positions)
        for stage, count in zip(self.stages[1:], counts[1:]):
            state = stage(state, condition, count)
        return torch.tanh(self.output(state)), positions
