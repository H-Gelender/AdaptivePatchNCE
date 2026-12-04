"""Networks used by the CycleGAN and its block-based generators."""

from functools import partial

import torch
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator
from torch import nn
from torch.optim import Optimizer, lr_scheduler

from .losses import LOCAL_LOSSES


class BlockConfig(BaseModel):
    """Serializable settings shared by corresponding blocks in both generators."""

    model_config = ConfigDict(extra="forbid")
    loss: Literal["none", "cycle_features", "feature_matching", "embedding_distribution", "gradient", "edge"] = "none"
    loss_weight: float = Field(default=0.0, ge=0)
    lr: float | None = Field(default=None, gt=0)
    period: int = Field(default=1, ge=1)
    phase: int = Field(default=0, ge=0)
    requires_grad: bool = True
    freeze_after_epoch: int | None = Field(default=None, ge=1)

    @model_validator(mode="after")
    def validate_phase(self):
        if self.phase >= self.period:
            raise ValueError("phase must be smaller than period")
        return self


class BlockSpec(BaseModel):
    """Runtime contract for a PyTorch block."""

    model_config = ConfigDict(arbitrary_types_allowed=True, validate_assignment=True)

    layers: nn.Module
    loss: nn.Module | None = None
    loss_weight: float = Field(default=1.0, ge=0)
    lr: float | None = Field(default=None, gt=0)
    period: int = Field(default=1, ge=1)
    phase: int = Field(default=0, ge=0)
    optimizer: Optimizer | None = None
    requires_grad: bool = True
    freeze_after_epoch: int | None = Field(default=None, ge=1)
    metrics: dict = Field(default_factory=dict)
    state: dict = Field(default_factory=dict)

    @model_validator(mode="after")
    def validate_phase(self):
        if self.phase >= self.period:
            raise ValueError("phase must be smaller than period")
        return self


class Block(nn.Module):
    """A registered PyTorch module with a validated local-learning contract.

    Inputs and outputs are passed through forward, not retained between calls:
    a CycleGAN invokes the same generator several times in one training step.
    """

    def __init__(self, spec: BlockSpec):
        super().__init__()
        self.spec = spec
        self.layers = spec.layers
        self.loss = spec.loss
        self.layers.requires_grad_(spec.requires_grad)

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        return self.layers(input)

    def should_update(self, step: int) -> bool:
        return (self.spec.requires_grad and any(p.requires_grad for p in self.layers.parameters())
                and step % self.spec.period == self.spec.phase)


def get_norm_layer(norm_type):
    if norm_type == "instance":
        return partial(nn.InstanceNorm2d, affine=False, track_running_stats=False)
    if norm_type == "batch":
        return partial(nn.BatchNorm2d, affine=True, track_running_stats=True)
    if norm_type == "syncbatch":
        return partial(nn.SyncBatchNorm, affine=True, track_running_stats=True)
    if norm_type == "none":
        return nn.Identity
    raise ValueError(f"Unknown normalization: {norm_type}")


def get_scheduler(optimizer, opt):
    if opt.lr_policy == "linear":
        def decay(epoch):
            return 1.0 - max(0, epoch + opt.epoch_count - opt.n_epochs) / (opt.n_epochs_decay + 1)
        return lr_scheduler.LambdaLR(optimizer, lr_lambda=decay)
    if opt.lr_policy == "step":
        return lr_scheduler.StepLR(optimizer, step_size=opt.lr_decay_iters, gamma=0.1)
    if opt.lr_policy == "plateau":
        return lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.2, threshold=0.01, patience=5)
    if opt.lr_policy == "cosine":
        return lr_scheduler.CosineAnnealingLR(optimizer, T_max=opt.n_epochs, eta_min=0)
    raise ValueError(f"Unknown learning rate policy: {opt.lr_policy}")


def init_weights(net, init_type="normal", init_gain=0.02):
    def initialize(layer):
        if isinstance(layer, (nn.Conv2d, nn.ConvTranspose2d, nn.Linear)):
            if init_type == "normal":
                nn.init.normal_(layer.weight, 0.0, init_gain)
            elif init_type == "xavier":
                nn.init.xavier_normal_(layer.weight, gain=init_gain)
            elif init_type == "kaiming":
                nn.init.kaiming_normal_(layer.weight, a=0, mode="fan_in")
            elif init_type == "orthogonal":
                nn.init.orthogonal_(layer.weight, gain=init_gain)
            else:
                raise ValueError(f"Unknown initialization: {init_type}")
            if layer.bias is not None:
                nn.init.zeros_(layer.bias)
        elif isinstance(layer, (nn.BatchNorm2d, nn.SyncBatchNorm)) and layer.affine:
            nn.init.normal_(layer.weight, 1.0, init_gain)
            nn.init.zeros_(layer.bias)
    net.apply(initialize)


class ResnetBlock(nn.Module):
    def __init__(self, channels, norm, use_bias, dropout):
        super().__init__()
        layers = [nn.ReflectionPad2d(1), nn.Conv2d(channels, channels, 3, bias=use_bias),
                  norm(channels), nn.ReLU(True)]
        if dropout:
            layers.append(nn.Dropout(0.5))
        layers += [nn.ReflectionPad2d(1), nn.Conv2d(channels, channels, 3, bias=use_bias), norm(channels)]
        self.layers = nn.Sequential(*layers)

    def forward(self, x):
        return x + self.layers(x)


class ResnetGenerator(nn.Module):
    """The existing ResNet, grouped by feature depth for future nested learning."""

    def __init__(self, input_nc, output_nc, channels, norm, dropout, n_blocks, block_configs=None):
        super().__init__()
        bias = getattr(norm, "func", norm) == nn.InstanceNorm2d

        def down(in_channels, out_channels):
            return [nn.Conv2d(in_channels, out_channels, 3, stride=2, padding=1, bias=bias),
                    norm(out_channels), nn.ReLU(True)]

        def up(in_channels, out_channels):
            return [nn.ConvTranspose2d(in_channels, out_channels, 3, stride=2, padding=1,
                                       output_padding=1, bias=bias), norm(out_channels), nn.ReLU(True)]

        groups = {
            "encoder_low_features": [nn.ReflectionPad2d(3), nn.Conv2d(input_nc, channels, 7, bias=bias),
                                     norm(channels), nn.ReLU(True), *down(channels, channels * 2)],
            "encoder_high_features": down(channels * 2, channels * 4),
            "bottleneck": [ResnetBlock(channels * 4, norm, bias, dropout) for _ in range(n_blocks)],
            "decoder_high_features": up(channels * 4, channels * 2),
            "decoder_low_features": [*up(channels * 2, channels), nn.ReflectionPad2d(3),
                                     nn.Conv2d(channels, output_nc, 7), nn.Tanh()],
        }
        block_configs = block_configs or {}
        unknown = set(block_configs) - groups.keys()
        if unknown:
            raise ValueError(f"Unknown blocks: {sorted(unknown)}")
        self.block_configs = {name: BlockConfig.model_validate(block_configs.get(name, {})) for name in groups}
        self.blocks = nn.ModuleDict({
            name: Block(BlockSpec(layers=nn.Sequential(*layers),
                                  loss=LOCAL_LOSSES[self.block_configs[name].loss]()
                                  if self.block_configs[name].loss != "none" else None,
                                  **self.block_configs[name].model_dump(exclude={"loss"})))
            for name, layers in groups.items()
        })

    def forward(self, x, return_features=False):
        features = {}
        for name, block in self.blocks.items():
            x = block(x)
            if return_features:
                features[name] = x
        return (x, features) if return_features else x


def define_G(input_nc, output_nc, ngf, netG, norm="instance", use_dropout=False, block_configs=None):
    blocks = {"resnet_6blocks": 6, "resnet_9blocks": 9}
    if netG not in blocks:
        raise ValueError(f"Unsupported generator: {netG}")
    return ResnetGenerator(input_nc, output_nc, ngf, get_norm_layer(norm), use_dropout, blocks[netG], block_configs)


class PatchDiscriminator(nn.Module):
    def __init__(self, input_nc, channels, n_layers, norm):
        super().__init__()
        bias = getattr(norm, "func", norm) == nn.InstanceNorm2d
        layers = [nn.Conv2d(input_nc, channels, 4, stride=2, padding=1), nn.LeakyReLU(0.2, True)]
        previous = 1
        for index in range(1, n_layers + 1):
            current = min(2 ** index, 8)
            stride = 1 if index == n_layers else 2
            layers += [nn.Conv2d(channels * previous, channels * current, 4, stride, 1, bias=bias),
                       norm(channels * current), nn.LeakyReLU(0.2, True)]
            previous = current
        layers.append(nn.Conv2d(channels * previous, 1, 4, padding=1))
        self.model = nn.Sequential(*layers)

    def forward(self, x, return_features=False):
        if return_features:
            features = self.model[:-1](x)
            return self.model[-1](features), features
        return self.model(x)


def define_D(input_nc, ndf, netD, n_layers_D=3, norm="instance"):
    if netD not in ("basic", "n_layers"):
        raise ValueError(f"Unsupported discriminator: {netD}")
    return PatchDiscriminator(input_nc, ndf, 3 if netD == "basic" else n_layers_D, get_norm_layer(norm))
