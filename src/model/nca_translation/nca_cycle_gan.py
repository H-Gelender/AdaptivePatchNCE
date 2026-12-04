"""NCA-based cycle-consistent adversarial translation between HE and IHC."""

from typing import Any

import lightning.pytorch as pl
import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torchmetrics.functional.image import (
    peak_signal_noise_ratio,
    structural_similarity_index_measure,
)

from src.model.nca.med_nca import MedNCA, crop_batch
from src.model.nca.hierarchical_gru_nca import HierarchicalGRUNCA
from src.model.cyclegan.networks import define_D


def cycle_mse(reconstructed: Tensor, source: Tensor) -> Tensor:
    """Measure same-domain cycle reconstruction error on RGB values in [0, 1]."""
    return F.mse_loss((reconstructed + 1) / 2, (source + 1) / 2)


def adversarial_loss(scores: Tensor, real: bool) -> Tensor:
    """Least-squares adversarial objective for an unconditional PatchGAN."""
    labels = torch.ones_like(scores) if real else torch.zeros_like(scores)
    return F.mse_loss(scores, labels)


class NCACycleGAN(pl.LightningModule):
    """Two Med-NCA generators and two target-domain discriminators."""

    def __init__(self, config: dict[str, Any]) -> None:
        super().__init__()
        self.save_hyperparameters()
        self.config = config
        options = {
            "channels": config["channels"], "hidden": config["hidden"],
            "fire_rate": config["fire_rate"], "scale_factor": config["scale_factor"],
        }
        architecture = config.get("generator_architecture", "med_nca")
        if architecture not in ("med_nca", "hierarchical_gru"):
            raise ValueError(f"Unknown generator_architecture: {architecture}")
        if architecture == "hierarchical_gru" and config.get("per_step_embeddings", False):
            options["steps_per_stage"] = config["steps_per_stage"]
        generator = HierarchicalGRUNCA if architecture == "hierarchical_gru" else MedNCA
        self.he_to_ihc = generator(**options)
        self.ihc_to_he = generator(**options)
        self.disc_he = define_D(3, config["discriminator_channels"], "basic")
        self.disc_ihc = define_D(3, config["discriminator_channels"], "basic")
        self.automatic_optimization = False
        self.fid = None
        if config.get("fid_enabled", True):
            from torchmetrics.image.fid import FrechetInceptionDistance
            self.fid = FrechetInceptionDistance(feature=2048, normalize=True).set_dtype(torch.float64)

    def configure_optimizers(self) -> torch.optim.Optimizer:
        generators = list(self.he_to_ihc.parameters()) + list(self.ihc_to_he.parameters())
        discriminators = list(self.disc_he.parameters()) + list(self.disc_ihc.parameters())
        return torch.optim.Adam(
            [
                {"params": generators, "lr": self.config["lr_generator"]},
                {"params": discriminators, "lr": self.config["lr_discriminator"]},
            ],
            betas=(0.5, 0.999),
        )

    @staticmethod
    def generate(
        network: MedNCA | HierarchicalGRUNCA, image: Tensor, steps: int, patch_size: int | None,
        stochastic: bool,
    ) -> tuple[Tensor, list[tuple[int, int]] | None]:
        mask = image.new_zeros((image.shape[0], 1, *image.shape[-2:]))
        return network(image, mask, steps, patch_size, stochastic)

    def training_outputs(self, he: Tensor, ihc: Tensor, steps: int) -> dict[str, Tensor]:
        """Run each forward direction and reconstruct its own source patch."""
        patch = self.config["patch_size"]
        fake_ihc, pos_he = self.generate(self.he_to_ihc, he, steps, patch, True)
        fake_he, pos_ihc = self.generate(self.ihc_to_he, ihc, steps, patch, True)
        source_he = crop_batch(he, (patch, patch), pos_he)
        source_ihc = crop_batch(ihc, (patch, patch), pos_ihc)
        reconstructed_he, _ = self.generate(self.ihc_to_he, fake_ihc, steps, None, True)
        reconstructed_ihc, _ = self.generate(self.he_to_ihc, fake_he, steps, None, True)
        return {
            "fake_ihc": fake_ihc, "fake_he": fake_he,
            "source_he": source_he, "source_ihc": source_ihc,
            "reconstructed_he": reconstructed_he, "reconstructed_ihc": reconstructed_ihc,
        }

    def generator_objective(self, outputs: dict[str, Tensor]) -> dict[str, Tensor]:
        """The only pixel-wise terms compare each cycle to its own source."""
        mse_he = cycle_mse(outputs["reconstructed_he"], outputs["source_he"])
        mse_ihc = cycle_mse(outputs["reconstructed_ihc"], outputs["source_ihc"])
        gan_he = adversarial_loss(self.disc_he(outputs["fake_he"]), True)
        gan_ihc = adversarial_loss(self.disc_ihc(outputs["fake_ihc"]), True)
        loss = gan_he + gan_ihc + self.config["lambda_cycle"] * (mse_he + mse_ihc)
        return {"generator": loss, "cycle_he": mse_he, "cycle_ihc": mse_ihc,
                "gan_he": gan_he, "gan_ihc": gan_ihc}

    def discriminator_objective(self, outputs: dict[str, Tensor]) -> Tensor:
        loss_he = (
            adversarial_loss(self.disc_he(outputs["source_he"]), True)
            + adversarial_loss(self.disc_he(outputs["fake_he"].detach()), False)
        ) / 2
        loss_ihc = (
            adversarial_loss(self.disc_ihc(outputs["source_ihc"]), True)
            + adversarial_loss(self.disc_ihc(outputs["fake_ihc"].detach()), False)
        ) / 2
        return loss_he + loss_ihc

    def training_step(self, batch: dict[str, Tensor], batch_idx: int) -> None:
        optimizer = self.optimizers()
        optimizer.zero_grad()
        outputs = self.training_outputs(batch["A"], batch["B"], self.config["steps"])
        discriminators = (self.disc_he, self.disc_ihc)
        for discriminator in discriminators:
            discriminator.requires_grad_(False)
        try:
            metrics = self.generator_objective(outputs)
            self.manual_backward(metrics["generator"])
        finally:
            for discriminator in discriminators:
                discriminator.requires_grad_(True)
        discriminator_loss = self.discriminator_objective(outputs)
        self.manual_backward(discriminator_loss)
        optimizer.step()
        metrics["discriminator"] = discriminator_loss
        self.log_dict({f"train/{key}": value for key, value in metrics.items()},
                      on_step=True, on_epoch=False, batch_size=len(batch["A"]))

    def on_validation_epoch_start(self) -> None:
        if self.fid is not None:
            self.fid.reset()

    def validation_step(self, batch: dict[str, Tensor], batch_idx: int) -> dict[str, Tensor]:
        devices = [self.device.index] if self.device.type == "cuda" else []
        with torch.random.fork_rng(devices=devices):
            torch.manual_seed(self.config["seed"] + batch_idx)
            fake, _ = self.generate(self.he_to_ihc, batch["A"], self.config["val_steps"], None, True)
        fake_01 = ((fake + 1) / 2).clamp(0, 1)
        ihc_01 = ((batch["B"] + 1) / 2).clamp(0, 1)
        self.log("val/ssim", structural_similarity_index_measure(fake_01, ihc_01, data_range=1.0),
                 on_epoch=True, batch_size=len(fake))
        self.log("val/psnr", peak_signal_noise_ratio(fake_01, ihc_01, data_range=1.0),
                 on_epoch=True, batch_size=len(fake))
        if self.fid is not None:
            self.fid.update(ihc_01, real=True)
            self.fid.update(fake_01, real=False)
        return {"prediction": fake}

    def on_validation_epoch_end(self) -> None:
        if self.fid is not None:
            self.log("val/fid", self.fid.compute(), on_epoch=True, prog_bar=True)
