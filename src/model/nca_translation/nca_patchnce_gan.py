"""Two-domain NCA adversarial translation with PatchNCE and optional cycle loss."""

from typing import Any

import torch
from torch import Tensor

from src.model.nca.med_nca import crop_batch
from src.model.nca_translation.nca_cycle_gan import (
    NCACycleGAN,
    adversarial_loss,
    cycle_mse,
)
from src.model.nca_translation.patch_nce import PatchNCELoss
from src.model.nca_translation.color_statistics import ihc_color_moment_loss


class NCAPatchNCEGAN(NCACycleGAN):
    """Learn both translation directions with same-image patch correspondence."""

    def __init__(self, config: dict[str, Any]) -> None:
        super().__init__(config)
        options = {
            "num_patches": config["nce_num_patches"],
            "temperature": config["nce_temperature"],
            "base_channels": config["nce_base_channels"],
            "projection_dim": config["nce_projection_dim"],
        }
        if config.get("lambda_cycle", 0.0) < 0 or config.get("lambda_color", 0.0) < 0:
            raise ValueError("lambda_cycle and lambda_color must be non-negative")
        self.nce_he = PatchNCELoss(**options)
        self.nce_ihc = PatchNCELoss(**options)

    def configure_optimizers(self) -> torch.optim.Optimizer:
        generators = (
            list(self.he_to_ihc.parameters()) + list(self.ihc_to_he.parameters())
            + list(self.nce_he.parameters()) + list(self.nce_ihc.parameters())
        )
        discriminators = list(self.disc_he.parameters()) + list(self.disc_ihc.parameters())
        return torch.optim.Adam(
            [
                {"params": generators, "lr": self.config["lr_generator"]},
                {"params": discriminators, "lr": self.config["lr_discriminator"]},
            ],
            betas=(0.5, 0.999),
        )

    def training_outputs(self, he: Tensor, ihc: Tensor, steps: int) -> dict[str, Tensor]:
        """Translate each domain and retain spatially corresponding source patches."""
        patch = self.config["patch_size"]
        fake_ihc, pos_he = self.generate(self.he_to_ihc, he, steps, patch, True)
        fake_he, pos_ihc = self.generate(self.ihc_to_he, ihc, steps, patch, True)
        outputs = {
            "fake_ihc": fake_ihc, "fake_he": fake_he,
            "source_he": crop_batch(he, (patch, patch), pos_he),
            "source_ihc": crop_batch(ihc, (patch, patch), pos_ihc),
        }
        if self.config.get("lambda_cycle", 0.0) > 0:
            outputs["reconstructed_he"], _ = self.generate(
                self.ihc_to_he, fake_ihc, steps, None, True
            )
            outputs["reconstructed_ihc"], _ = self.generate(
                self.he_to_ihc, fake_he, steps, None, True
            )
        return outputs

    def generator_objective(self, outputs: dict[str, Tensor]) -> dict[str, Tensor]:
        """Compare each generated patch with the corresponding input-domain patch."""
        nce_he = self.nce_he(outputs["fake_ihc"], outputs["source_he"])
        nce_ihc = self.nce_ihc(outputs["fake_he"], outputs["source_ihc"])
        gan_he = adversarial_loss(self.disc_he(outputs["fake_he"]), True)
        gan_ihc = adversarial_loss(self.disc_ihc(outputs["fake_ihc"]), True)
        loss = gan_he + gan_ihc + self.config["lambda_nce"] * (nce_he + nce_ihc)
        metrics = {"nce_he": nce_he, "nce_ihc": nce_ihc,
                   "gan_he": gan_he, "gan_ihc": gan_ihc}
        if self.config.get("lambda_cycle", 0.0) > 0:
            mse_he = cycle_mse(outputs["reconstructed_he"], outputs["source_he"])
            mse_ihc = cycle_mse(outputs["reconstructed_ihc"], outputs["source_ihc"])
            loss = loss + self.config["lambda_cycle"] * (mse_he + mse_ihc)
            metrics.update(cycle_he=mse_he, cycle_ihc=mse_ihc)
        if self.config.get("lambda_color", 0.0) > 0:
            color = ihc_color_moment_loss(outputs["fake_ihc"], outputs["source_ihc"])
            metrics["color_moments"] = color
            loss = loss + self.config["lambda_color"] * color
        metrics["generator"] = loss
        return metrics
