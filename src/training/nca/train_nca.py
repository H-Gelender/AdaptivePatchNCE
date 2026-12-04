"""Train an NCA to reconstruct IHC images from controlled corruptions."""

import argparse
from pathlib import Path
from typing import Any

import lightning.pytorch as pl
import torch
import yaml
from lightning.pytorch.loggers import CSVLogger
from torch import Tensor
from torch.nn import functional as F
from torchmetrics.functional.image import structural_similarity_index_measure

from src.model.nca.color_loss import LabColorLoss
from src.model.nca.med_nca import MedNCA, crop_batch
from src.model.nca.stain_nca import StainNCA
from src.training.nca.nca_callbacks import RestorationCallback
from src.training.common.nca_checkpoint import ValidationCheckpoint
from src.training.nca.nca_data import build_ihc_loaders


def restoration_metrics(prediction: Tensor, target: Tensor) -> dict[str, Tensor]:
    """Compute pixel errors and SSIM on images normalized to [0, 1]."""
    prediction = ((prediction + 1) / 2).clamp(0, 1)
    target = ((target + 1) / 2).clamp(0, 1)
    return {
        "l1": F.l1_loss(prediction, target),
        "mse": F.mse_loss(prediction, target),
        "ssim": structural_similarity_index_measure(prediction, target, data_range=1.0),
    }


class NCAModule(pl.LightningModule):
    """Restore corrupted IHC images using pixel and structural losses."""

    def __init__(self, config: dict[str, Any]) -> None:
        super().__init__()
        self.save_hyperparameters()
        self.config = config
        self.loss_mode = config.get("loss_mode", "rgb_l1")
        if self.loss_mode not in ("rgb_l1", "lab"):
            raise ValueError(f"Unknown loss_mode: {self.loss_mode}")
        self.lab_loss = LabColorLoss(
            config.get("lab_lightness_weight", 1.0),
            config.get("lab_chroma_weight", 2.0),
        )
        self.architecture = config.get("architecture", "stain_nca")
        if self.architecture == "med_nca":
            self.nca = MedNCA(
                channels=config["channels"], hidden=config["hidden"],
                fire_rate=config["fire_rate"], scale_factor=config["scale_factor"],
            )
        elif self.architecture == "stain_nca":
            self.nca = StainNCA(
                config["channels"], config["hidden"], config["fire_rate"]
            )
        else:
            raise ValueError(f"Unknown architecture: {self.architecture}")

    def configure_optimizers(self) -> Any:
        if self.architecture == "med_nca":
            optimizer = torch.optim.Adam(
                self.nca.parameters(), lr=self.config["lr"], betas=(0.5, 0.5)
            )
            scheduler = torch.optim.lr_scheduler.ExponentialLR(
                optimizer, gamma=self.config["lr_gamma"]
            )
            return {
                "optimizer": optimizer,
                "lr_scheduler": {"scheduler": scheduler, "interval": "step"},
            }
        return torch.optim.Adam(self.nca.parameters(), lr=self.config["lr"])

    def compute_batch(
        self, batch: dict[str, Any], steps: int, stochastic: bool
    ) -> tuple[Tensor, dict[str, Tensor]]:
        if self.architecture == "med_nca":
            patch_size = self.config["patch_size"] if self.training else None
            prediction, positions = self.nca(
                batch["input"], batch["mask"], steps, patch_size, stochastic
            )
            target = batch["target"]
            if positions is not None:
                target = crop_batch(target, (patch_size, patch_size), positions)
        else:
            prediction = self.nca(batch["input"], steps, batch["mask"], stochastic)
            target = batch["target"]
        metrics = restoration_metrics(prediction, target)
        if self.loss_mode == "lab":
            lab, lightness, chroma = self.lab_loss(prediction, target)
            metrics.update(lab=lab, lab_lightness=lightness, lab_chroma=chroma)
            pixel_loss = lab
        else:
            pixel_loss = metrics["l1"]
        metrics["loss"] = (
            pixel_loss + self.config["lambda_ssim"] * (1 - metrics["ssim"])
        )
        return prediction, metrics

    def training_step(self, batch: dict[str, Any], batch_idx: int) -> Tensor:
        steps = int(torch.randint(
            self.config["steps_min"], self.config["steps_max"] + 1, ()
        ).item())
        _, metrics = self.compute_batch(batch, steps, stochastic=True)
        self.log_dict(
            {f"train/{key}": value for key, value in metrics.items()},
            on_step=True, on_epoch=False, batch_size=len(batch["target"]),
        )
        return metrics["loss"]

    def validation_step(self, batch: dict[str, Any], batch_idx: int) -> dict[str, Tensor]:
        # Fix validation masks while preserving the original stochastic updates.
        devices = [self.device.index] if self.device.type == "cuda" else []
        with torch.random.fork_rng(devices=devices):
            torch.manual_seed(self.config.get("seed", 42) + batch_idx)
            prediction, metrics = self.compute_batch(
                batch, self.config["val_steps"],
                stochastic=self.architecture == "med_nca",
            )
        self.log_dict(
            {f"val/{key}": value for key, value in metrics.items()},
            on_step=False, on_epoch=True, batch_size=len(batch["target"]),
        )
        for mode in set(batch["mode"]):
            indices = [
                index for index, item in enumerate(batch["mode"]) if item == mode
            ]
            per_mode = restoration_metrics(prediction[indices], batch["target"][indices])
            self.log_dict(
                {f"val_{mode}/{key}": value for key, value in per_mode.items()},
                on_step=False, on_epoch=True, batch_size=len(indices),
            )
        return {"prediction": prediction}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("src/training/nca_config.yaml"))
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--fast-dev-run", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    with args.config.open(encoding="utf-8-sig") as file:
        config = yaml.safe_load(file)
    if not 1 <= config["steps_min"] <= config["steps_max"] or config["val_steps"] < 1:
        raise ValueError("Invalid NCA step range")
    if config["lambda_ssim"] < 0:
        raise ValueError("lambda_ssim must be non-negative")
    validation_interval = config.get("val_check_interval")
    if validation_interval is not None and (
        not isinstance(validation_interval, int) or validation_interval < 1
    ):
        raise ValueError("val_check_interval must be a positive step count")
    max_steps = config.get("max_steps", -1)
    if not isinstance(max_steps, int) or isinstance(max_steps, bool) or max_steps == 0 or max_steps < -1:
        raise ValueError("max_steps must be a positive step count or -1")
    steps_per_epoch = config.get("steps_per_epoch")
    if steps_per_epoch is not None and (
        not isinstance(steps_per_epoch, int)
        or isinstance(steps_per_epoch, bool)
        or steps_per_epoch < 1
    ):
        raise ValueError("steps_per_epoch must be a positive integer or null")
    log_interval = config.get("log_every_n_steps", 1)
    if not isinstance(log_interval, int) or log_interval < 1:
        raise ValueError("log_every_n_steps must be a positive step count")
    if args.resume:
        checkpoint = torch.load(args.resume, map_location="cpu", weights_only=False)
        previous = checkpoint["hyper_parameters"]["config"]
        monitoring_keys = {
            "val_check_interval", "val_sample_limit", "log_every_n_steps",
            "max_steps", "steps_per_epoch", "epochs",
        }
        previous_model = {k: v for k, v in previous.items() if k not in monitoring_keys}
        current_model = {k: v for k, v in config.items() if k not in monitoring_keys}
        if previous_model != current_model:
            raise ValueError("Resume requires the same training configuration")
    pl.seed_everything(config["seed"], workers=True)
    train, val = build_ihc_loaders(config)
    if steps_per_epoch is not None and steps_per_epoch > len(train):
        raise ValueError(
            f"steps_per_epoch ({steps_per_epoch}) exceeds the available "
            f"training batches ({len(train)}); reduce steps_per_epoch or "
            "increase the training dataset size"
        )
    model = NCAModule(config)
    run_name = "med_nca_ihc" if model.architecture == "med_nca" else "nca_ihc"
    logger = CSVLogger("outputs", name=run_name)
    checkpoint = ValidationCheckpoint(
        dirpath=Path("checkpoints") / run_name / f"version_{logger.version}",
        filename="step-{step:08d}", auto_insert_metric_name=False,
        monitor="val/loss", mode="min", save_top_k=1, save_last=False,
        save_on_train_epoch_end=False,
    )
    trainer = pl.Trainer(
        max_epochs=config["epochs"], max_steps=max_steps,
        limit_train_batches=steps_per_epoch if steps_per_epoch is not None else 1.0,
        accelerator=config["accelerator"], devices=1,
        precision=config["precision"], logger=logger,
        callbacks=[checkpoint, RestorationCallback()], fast_dev_run=args.fast_dev_run,
        num_sanity_val_steps=0, log_every_n_steps=log_interval,
        val_check_interval=validation_interval if validation_interval else 1.0,
        check_val_every_n_epoch=None if validation_interval else 1,
    )
    trainer.fit(model, train, val, ckpt_path=str(args.resume) if args.resume else None)


if __name__ == "__main__":
    main()
