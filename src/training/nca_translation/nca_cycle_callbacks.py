"""Visual and CSV reporting for HE-to-IHC NCA CycleGAN training."""

import csv
from pathlib import Path
from typing import Any

import lightning.pytorch as pl
import matplotlib
import torch
from torch import Tensor

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def save_translation_preview(he: Tensor, generated: Tensor, ihc: Tensor, path: Path) -> None:
    """Save one HE, generated IHC and paired IHC comparison."""
    path.parent.mkdir(parents=True, exist_ok=True)
    figure, axes = plt.subplots(1, 3, figsize=(12, 4), constrained_layout=True)
    for axis, image, title in zip(
        axes, (he, generated, ihc), ("HE input", "Generated IHC", "Paired IHC")
    ):
        image = ((image.detach().float().cpu() + 1) / 2).clamp(0, 1)
        axis.imshow(image.permute(1, 2, 0).numpy())
        axis.set_title(title)
        axis.axis("off")
    figure.savefig(path, dpi=120)
    plt.close(figure)


def plot_cycle_metrics(csv_path: Path, output_path: Path) -> None:
    """Plot generator, discriminator, cycle and validation metrics by step."""
    if not csv_path.exists():
        return
    names = ("train/generator", "train/discriminator", "train/cycle_he",
             "train/cycle_ihc", "train/nce_he", "train/nce_ihc",
             "val/fid", "val/ssim", "val/psnr")
    values: dict[str, list[tuple[int, float]]] = {name: [] for name in names}
    with csv_path.open(encoding="utf-8", newline="") as file:
        for row in csv.DictReader(file):
            if row.get("step", "") == "":
                continue
            for name in names:
                if row.get(name, "") != "":
                    values[name].append((int(row["step"]) + 1, float(row[name])))
    if not any(values.values()):
        return
    figure, axes = plt.subplots(2, 3, figsize=(14, 8), constrained_layout=True)
    preservation = (
        ("train/nce_he", "train/nce_ihc")
        if values["train/nce_he"] else ("train/cycle_he", "train/cycle_ihc")
    )
    groups = (("train/generator", "train/discriminator"),
              preservation, ("val/fid",),
              ("val/ssim",), ("val/psnr",))
    for axis, group in zip(axes.flat, groups):
        for name in group:
            if values[name]:
                xs, ys = zip(*values[name])
                axis.plot(xs, ys, label=name)
        axis.set_xlabel("Optimizer step")
        axis.grid(alpha=0.25)
        if axis.lines:
            axis.legend()
    if values["train/nce_he"] and values["train/cycle_he"]:
        axis = axes.flat[-1]
        for name in ("train/cycle_he", "train/cycle_ihc"):
            if values[name]:
                xs, ys = zip(*values[name])
                axis.plot(xs, ys, label=name)
        axis.set_xlabel("Optimizer step")
        axis.grid(alpha=0.25)
        axis.legend()
    else:
        axes.flat[-1].axis("off")
    figure.savefig(output_path, dpi=140)
    plt.close(figure)


class CyclePreviewCallback(pl.Callback):
    """Write one fixed visual sample and update curves at each validation."""

    def __init__(self) -> None:
        super().__init__()
        self.sample: tuple[Tensor, Tensor, Tensor] | None = None

    def on_validation_epoch_start(self, trainer: pl.Trainer, pl_module: pl.LightningModule) -> None:
        self.sample = None

    def on_validation_batch_end(
        self, trainer: pl.Trainer, pl_module: pl.LightningModule, outputs: Any,
        batch: dict[str, Tensor], batch_idx: int, dataloader_idx: int = 0,
    ) -> None:
        if trainer.sanity_checking or not trainer.is_global_zero or self.sample is not None:
            return
        self.sample = tuple(
            image[0].detach().cpu().clone()
            for image in (batch["A"], outputs["prediction"], batch["B"])
        )

    def on_validation_end(self, trainer: pl.Trainer, pl_module: pl.LightningModule) -> None:
        if trainer.sanity_checking or not trainer.is_global_zero or trainer.logger is None:
            return
        if trainer.logger.log_dir is None:
            return
        directory = Path(trainer.logger.log_dir)
        if self.sample is not None:
            path = directory / "samples" / f"step_{trainer.global_step:08d}.png"
            save_translation_preview(*self.sample, path)
        trainer.logger.save()
        plot_cycle_metrics(directory / "metrics.csv", directory / "metrics.png")

    def on_fit_end(self, trainer: pl.Trainer, pl_module: pl.LightningModule) -> None:
        if trainer.is_global_zero and trainer.logger is not None and trainer.logger.log_dir:
            trainer.logger.save()
            directory = Path(trainer.logger.log_dir)
            plot_cycle_metrics(directory / "metrics.csv", directory / "metrics.png")
