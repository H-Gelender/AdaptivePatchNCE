"""Visual previews and loss plots for the IHC restoration experiment."""

import csv
from pathlib import Path
from typing import Any

import lightning.pytorch as pl
import matplotlib
import torch
from torch import Tensor
from torchmetrics.functional.image import structural_similarity_index_measure

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def save_restoration_preview(
    target: Tensor, altered: Tensor, output: Tensor, path: Path, mode: str
) -> None:
    """Save one labeled original, alteration and reconstruction triplet."""
    path.parent.mkdir(parents=True, exist_ok=True)
    figure, axes = plt.subplots(1, 3, figsize=(12, 4), constrained_layout=True)
    for axis, image, title in zip(
        axes, (target, altered, output), ("Original IHC", f"Input: {mode}", "Reconstruction")
    ):
        image = ((image.detach().float().cpu() + 1) / 2).clamp(0, 1)
        axis.imshow(image.permute(1, 2, 0).numpy())
        axis.set_title(title)
        axis.axis("off")
    figure.savefig(path, dpi=120)
    plt.close(figure)



def save_restoration_grid(
    samples: dict[str, tuple[Tensor, Tensor, Tensor]],
    path: Path,
    step: int,
) -> None:
    """Save all validation examples and their per-image metrics in one figure."""
    if not samples:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    figure, axes = plt.subplots(
        len(samples), 3, figsize=(12, 3.8 * len(samples)),
        squeeze=False, constrained_layout=True,
    )
    figure.suptitle(f"IHC restoration - step {step}", fontsize=16)
    for row, (mode, images) in enumerate(samples.items()):
        target, altered, prediction = [
            ((image.detach().float().cpu() + 1) / 2).clamp(0, 1)
            for image in images
        ]
        l1 = torch.nn.functional.l1_loss(prediction, target).item()
        ssim = structural_similarity_index_measure(
            prediction.unsqueeze(0), target.unsqueeze(0), data_range=1.0
        ).item()
        for column, image in enumerate((target, altered, prediction)):
            axis = axes[row, column]
            axis.imshow(image.permute(1, 2, 0).numpy())
            axis.axis("off")
        axes[row, 0].set_title(f"Original IHC ({mode})", fontsize=10)
        axes[row, 1].set_title("Input", fontsize=10)
        axes[row, 2].set_title(
            f"Reconstruction\nSSIM {ssim:.3f} | L1 {l1:.3f}", fontsize=10
        )
    figure.savefig(path, dpi=120)
    plt.close(figure)


def plot_restoration_metrics(csv_path: Path, output: Path) -> None:
    """Plot train and validation metrics against optimizer steps."""
    if not csv_path.exists():
        return
    names = (
        "train/loss", "val/loss", "train/l1", "val/l1",
        "train/mse", "val/mse", "train/lab", "val/lab",
        "train/ssim", "val/ssim",
    )
    values: dict[str, list[tuple[int, float]]] = {name: [] for name in names}
    with csv_path.open(newline="", encoding="utf-8") as file:
        for row in csv.DictReader(file):
            if row.get("step", "") == "":
                continue
            for name in names:
                if row.get(name, "") != "":
                    values[name].append((int(row["step"]) + 1, float(row[name])))
    if not any(values.values()):
        return
    figure, axes = plt.subplots(2, 2, figsize=(11, 8), constrained_layout=True)
    color_metric = "lab" if values["train/lab"] or values["val/lab"] else "mse"
    for axis, metric in zip(axes.flat, ("loss", "l1", color_metric, "ssim")):
        for split in ("train", "val"):
            points = values[f"{split}/{metric}"]
            if points:
                x, y = zip(*points)
                axis.plot(x, y, label=split)
        axis.set_title(metric.upper())
        axis.set_xlabel("Optimizer step")
        axis.grid(alpha=0.25)
        if axis.lines:
            axis.legend()
    figure.savefig(output, dpi=150)
    plt.close(figure)


class RestorationCallback(pl.Callback):
    """Save a single validation overview and refresh plots each validation."""

    def __init__(self) -> None:
        super().__init__()
        self.samples: dict[str, tuple[Tensor, Tensor, Tensor]] = {}

    def on_validation_epoch_start(
        self, trainer: pl.Trainer, pl_module: pl.LightningModule
    ) -> None:
        self.samples.clear()

    def on_validation_batch_end(
        self, trainer: pl.Trainer, pl_module: pl.LightningModule,
        outputs: Any, batch: dict[str, Any], batch_idx: int, dataloader_idx: int = 0,
    ) -> None:
        if (trainer.sanity_checking or not trainer.is_global_zero
                or trainer.logger is None or trainer.logger.log_dir is None):
            return
        if not isinstance(outputs, dict):
            return
        for index, mode in enumerate(batch["mode"]):
            if mode not in self.samples:
                self.samples[mode] = tuple(
                    image[index].detach().float().cpu().clone()
                    for image in (
                        batch["target"], batch["input"], outputs["prediction"]
                    )
                )

    def update_plot(self, trainer: pl.Trainer) -> None:
        if (trainer.is_global_zero and trainer.logger is not None
                and trainer.logger.log_dir is not None):
            trainer.logger.save()
            directory = Path(trainer.logger.log_dir)
            plot_restoration_metrics(directory / "metrics.csv", directory / "losses.png")

    def on_validation_end(
        self, trainer: pl.Trainer, pl_module: pl.LightningModule
    ) -> None:
        if trainer.sanity_checking:
            return
        if (
            trainer.is_global_zero and trainer.logger is not None
            and trainer.logger.log_dir is not None and self.samples
        ):
            filename = f"step_{trainer.global_step:08d}.png"
            path = Path(trainer.logger.log_dir) / "samples" / filename
            save_restoration_grid(self.samples, path, trainer.global_step)
        self.update_plot(trainer)

    def on_fit_end(self, trainer: pl.Trainer, pl_module: pl.LightningModule) -> None:
        self.update_plot(trainer)
