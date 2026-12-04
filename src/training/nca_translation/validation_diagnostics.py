"""Per-class validation and spatially independent color diagnostics."""

import json
import math
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

import lightning.pytorch as pl
import torch
from torch import Tensor
from torchmetrics.functional.image import peak_signal_noise_ratio, structural_similarity_index_measure

from src.model.nca.color_loss import rgb_to_lab


def class_from_filename(filename: str) -> str:
    """Read the HER2 class encoded in BCI filenames, or mark it unknown."""
    match = re.search(r"_(0|1\+|2\+|3\+)_", filename)
    return match.group(1) if match else "unknown"


def color_diagnostics(image: Tensor) -> dict[str, float | None]:
    """Measure whole-image and threshold-defined tissue color in [0, 1] RGB."""
    rgb = ((image.unsqueeze(0) + 1) / 2).clamp(0, 1)
    lab = rgb_to_lab(rgb)
    maximum = rgb.max(dim=1).values
    minimum = rgb.min(dim=1).values
    saturation = (maximum - minimum) / maximum.clamp_min(1e-8)
    tissue = minimum < 0.9
    # Same fixed stain matrix and clipping as scikit-image rgb2hed.
    stains = rgb.new_tensor([[0.65, 0.70, 0.29], [0.07, 0.99, 0.11], [0.27, 0.57, 0.78]])
    inverse = torch.linalg.inv(stains)
    density = torch.log(rgb.clamp_min(1e-6)).permute(0, 2, 3, 1) / torch.log(rgb.new_tensor(1e-6))
    dab = (density @ inverse).clamp_min(0)[..., 2]
    result: dict[str, float | None] = {
        "lightness_all": float(lab[:, 0].mean()),
        "saturation_all": float(saturation.mean()),
        "dab_all": float(dab.mean()),
        "tissue_fraction": float(tissue.float().mean()),
        "lightness_tissue": None, "saturation_tissue": None, "dab_tissue": None,
    }
    if tissue.any():
        result.update(
            lightness_tissue=float(lab[:, 0][tissue].mean()),
            saturation_tissue=float(saturation[tissue].mean()),
            dab_tissue=float(dab[tissue].mean()),
        )
    return result


def mean_records(records: list[dict[str, Any]]) -> dict[str, float | int | None]:
    """Average per-image metrics and ignore missing tissue-only values."""
    keys = sorted({key for row in records for key in row if key != "class"})
    result: dict[str, float | int | None] = {"n_images": len(records)}
    for key in keys:
        values = [row[key] for row in records if row.get(key) is not None]
        result[key] = sum(values) / len(values) if values else None
    return result


class ValidationDiagnostics(pl.Callback):
    """Write whole-image, tissue and class summaries for each validation pass."""

    def __init__(self) -> None:
        super().__init__()
        self.records: list[dict[str, Any]] = []

    def on_validation_epoch_start(self, trainer: pl.Trainer, pl_module: pl.LightningModule) -> None:
        self.records.clear()

    def on_validation_batch_end(
        self, trainer: pl.Trainer, pl_module: pl.LightningModule, outputs: Any,
        batch: dict[str, Any], batch_idx: int, dataloader_idx: int = 0,
    ) -> None:
        if trainer.sanity_checking or not trainer.is_global_zero or "filename" not in batch:
            return
        for index, filename in enumerate(batch["filename"]):
            fake = outputs["prediction"][index].detach()
            real = batch["B"][index].detach()
            fake_01 = ((fake.unsqueeze(0) + 1) / 2).clamp(0, 1)
            real_01 = ((real.unsqueeze(0) + 1) / 2).clamp(0, 1)
            fake_stats, real_stats = color_diagnostics(fake), color_diagnostics(real)
            record: dict[str, Any] = {
                "class": class_from_filename(filename),
                "ssim": float(structural_similarity_index_measure(fake_01, real_01, data_range=1.0)),
                "psnr_db": float(peak_signal_noise_ratio(fake_01, real_01, data_range=1.0)),
            }
            if not math.isfinite(record["psnr_db"]):
                record["psnr_db"] = None
            for key, value in fake_stats.items():
                record[f"generated_{key}"] = value
                record[f"real_{key}"] = real_stats[key]
            self.records.append(record)

    def on_validation_end(self, trainer: pl.Trainer, pl_module: pl.LightningModule) -> None:
        if (trainer.sanity_checking or not trainer.is_global_zero or trainer.logger is None
                or trainer.logger.log_dir is None or not self.records):
            return
        directory = Path(trainer.logger.log_dir) / "diagnostics"
        directory.mkdir(parents=True, exist_ok=True)
        grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for row in self.records:
            grouped[row["class"]].append(row)
        report = {
            "step": trainer.global_step,
            "tissue_threshold": "min(R,G,B) < 0.9, computed independently for each image",
            "dab": "fixed rgb2hed projection; not a validated biomarker measurement",
            "overall": mean_records(self.records),
            "by_filename_class": {key: mean_records(value) for key, value in sorted(grouped.items())},
        }
        (directory / f"step_{trainer.global_step:08d}.json").write_text(
            json.dumps(report, indent=2, allow_nan=False), encoding="utf-8"
        )
