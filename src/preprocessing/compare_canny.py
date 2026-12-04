"""Compare paired HE and IHC images with shared Canny transformations."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import matplotlib
import torch
import yaml
from PIL import Image
from torch import Tensor
from torchmetrics.functional.image import (
    peak_signal_noise_ratio,
    structural_similarity_index_measure,
)
from torchvision.transforms import functional as TF

from src.preprocessing.canny import CannyConfig, canny_image

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def load_pair(he_path: Path, ihc_path: Path, crop_size: int | None) -> tuple[Tensor, Tensor]:
    """Load a pair and optionally select the same centered crop in both images."""
    images = []
    for path in (he_path, ihc_path):
        with Image.open(path) as source:
            images.append(source.convert("RGB"))
    if images[0].size != images[1].size:
        raise ValueError("HE and IHC image dimensions must match")
    if crop_size is not None:
        if crop_size < 11 or crop_size > min(images[0].size):
            raise ValueError("Crop size must be at least 11 and fit both images")
        images = [TF.center_crop(image, crop_size) for image in images]
    return tuple(TF.to_tensor(image) * 2 - 1 for image in images)


def compare_images(he: Tensor, ihc: Tensor) -> dict[str, float]:
    """Compute SSIM and PSNR for aligned tensors in [-1, 1]."""
    he = ((he.unsqueeze(0) + 1) / 2).clamp(0, 1)
    ihc = ((ihc.unsqueeze(0) + 1) / 2).clamp(0, 1)
    return {
        "ssim": float(structural_similarity_index_measure(he, ihc, data_range=1.0)),
        "psnr_db": float(peak_signal_noise_ratio(he, ihc, data_range=1.0)),
    }


def make_variants(image: Tensor, config: CannyConfig) -> dict[str, Tensor]:
    """Apply exactly the same transformations used by NCA training."""
    return {
        "original": image,
        "canny_edges": canny_image(image, "canny_edges", config),
        "canny": canny_image(image, "canny", config),
    }


def save_comparison(
    he: dict[str, Tensor], ihc: dict[str, Tensor],
    scores: dict[str, dict[str, float]], output: Path,
) -> None:
    """Display each pair in a column and include its pixel-wise scores."""
    figure, axes = plt.subplots(2, 3, figsize=(13, 9), constrained_layout=True)
    titles = {"original": "Original RGB", "canny_edges": "Canny binaire", "canny": "Gray Canny"}
    for column, mode in enumerate(titles):
        for row, variants in enumerate((he, ihc)):
            image = ((variants[mode] + 1) / 2).clamp(0, 1)
            axes[row, column].imshow(image.permute(1, 2, 0).numpy())
            axes[row, column].axis("off")
            axes[row, column].set_ylabel("HE" if row == 0 else "IHC")
        metrics = scores[mode]
        axes[0, column].set_title(
            f"{titles[mode]}\nSSIM {metrics['ssim']:.4f} | "
            f"PSNR {metrics['psnr_db']:.2f} dB"
        )
        axes[0, column].text(
            0.02, 0.97, "HE", color="white", weight="bold", va="top",
            transform=axes[0, column].transAxes,
            bbox={"facecolor": "black", "alpha": 0.65, "edgecolor": "none"},
        )
        axes[1, column].text(
            0.02, 0.97, "IHC", color="white", weight="bold", va="top",
            transform=axes[1, column].transAxes,
            bbox={"facecolor": "black", "alpha": 0.65, "edgecolor": "none"},
        )
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=140)
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("he", type=Path)
    parser.add_argument("ihc", type=Path)
    parser.add_argument("--config", type=Path, default=Path("src/training/nca_config.yaml"))
    parser.add_argument("--crop-size", type=int, default=256)
    parser.add_argument("--output", type=Path, default=Path("outputs/canny_pair"))
    args = parser.parse_args()
    with args.config.open(encoding="utf-8-sig") as file:
        config = CannyConfig(**yaml.safe_load(file).get("canny", {}))
    he, ihc = load_pair(args.he, args.ihc, args.crop_size)
    he_variants = make_variants(he, config)
    ihc_variants = make_variants(ihc, config)
    scores = {mode: compare_images(he_variants[mode], ihc_variants[mode]) for mode in he_variants}
    args.output.mkdir(parents=True, exist_ok=True)
    save_comparison(he_variants, ihc_variants, scores, args.output / "comparison.png")
    report = {"he": str(args.he), "ihc": str(args.ihc), "crop_size": args.crop_size,
              "crop": "center", "canny": asdict(config), "scores": scores}
    (args.output / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
