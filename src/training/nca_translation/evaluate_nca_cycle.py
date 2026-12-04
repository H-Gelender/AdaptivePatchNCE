"""Evaluate an NCA CycleGAN checkpoint on held-out paired images."""

import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Subset
from torchmetrics.functional.image import peak_signal_noise_ratio, structural_similarity_index_measure
from torchmetrics.image.fid import FrechetInceptionDistance

from src.model.nca_translation.nca_cycle_gan import NCACycleGAN
from src.model.nca_translation.nca_patchnce_gan import NCAPatchNCEGAN
from src.training.nca_translation.nca_cycle_callbacks import save_translation_preview
from src.training.common.data import BCIDataset


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--output", type=Path, default=Path("outputs/nca_cyclegan_test"))
    parser.add_argument("--limit", type=int, help="Use the first N test images")
    parser.add_argument("--examples", type=int, default=5)
    args = parser.parse_args()
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    model_class = (
        NCAPatchNCEGAN
        if checkpoint["hyper_parameters"]["config"].get("objective") == "patchnce"
        else NCACycleGAN
    )
    model = model_class.load_from_checkpoint(args.checkpoint, map_location="cpu", weights_only=False)
    cfg = model.config
    directory = args.data_dir or Path(cfg["data_dir"])
    dataset = BCIDataset(directory, cfg["he_subdir"], cfg["ihc_subdir"], "test")
    if args.limit is not None:
        if args.limit < 2:
            parser.error("--limit must be at least 2")
        dataset = Subset(dataset, range(min(args.limit, len(dataset))))
    if len(dataset) < 2:
        parser.error("At least two test images are required for FID")
    args.output.mkdir(parents=True, exist_ok=True)
    model.to(args.device).eval()
    # Reuse the metric from the checkpoint when available to avoid a second Inception model.
    fid = model.fid or FrechetInceptionDistance(feature=2048, normalize=True).set_dtype(torch.float64).to(args.device)
    fid.reset()
    total_ssim, total_psnr = 0.0, 0.0
    with torch.inference_mode():
        for index, batch in enumerate(DataLoader(dataset, batch_size=1, shuffle=False)):
            he, ihc = batch["A"].to(args.device), batch["B"].to(args.device)
            devices = [he.device.index] if he.is_cuda else []
            with torch.random.fork_rng(devices=devices):
                torch.manual_seed(cfg["seed"] + index)
                fake, _ = model.generate(model.he_to_ihc, he, cfg["val_steps"], None, True)
            fake_01 = ((fake + 1) / 2).clamp(0, 1)
            ihc_01 = ((ihc + 1) / 2).clamp(0, 1)
            fid.update(fake_01, real=False)
            fid.update(ihc_01, real=True)
            total_ssim += float(structural_similarity_index_measure(fake_01, ihc_01, data_range=1.0))
            total_psnr += float(peak_signal_noise_ratio(fake_01, ihc_01, data_range=1.0))
            if index < args.examples:
                save_translation_preview(he[0], fake[0], ihc[0], args.output / f"{index:04d}.png")
    result = {
        "checkpoint": str(args.checkpoint), "data_dir": str(directory), "split": "test",
        "n_images": len(dataset), "fid": float(fid.compute()),
        "ssim": total_ssim / len(dataset), "psnr_db": total_psnr / len(dataset),
        "steps": cfg["val_steps"], "seed": cfg["seed"],
    }
    (args.output / "metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
