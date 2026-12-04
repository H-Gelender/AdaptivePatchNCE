"""Evaluate IHC restoration on the held-out test images."""

import argparse
import json
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader

from src.training.nca.nca_callbacks import save_restoration_preview
from src.preprocessing.canny import CannyConfig
from src.training.nca.nca_data import IHCRestorationDataset
from src.training.nca.train_nca import NCAModule, restoration_metrics


def evaluate(
    model: NCAModule, loader: DataLoader, output: Path, device: str
) -> dict[str, Any]:
    """Average image metrics by corruption and save one example of each."""
    totals: dict[str, dict[str, float]] = {}
    counts: dict[str, int] = {}
    model.to(device).eval()
    output.mkdir(parents=True, exist_ok=True)
    with torch.inference_mode():
        for batch_idx, batch in enumerate(loader):
            target = batch["target"].to(device)
            altered = batch["input"].to(device)
            mask = batch["mask"].to(device)
            if model.architecture == "med_nca":
                devices = [altered.device.index] if altered.is_cuda else []
                with torch.random.fork_rng(devices=devices):
                    torch.manual_seed(model.config["seed"] + batch_idx)
                    prediction, _ = model.nca(
                        altered, mask, model.config["val_steps"], stochastic=True
                    )
            else:
                prediction = model.nca(
                    altered, model.config["val_steps"], mask, stochastic=False
                )
            for index, mode in enumerate(batch["mode"]):
                values = restoration_metrics(
                    prediction[index:index + 1], target[index:index + 1]
                )
                if mode not in totals:
                    totals[mode] = {key: 0.0 for key in values}
                    counts[mode] = 0
                    save_restoration_preview(
                        target[index], altered[index], prediction[index],
                        output / f"{mode}.png", mode
                    )
                for key, value in values.items():
                    totals[mode][key] += float(value)
                counts[mode] += 1
    return {
        mode: {
            "count": counts[mode],
            **{key: value / counts[mode] for key, value in metrics.items()},
        }
        for mode, metrics in totals.items()
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--output", type=Path, default=Path("outputs/nca_ihc_test"))
    args = parser.parse_args()
    model = NCAModule.load_from_checkpoint(args.checkpoint, map_location="cpu", weights_only=False)
    config = model.config
    directory = (args.data_dir or Path(config["data_dir"])) / config["ihc_subdir"] / "test"
    paths = sorted(directory.glob("*.png"))
    dataset = IHCRestorationDataset(
        paths, config["corruptions"], config["crop_size"], False, config["seed"],
        CannyConfig(**config.get("canny", {})),
    )
    loader = DataLoader(dataset, batch_size=args.batch_size)
    result = evaluate(model, loader, args.output, args.device)
    report = {
        "checkpoint": str(args.checkpoint), "directory": str(directory),
        "seed": config["seed"], "crop_size": config["crop_size"],
        "steps": config["val_steps"], "canny": config.get("canny", {}),
        "metrics_by_corruption": result,
    }
    (args.output / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
