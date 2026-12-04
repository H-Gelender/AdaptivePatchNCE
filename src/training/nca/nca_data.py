"""IHC-only image loading and reproducible restoration corruptions."""

import re
from pathlib import Path
from typing import Any

import torch
from PIL import Image
from torch import Tensor
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import functional as TF

from src.preprocessing.canny import CannyConfig, canny_image

MODES = ("identity", "color", "noise", "mask", "canny", "canny_edges")


def corrupt_image(
    image: Tensor, mode: str, generator: torch.Generator,
    canny_config: CannyConfig | None = None,
) -> tuple[Tensor, Tensor]:
    """Corrupt a CPU RGB image in [-1, 1] and return it with a damage mask."""
    if mode not in MODES:
        raise ValueError(f"Unknown corruption: {mode}")
    mask = torch.zeros_like(image[:1])
    if mode == "identity":
        return image.clone(), mask
    if mode == "color":
        factors = 0.75 + 0.5 * torch.rand(3, 1, 1, generator=generator)
        offsets = 0.16 * (torch.rand(3, 1, 1, generator=generator) - 0.5)
        altered = (((image + 1) / 2) * factors + offsets).clamp(0, 1)
        return altered * 2 - 1, mask
    if mode == "noise":
        noise = torch.randn(image.shape, generator=generator) * 0.12
        return (image + noise).clamp(-1, 1), mask
    if mode == "mask":
        height, width = image.shape[-2:]
        rh = max(1, int(height * (0.1 + 0.2 * torch.rand(
            (), generator=generator
        ))))
        rw = max(1, int(width * (0.1 + 0.2 * torch.rand(
            (), generator=generator
        ))))
        top = int(torch.randint(height - rh + 1, (), generator=generator))
        left = int(torch.randint(width - rw + 1, (), generator=generator))
        mask[:, top:top + rh, left:left + rw] = 1
        return image * (1 - mask), mask
    return canny_image(image, mode, canny_config or CannyConfig()), mask


class IHCRestorationDataset(Dataset):
    """Read IHC images only, with random train and fixed validation alterations."""

    def __init__(
        self,
        paths: list[Path],
        modes: list[str],
        crop_size: int | None,
        training: bool,
        seed: int,
        canny_config: CannyConfig | None = None,
    ) -> None:
        if not paths or not modes or any(mode not in MODES for mode in modes):
            raise ValueError("Expected IHC images and valid corruption modes")
        if len(set(modes)) != len(modes):
            raise ValueError("Corruption modes must be unique")
        if crop_size is not None and crop_size < 1:
            raise ValueError("crop_size must be positive or null")
        self.paths = paths
        self.modes = modes
        self.crop_size = crop_size
        self.training = training
        self.seed = seed
        self.canny_config = canny_config or CannyConfig()

    def __len__(self) -> int:
        return len(self.paths) if self.training else len(self.paths) * len(self.modes)

    def __getitem__(self, index: int) -> dict[str, Any]:
        image_index = index if self.training else index // len(self.modes)
        generator = torch.Generator()
        if self.training:
            generator.manual_seed(int(torch.randint(2**32, ()).item()))
            mode_index = int(torch.randint(len(self.modes), (), generator=generator))
            mode = self.modes[mode_index]
        else:
            generator.manual_seed(self.seed + index)
            mode = self.modes[index % len(self.modes)]
        with Image.open(self.paths[image_index]) as source:
            image = source.convert("RGB")
            if self.crop_size is not None:
                size = self.crop_size
                if min(image.size) < size:
                    raise ValueError(
                        f"Image {self.paths[image_index]} is smaller than crop_size"
                    )
                if self.training:
                    left = int(torch.randint(
                        image.width - size + 1, (), generator=generator
                    ))
                    top = int(torch.randint(
                        image.height - size + 1, (), generator=generator
                    ))
                else:
                    left = (image.width - size) // 2
                    top = (image.height - size) // 2
                image = image.crop((left, top, left + size, top + size))
            target = TF.to_tensor(image) * 2 - 1
        altered, mask = corrupt_image(target, mode, generator, self.canny_config)
        return {"target": target, "input": altered, "mask": mask, "mode": mode}


def split_ihc_paths(
    directory: Path, val_fraction: float, seed: int
) -> tuple[list[Path], list[Path]]:
    """Group all tiles of each source image before assigning train or validation."""
    if not 0 < val_fraction < 1:
        raise ValueError("val_fraction must be between zero and one")
    groups: dict[str, list[Path]] = {}
    for path in sorted(directory.glob("*.png")):
        name = re.sub(r"_tile_\d+_\d+$", "", path.stem)
        groups.setdefault(name, []).append(path)
    if len(groups) < 2:
        raise ValueError(f"At least two IHC source images are needed in {directory}")
    names = sorted(groups)
    generator = torch.Generator().manual_seed(seed)
    order = torch.randperm(len(names), generator=generator).tolist()
    count = max(1, min(len(names) - 1, round(len(names) * val_fraction)))
    validation = {names[index] for index in order[:count]}
    train = [
        path for name in names if name not in validation for path in groups[name]
    ]
    val = [path for name in names if name in validation for path in groups[name]]
    return train, val


def build_ihc_loaders(config: dict[str, Any]) -> tuple[DataLoader, DataLoader]:
    directory = Path(config["data_dir"]) / config["ihc_subdir"] / "train"
    train_paths, val_paths = split_ihc_paths(
        directory, config["val_fraction"], config["seed"]
    )
    limit = config.get("sample_limit")
    if limit is not None:
        if limit < 1:
            raise ValueError("sample_limit must be positive or null")
        generator = torch.Generator().manual_seed(config["seed"])
        indices = torch.randperm(len(train_paths), generator=generator)[:limit]
        train_paths = [train_paths[int(index)] for index in indices]
    val_limit = config.get("val_sample_limit")
    if val_limit is not None:
        if not isinstance(val_limit, int) or isinstance(val_limit, bool) or val_limit < 1:
            raise ValueError("val_sample_limit must be positive or null")
        generator = torch.Generator().manual_seed(config["seed"] + 1)
        indices = torch.randperm(len(val_paths), generator=generator)[:val_limit]
        val_paths = [val_paths[int(index)] for index in indices]
    canny_config = CannyConfig(**config.get("canny", {}))
    datasets = [
        IHCRestorationDataset(
            train_paths, config["corruptions"], config["crop_size"],
            True, config["seed"], canny_config,
        ),
        IHCRestorationDataset(
            val_paths, config["corruptions"], config["crop_size"],
            False, config["seed"], canny_config,
        ),
    ]
    return tuple(
        DataLoader(
            dataset, batch_size=config["batch_size"], shuffle=training,
            num_workers=config["num_workers"], pin_memory=torch.cuda.is_available(),
            persistent_workers=config["num_workers"] > 0,
        )
        for dataset, training in zip(datasets, (True, False))
    )
