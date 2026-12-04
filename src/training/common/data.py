"""Paired image loading and source-grouped train/validation splits."""

import re
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import transforms


class BCIDataset(Dataset):
    def __init__(self, data_dir: Path, he_subdir: str, ihc_subdir: str, split: str, crop_size=None):
        self.include_metadata = False
        self.he_paths = sorted((data_dir / he_subdir / split).glob("*.png"))
        self.ihc_dir = data_dir / ihc_subdir / split
        if crop_size is not None and (not isinstance(crop_size, int) or isinstance(crop_size, bool) or crop_size <= 0):
            raise ValueError("crop_size doit être un entier strictement positif ou null.")
        self.crop_size = crop_size
        self.transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.5,) * 3, (0.5,) * 3),
        ])
        if not self.he_paths:
            raise ValueError(f"Aucune image trouvée dans {data_dir / he_subdir / split}")
        ihc_names = {path.name for path in self.ihc_dir.glob("*.png")}
        missing = [path.name for path in self.he_paths if path.name not in ihc_names]
        if missing:
            raise ValueError(f"Paires IHC manquantes : {missing[:5]}")

    def __len__(self):
        return len(self.he_paths)

    def __getitem__(self, idx):
        he_path = self.he_paths[idx]
        with Image.open(he_path) as he, Image.open(self.ihc_dir / he_path.name) as ihc:
            if he.size != ihc.size:
                raise ValueError(f"Dimensions différentes pour la paire {he_path.name} : {he.size} et {ihc.size}")
            if self.crop_size is not None:
                if min(he.size) < self.crop_size:
                    raise ValueError(f"Image {he_path.name} trop petite pour un crop {self.crop_size}×{self.crop_size} : {he.size}")
                top, left, height, width = transforms.RandomCrop.get_params(he, (self.crop_size, self.crop_size))
                box = (left, top, left + width, top + height)
                he, ihc = he.crop(box), ihc.crop(box)
            result = {"A": self.transform(he.convert("RGB")), "B": self.transform(ihc.convert("RGB"))}
            if self.include_metadata:
                result["filename"] = he_path.name
            return result


def build_dataloaders(opt, sample_limit=None, val_sample_limit=None):
    if not 0 < opt.val_fraction < 1:
        raise ValueError("val_fraction doit être compris entre 0 et 1.")
    dataset = BCIDataset(Path(opt.data_dir), opt.he_subdir, opt.ihc_subdir, "train", opt.crop_size)
    validation_dataset = BCIDataset(Path(opt.data_dir), opt.he_subdir, opt.ihc_subdir, "train")
    groups = {}
    for index, path in enumerate(dataset.he_paths):
        # Tiles from the same original image must stay in the same split.
        group = re.sub(r"_tile_\d+_\d+$", "", path.stem)
        groups.setdefault(group, []).append(index)
    if len(groups) < 2:
        raise ValueError("Au moins deux images sources sont nécessaires pour créer une validation indépendante.")
    generator = torch.Generator().manual_seed(opt.seed)
    names = sorted(groups)
    order = torch.randperm(len(names), generator=generator).tolist()
    n_val = max(1, min(len(names) - 1, round(len(names) * opt.val_fraction)))
    val_names = {names[i] for i in order[:n_val]}
    train_indices = [i for name, indices in groups.items() if name not in val_names for i in indices]
    val_indices = [i for name, indices in groups.items() if name in val_names for i in indices]

    def loader(source, indices, shuffle):
        if sample_limit is not None:
            order = torch.randperm(len(indices), generator=generator)[:sample_limit].tolist()
            indices = [indices[i] for i in order]
        if not shuffle and val_sample_limit is not None:
            indices = indices[:val_sample_limit]
        return DataLoader(Subset(source, indices), batch_size=opt.batch_size, shuffle=shuffle,
                          num_workers=opt.num_workers, pin_memory=torch.cuda.is_available(),
                          persistent_workers=opt.num_workers > 0)

    return loader(dataset, train_indices, True), loader(validation_dataset, val_indices, False)
