from pathlib import Path
from types import SimpleNamespace

import torch
import yaml
from PIL import Image
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import transforms
from tqdm import tqdm

from src.model.cycle_gan_model import CycleGANModel
from src.training.callbacks import (
    BestCheckpoint, CSVLogger, EarlyStopping, plot_embedding_distributions,
    plot_history, save_sample_images,
)
from src.training.metrics import ImageMetrics


class BCIDataset(Dataset):
    def __init__(self, data_dir: Path, he_subdir: str, ihc_subdir: str, split: str = "train") -> None:
        self.he_paths = sorted((data_dir / he_subdir / split).glob("*.png"))
        self.ihc_dir = data_dir / ihc_subdir / split
        self.transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
        ])

    def __len__(self) -> int:
        return len(self.he_paths)

    def __getitem__(self, idx: int) -> dict:
        he_path = self.he_paths[idx]
        ihc_path = self.ihc_dir / he_path.name
        return {
            "A": self.transform(Image.open(he_path).convert("RGB")),
            "B": self.transform(Image.open(ihc_path).convert("RGB")),
            "A_paths": str(he_path),
            "B_paths": str(ihc_path),
        }


def load_opt(model_cfg_path: Path, train_cfg_path: Path) -> SimpleNamespace:
    with open(model_cfg_path) as f:
        model_cfg = yaml.safe_load(f)
    with open(train_cfg_path) as f:
        train_cfg = yaml.safe_load(f)
    opt = SimpleNamespace(**model_cfg, **train_cfg)
    if not hasattr(opt, "device"):
        opt.device = "cuda" if torch.cuda.is_available() else "cpu"
    opt.device = torch.device(opt.device)
    return opt


def build_dataloaders(
    opt: SimpleNamespace, sample_limit: int | None = None
) -> tuple[DataLoader, DataLoader]:
    loaders = []
    for split, shuffle in (("train", True), ("test", False)):
        dataset = BCIDataset(Path(opt.data_dir), opt.he_subdir, opt.ihc_subdir, split)
        loader = DataLoader(
            dataset, batch_size=opt.batch_size, shuffle=shuffle, num_workers=opt.num_workers,
            pin_memory=bool(opt.gpu_ids),
        )
        if sample_limit is not None:
            loader = get_subset(loader, sample_limit, shuffle)
        loaders.append(loader)

    return tuple(loaders)


def get_subset(loader: DataLoader, n_samples: int, shuffle: bool = False) -> DataLoader:
    indices = torch.randperm(len(loader.dataset))[:n_samples].tolist()
    return DataLoader(
        Subset(loader.dataset, indices),
        batch_size=loader.batch_size,
        shuffle=shuffle,
        num_workers=loader.num_workers,
    )


def train_one_epoch(model: CycleGANModel, loader: DataLoader, epoch: int, total_epochs: int) -> dict[str, float]:
    pbar = tqdm(loader, desc=f"Epoch {epoch}/{total_epochs}", leave=False)
    for batch in pbar:
        model.set_input(batch)
        model.optimize_parameters()
        losses = model.get_current_losses()
        pbar.set_postfix(G_A=f"{losses['G_A']:.2f}", D_A=f"{losses['D_A']:.2f}")

    model.update_learning_rate()
    return model.get_current_losses()


@torch.no_grad()
def validate(model: CycleGANModel, loader: DataLoader, metrics: ImageMetrics, sample_path: Path) -> dict[str, float]:
    model.eval()
    for i, batch in enumerate(loader):
        model.set_input(batch)
        model.test()
        metrics.update(model.fake_B, model.real_B)
        if i == 0:
            save_sample_images(model.real_A, model.fake_B, model.real_B, sample_path)
            if model.lambda_embedding:
                features = {}
                for domain, discriminator, generated, target in (
                    ("A → B", model.netD_A, model.fake_B, model.real_B),
                    ("B → A", model.netD_B, model.fake_A, model.real_A),
                ):
                    _, generated_features = discriminator(generated, return_features=True)
                    _, target_features = discriminator(target, return_features=True)
                    features[domain] = (generated_features, target_features)
                plot_embedding_distributions(
                    features, sample_path.parent.parent / "embeddings" / sample_path.name
                )
    model.train()

    scores = metrics.compute()
    metrics.reset()
    return scores


def train(opt: SimpleNamespace, *, sample_limit: int = 1000) -> None:
    train_loader, val_loader = build_dataloaders(opt, sample_limit)

    Path(opt.checkpoints_dir, opt.name).mkdir(parents=True, exist_ok=True)
    model = CycleGANModel(opt)
    model.setup(opt)

    out_dir = Path("outputs") / opt.name
    metrics = ImageMetrics(model.device)
    logger = CSVLogger(out_dir / "history.csv")
    best_ckpt = BestCheckpoint(metric_name="ssim")
    early_stop = EarlyStopping(metric_name="ssim", patience=15)

    total_epochs = opt.n_epochs + opt.n_epochs_decay
    for epoch in range(opt.epoch_count, total_epochs + 1):
        losses = train_one_epoch(model, train_loader, epoch, total_epochs)
        scores = validate(model, val_loader, metrics, out_dir / "samples" / f"epoch_{epoch:03d}.png")

        logger.log({"epoch": epoch, **losses, **scores})
        is_best = best_ckpt.step(model, scores)
        should_stop = early_stop.step(epoch, losses, scores)

        if epoch % opt.save_epoch_freq == 0:
            model.save_networks(epoch)
            model.save_networks("latest")

        if epoch % 10 == 0 or should_stop:
            plot_history(
                logger.filepath,
                out_dir / "curves.png",
                best_epoch=early_stop.best_epoch,
                stop_epoch=early_stop.stop_epoch,
                stop_reason=early_stop.stop_reason,
            )

        best_tag = " [BEST]" if is_best else ""
        tqdm.write(
            f"Epoch [{epoch}/{total_epochs}] "
            f"G_A: {losses['G_A']:.3f} | D_A: {losses['D_A']:.3f} | "
            f"PSNR: {scores['psnr']:.2f} | SSIM: {scores['ssim']:.4f}{best_tag}"
        )

        if should_stop:
            tqdm.write(f"[STOP] {early_stop.stop_reason}")
            break


if __name__ == "__main__":
    opt = load_opt(
        Path("src/model/model_config.yaml"),
        Path("src/training/training_config.yaml"),
    )
    train(opt)
