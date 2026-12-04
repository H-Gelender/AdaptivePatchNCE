from pathlib import Path
from types import SimpleNamespace

import lightning.pytorch as pl
import torch
import yaml
from lightning.pytorch.callbacks import EarlyStopping, ModelCheckpoint
from lightning.pytorch.loggers import CSVLogger

from src.model.cyclegan.cycle_gan_model import CycleGANModel
from src.training.cyclegan.callbacks import CKACallback, GradientPlotCallback
from src.training.common.data import BCIDataset, build_dataloaders


def load_opt(model_cfg_path: Path, train_cfg_path: Path) -> SimpleNamespace:
    with open(model_cfg_path) as f:
        model_cfg = yaml.safe_load(f)
    with open(train_cfg_path) as f:
        train_cfg = yaml.safe_load(f)
    return SimpleNamespace(**(model_cfg | train_cfg))


def train(opt, *, sample_limit=None, fast_dev_run=False):
    pl.seed_everything(opt.seed, workers=True)
    train_loader, val_loader = build_dataloaders(opt, sample_limit)
    model = CycleGANModel(opt)
    logger = CSVLogger(save_dir="outputs", name=opt.name)
    checkpoint_dir = (Path(opt.resume_from).parent if opt.resume_from else
                      Path(opt.checkpoints_dir) / opt.name / f"version_{logger.version}")
    checkpoint = ModelCheckpoint(
        dirpath=checkpoint_dir,
        filename="epoch={epoch:03d}-ssim={val/ssim:.4f}", auto_insert_metric_name=False,
        monitor="val/ssim", mode="max", save_top_k=1, save_last=True,
    )
    callbacks = [checkpoint, EarlyStopping(monitor="val/ssim", mode="max", patience=opt.patience,
                                           min_delta=opt.min_delta, check_finite=True), GradientPlotCallback()]
    if getattr(opt, "cka_enabled", True):
        callbacks.append(CKACallback(max_samples=getattr(opt, "cka_max_samples", 128),
                                     every_n_epochs=getattr(opt, "cka_every_n_epochs", 1),
                                     pool_size=getattr(opt, "cka_pool_size", 4)))
    trainer = pl.Trainer(
        max_epochs=opt.n_epochs + opt.n_epochs_decay,
        accelerator=opt.accelerator, devices=1,
        deterministic=True, logger=logger,
        callbacks=callbacks,
        fast_dev_run=fast_dev_run,
        num_sanity_val_steps=0,
    )
    trainer.fit(model, train_loader, val_loader, ckpt_path=opt.resume_from or None)
    return trainer


if __name__ == "__main__":
    options = load_opt(Path("src/model/model_config.yaml"), Path("src/training/training_config.yaml"))
    train(options, sample_limit=options.sample_limit)
