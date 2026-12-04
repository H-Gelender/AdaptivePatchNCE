"""Train the NCA CycleGAN on HE and IHC without paired pixel losses."""

import argparse
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import lightning.pytorch as pl
import torch
import yaml
from lightning.pytorch.loggers import CSVLogger
from torch.utils.data import DataLoader, Subset

from src.model.nca_translation.nca_cycle_gan import NCACycleGAN
from src.model.nca_translation.nca_patchnce_gan import NCAPatchNCEGAN
from src.training.common.nca_checkpoint import ValidationCheckpoint
from src.training.nca_translation.nca_cycle_callbacks import CyclePreviewCallback
from src.training.nca_translation.validation_diagnostics import ValidationDiagnostics
from src.training.common.data import build_dataloaders


def build_cycle_loaders(config: dict[str, Any]) -> tuple[DataLoader, DataLoader]:
    """Reuse image-source grouping and select a fixed validation subset."""
    train, val = build_dataloaders(SimpleNamespace(**config))
    train_limit = config.get("sample_limit")
    if train_limit is not None:
        if not isinstance(train_limit, int) or isinstance(train_limit, bool) or train_limit < 1:
            raise ValueError("sample_limit must be positive or null")
        generator = torch.Generator().manual_seed(config["seed"])
        selection = torch.randperm(len(train.dataset), generator=generator)[:train_limit].tolist()
        train = DataLoader(
            Subset(train.dataset, selection), batch_size=config["batch_size"], shuffle=True,
            num_workers=config["num_workers"], pin_memory=torch.cuda.is_available(),
            persistent_workers=config["num_workers"] > 0,
        )
    if config.get("diagnostics_enabled", False):
        val.dataset.dataset.include_metadata = True
    limit = config.get("val_sample_limit")
    if limit is None:
        if len(val.dataset) < 2 and config.get("fid_enabled", True):
            raise ValueError("FID requires at least two validation images")
        return train, val
    if not isinstance(limit, int) or isinstance(limit, bool) or limit < 2:
        raise ValueError("val_sample_limit must be at least 2 or null")
    generator = torch.Generator().manual_seed(config["seed"] + 1)
    selection = torch.randperm(len(val.dataset), generator=generator)[:limit].tolist()
    if len(selection) < 2 and config.get("fid_enabled", True):
        raise ValueError("FID requires at least two validation images")
    val = DataLoader(
        Subset(val.dataset, selection), batch_size=config["batch_size"], shuffle=False,
        num_workers=config["num_workers"], pin_memory=torch.cuda.is_available(),
        persistent_workers=config["num_workers"] > 0,
    )
    return train, val


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("src/training/nca_cycle_config.yaml"))
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--fast-dev-run", action="store_true")
    args = parser.parse_args()
    if args.resume and args.fast_dev_run:
        parser.error("--resume and --fast-dev-run cannot be combined")
    with args.config.open(encoding="utf-8-sig") as file:
        config = yaml.safe_load(file)
    if args.resume:
        saved = torch.load(args.resume, map_location="cpu", weights_only=False)
        if saved["hyper_parameters"]["config"] != config:
            raise ValueError("Resume requires the same configuration")
    pl.seed_everything(config["seed"], workers=True)
    train, val = build_cycle_loaders(config)
    if config.get("per_step_embeddings", False):
        steps_per_stage = config.get("steps_per_stage")
        if (not isinstance(steps_per_stage, int) or isinstance(steps_per_stage, bool)
                or steps_per_stage < 1):
            raise ValueError("steps_per_stage must be a positive integer")
        if config["steps"] != 3 * steps_per_stage or config["val_steps"] != config["steps"]:
            raise ValueError("Training and validation steps must equal 3 * steps_per_stage")
    if config["steps_per_epoch"] > len(train):
        raise ValueError("steps_per_epoch exceeds available training batches")
    # A one-batch smoke test cannot calculate a meaningful FID.
    if args.fast_dev_run:
        config = {**config, "fid_enabled": False}
    objective = config.get("objective", "cycle")
    if objective not in ("cycle", "patchnce"):
        raise ValueError(f"Unknown objective: {objective}")
    model = NCAPatchNCEGAN(config) if objective == "patchnce" else NCACycleGAN(config)
    if config.get("generator_architecture") == "hierarchical_gru":
        if config.get("per_step_embeddings", False):
            run_name = "nca_gru_stepemb"
        elif objective == "patchnce" and config.get("lambda_cycle", 0.0) > 0:
            run_name = "nca_gru_hybrid"
        else:
            run_name = "nca_gru_patchnce" if objective == "patchnce" else "nca_gru_cycle"
    else:
        run_name = "nca_patchnce" if objective == "patchnce" else "nca_cyclegan"
    run_name = config.get("run_name", run_name)
    if not isinstance(run_name, str) or not run_name or any(
        char not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-"
        for char in run_name
    ):
        raise ValueError("run_name must contain only letters, digits, hyphens or underscores")
    logger = CSVLogger("outputs", name=run_name)
    checkpoint = ValidationCheckpoint(
        dirpath=Path("checkpoints") / run_name / f"version_{logger.version}",
        filename="step-{step:08d}", auto_insert_metric_name=False,
        monitor="val/fid" if config["fid_enabled"] else "val/ssim",
        mode="min" if config["fid_enabled"] else "max",
        save_top_k=1, save_last=False, save_on_train_epoch_end=False,
    )
    callbacks = [checkpoint, CyclePreviewCallback()]
    if config.get("diagnostics_enabled", False):
        callbacks.append(ValidationDiagnostics())
    trainer = pl.Trainer(
        max_epochs=config["epochs"], limit_train_batches=config["steps_per_epoch"],
        accelerator=config["accelerator"], devices=1, precision=config["precision"],
        logger=logger, callbacks=callbacks,
        fast_dev_run=args.fast_dev_run, num_sanity_val_steps=0,
        val_check_interval=config["val_check_interval"], check_val_every_n_epoch=None,
        log_every_n_steps=config["log_every_n_steps"],
    )
    trainer.fit(model, train, val, ckpt_path=str(args.resume) if args.resume else None)


if __name__ == "__main__":
    main()
