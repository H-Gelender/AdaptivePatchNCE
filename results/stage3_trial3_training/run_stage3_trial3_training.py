"""Retrain Optuna stage 3 trial 3 with checkpoints and per-epoch diagnostics."""
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import lightning.pytorch as pl
import yaml
from lightning.pytorch.callbacks import ModelCheckpoint
from lightning.pytorch.loggers import CSVLogger

from src.model.cycle_gan_model import CycleGANModel
from src.training.callbacks import CKACallback, GradientPlotCallback
from src.training.train import build_dataloaders


def main():
    source = Path(__file__).with_name('hparams.yaml')
    with source.open(encoding='utf-8') as file:
        opt = SimpleNamespace(**yaml.safe_load(file)['opt'])
    opt.cka_enabled = True
    opt.accelerator = 'gpu'
    opt.resume_from = None
    pl.seed_everything(opt.seed, workers=True)
    train_loader, val_loader = build_dataloaders(opt, opt.sample_limit, val_sample_limit=128)
    logger = CSVLogger(save_dir='outputs', name='stage3_trial3_training')
    checkpoint_dir = Path(opt.checkpoints_dir) / 'stage3_trial3_training' / f'version_{logger.version}'
    checkpoint = ModelCheckpoint(dirpath=checkpoint_dir, filename='epoch={epoch:03d}-ssim={val/ssim:.4f}',
                                 auto_insert_metric_name=False, monitor='val/ssim', mode='max',
                                 save_top_k=1, save_last=True)
    trainer = pl.Trainer(max_epochs=opt.n_epochs + opt.n_epochs_decay, accelerator=opt.accelerator,
                         devices=1, deterministic=True, logger=logger, num_sanity_val_steps=0,
                         callbacks=[checkpoint, GradientPlotCallback(),
                                    CKACallback(opt.cka_max_samples, opt.cka_every_n_epochs, opt.cka_pool_size)])
    trainer.fit(CycleGANModel(opt), train_loader, val_loader)


if __name__ == '__main__':
    main()
