"""Long training of the stage 3 trial 3 configuration, with diagnostics."""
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
    with Path(__file__).with_name('hparams.yaml').open(encoding='utf-8') as file:
        opt = SimpleNamespace(**yaml.safe_load(file)['opt'])
    opt.accelerator = 'gpu'
    opt.sample_limit = None
    opt.n_epochs = 100
    opt.n_epochs_decay = 100
    opt.cka_enabled = True
    opt.distribution_metrics = True
    opt.resume_from = None
    pl.seed_everything(opt.seed, workers=True)
    train_loader, _ = build_dataloaders(opt, sample_limit=None)
    # Reproduce the 128 validation tiles selected by the Optuna trial.
    _, val_loader = build_dataloaders(opt, sample_limit=1000, val_sample_limit=128)
    logger = CSVLogger(save_dir='outputs', name='stage3_trial3_long')
    checkpoint_dir = Path(opt.checkpoints_dir) / 'stage3_trial3_long' / f'version_{logger.version}'
    print(f'Training tiles: {len(train_loader.dataset)}, validation tiles: {len(val_loader.dataset)}', flush=True)
    callbacks = [
        ModelCheckpoint(dirpath=checkpoint_dir, filename='best-ssim-epoch={epoch:03d}-ssim={val/ssim:.4f}',
                        auto_insert_metric_name=False, monitor='val/ssim', mode='max', save_top_k=1,
                        save_last=True),
        ModelCheckpoint(dirpath=checkpoint_dir, filename='best-wd-epoch={epoch:03d}-wd={val/wd:.4f}',
                        auto_insert_metric_name=False, monitor='val/wd', mode='min', save_top_k=1),
        GradientPlotCallback(), CKACallback(opt.cka_max_samples, opt.cka_every_n_epochs, opt.cka_pool_size),
    ]
    trainer = pl.Trainer(max_epochs=opt.n_epochs + opt.n_epochs_decay, accelerator=opt.accelerator,
                         devices=1, deterministic=True, logger=logger, num_sanity_val_steps=0,
                         callbacks=callbacks)
    trainer.fit(CycleGANModel(opt), train_loader, val_loader)


if __name__ == '__main__':
    main()
