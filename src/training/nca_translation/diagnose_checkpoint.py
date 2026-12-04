"""Run validation color diagnostics on an existing translation checkpoint."""

import argparse
from pathlib import Path
from types import SimpleNamespace

import torch

from src.model.nca_translation.nca_patchnce_gan import NCAPatchNCEGAN
from src.training.nca_translation.train_nca_cycle import build_cycle_loaders
from src.training.nca_translation.validation_diagnostics import ValidationDiagnostics


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoint', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    args = parser.parse_args()
    model = NCAPatchNCEGAN.load_from_checkpoint(args.checkpoint, map_location='cpu', weights_only=False)
    config = dict(model.config, diagnostics_enabled=True, num_workers=0)
    _, loader = build_cycle_loaders(config)
    generator = model.he_to_ihc.to(args.device).eval()
    step = torch.load(args.checkpoint, map_location='cpu', weights_only=False)['global_step']
    trainer = SimpleNamespace(sanity_checking=False, is_global_zero=True,
                              global_step=step, logger=SimpleNamespace(log_dir=str(args.output)))
    callback = ValidationDiagnostics()
    callback.on_validation_epoch_start(trainer, model)
    with torch.inference_mode():
        for index, batch in enumerate(loader):
            he, ihc = batch['A'].to(args.device), batch['B'].to(args.device)
            devices = [he.device.index] if he.is_cuda else []
            with torch.random.fork_rng(devices=devices):
                torch.manual_seed(config['seed'] + index)
                fake, _ = model.generate(generator, he, config['val_steps'], None, True)
            batch['B'] = ihc
            callback.on_validation_batch_end(trainer, model, {'prediction': fake}, batch, index)
    callback.on_validation_end(trainer, model)
    print(args.output / 'diagnostics' / f'step_{step:08d}.json')


if __name__ == '__main__':
    main()
