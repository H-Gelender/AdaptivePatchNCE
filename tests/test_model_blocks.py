import unittest
import csv
import tempfile
from pathlib import Path

import lightning.pytorch as pl
import torch
from pydantic import ValidationError
from torch import nn

from src.model.networks import Block, BlockSpec, define_D, define_G
from src.model.cycle_gan_model import CycleGANModel
from src.model.losses import GLOBAL_LOSSES, LOCAL_LOSSES
from src.training.train import load_opt
from src.training.callbacks import GradientPlotCallback


class BlockTests(unittest.TestCase):
    def test_contract_validates_schedule(self):
        with self.assertRaises(ValidationError):
            BlockSpec(layers=nn.Identity(), period=2, phase=2)
        block = Block(BlockSpec(layers=nn.Linear(2, 2), period=3, phase=1))
        self.assertEqual([block.should_update(step) for step in range(6)],
                         [False, True, False, False, True, False])
        frozen = Block(BlockSpec(layers=nn.Linear(2, 2), requires_grad=False))
        self.assertFalse(any(parameter.requires_grad for parameter in frozen.parameters()))
        self.assertFalse(frozen.should_update(0))

    def test_generator_blocks_and_gradients(self):
        generator = define_G(3, 3, 4, "resnet_6blocks", "instance")
        self.assertEqual(list(generator.blocks), [
            "encoder_low_features", "encoder_high_features", "bottleneck",
            "decoder_high_features", "decoder_low_features",
        ])
        image = torch.randn(1, 3, 32, 32)
        output = generator(image)
        self.assertEqual(output.shape, image.shape)
        output.mean().backward()
        for block in generator.blocks.values():
            self.assertTrue(any(p.grad is not None for p in block.parameters()))

    def test_patch_discriminator_features(self):
        discriminator = define_D(3, 4, "basic", norm="instance")
        image = torch.randn(1, 3, 64, 64)
        prediction, features = discriminator(image, return_features=True)
        torch.testing.assert_close(prediction, discriminator.model[-1](features))
        torch.testing.assert_close(prediction, discriminator(image))

    def test_local_loss_updates_only_its_block(self):
        configs = {"encoder_high_features": {"loss": "cycle_features", "loss_weight": 0.1,
                                              "period": 2, "phase": 1}}
        generator = define_G(3, 3, 4, "resnet_6blocks", "instance", block_configs=configs)
        original = torch.randn(1, 3, 32, 32)
        reconstruction = torch.randn_like(original, requires_grad=True)
        _, targets = generator(original, return_features=True)
        self.assertEqual(CycleGANModel.local_cycle_losses(generator, reconstruction, targets, 0), {})
        losses = CycleGANModel.local_cycle_losses(generator, reconstruction, targets, 1)
        self.assertEqual(list(losses), ["encoder_high_features"])
        losses["encoder_high_features"].backward()
        self.assertIsNone(reconstruction.grad)
        for name, block in generator.blocks.items():
            self.assertEqual(any(p.grad is not None for p in block.parameters()),
                             name == "encoder_high_features")

    def test_invalid_block_configuration_is_rejected(self):
        with self.assertRaises(ValidationError):
            define_G(3, 3, 4, "resnet_6blocks", block_configs={"bottleneck": {"period": 0}})
        with self.assertRaises(ValueError):
            define_G(3, 3, 4, "resnet_6blocks", block_configs={"unknown": {}})

    def test_loss_options_are_zero_for_identical_inputs_and_differentiable(self):
        target = torch.rand(1, 3, 32, 32) * 2 - 1
        for name, loss_class in {**LOCAL_LOSSES, **GLOBAL_LOSSES}.items():
            with self.subTest(loss=name):
                loss = loss_class()
                self.assertAlmostEqual(loss(target, target).item(), 0.0, places=5)
                generated = (target * 0.8).detach().requires_grad_()
                value = loss(generated, target)
                self.assertTrue(torch.isfinite(value))
                value.backward()
                self.assertIsNotNone(generated.grad)
                self.assertTrue(torch.isfinite(generated.grad).all())

    def test_trainer_respects_block_period(self):
        opt = load_opt(Path("src/model/model_config.yaml"), Path("src/training/training_config.yaml"))
        opt.ngf = opt.ndf = 2
        opt.lambda_embedding = 0
        opt.pool_size = 0
        opt.global_losses = {"ssim": 0.1, "gradient": 0.1}
        opt.blocks = {"encoder_low_features": {"loss": "cycle_features", "loss_weight": 0.1,
                                                "period": 2, "phase": 0}}
        model = CycleGANModel(opt)
        states = []

        class Capture(pl.Callback):
            def on_train_batch_end(self, trainer, module, outputs, batch, batch_idx):
                states.append(next(module.netG_A.blocks["encoder_low_features"].parameters()).detach().clone())

        loader = torch.utils.data.DataLoader([
            {"A": torch.randn(3, 32, 32), "B": torch.randn(3, 32, 32)} for _ in range(3)
        ], batch_size=1)
        trainer = pl.Trainer(max_epochs=1, logger=False, enable_checkpointing=False,
                             enable_progress_bar=False, enable_model_summary=False,
                             limit_val_batches=0, callbacks=[Capture()])
        trainer.fit(model, loader)
        torch.testing.assert_close(states[0], states[1], rtol=0, atol=0)
        self.assertFalse(torch.equal(states[1], states[2]))
        self.assertEqual(model.training_batch_count.item(), 3)

    def test_gradient_logging_and_plot_follow_block_schedule(self):
        opt = load_opt(Path("src/model/model_config.yaml"), Path("src/training/training_config.yaml"))
        opt.ngf = opt.ndf = 2
        opt.lambda_embedding = 0
        opt.pool_size = 0
        opt.global_losses = {}
        opt.blocks = {"bottleneck": {"period": 100, "phase": 99}}
        model = CycleGANModel(opt)
        loader = torch.utils.data.DataLoader([
            {"A": torch.randn(3, 32, 32), "B": torch.randn(3, 32, 32)} for _ in range(2)
        ], batch_size=1)
        with tempfile.TemporaryDirectory() as folder:
            logger = pl.loggers.CSVLogger(folder, name="run")
            figure_during_training = []

            class CheckPlot(pl.Callback):
                def on_train_epoch_start(self, trainer, module):
                    if trainer.current_epoch == 1:
                        figure_during_training.append((Path(logger.log_dir) / "gradients.png").is_file())

            trainer = pl.Trainer(max_epochs=2, accelerator="cpu", logger=logger, enable_checkpointing=False,
                                 enable_progress_bar=False, enable_model_summary=False, limit_val_batches=0,
                                 callbacks=[GradientPlotCallback(), CheckPlot()])
            trainer.fit(model, loader)
            with (Path(logger.log_dir) / "metrics.csv").open(newline="", encoding="utf-8") as file:
                rows = list(csv.DictReader(file))
            for direction in ("A", "B"):
                key = f"train/grad_{direction}/encoder_low_features"
                self.assertEqual(len([row for row in rows if row.get(key)]), 2)
                self.assertTrue(all(float(row[key]) > 0 for row in rows if row.get(key)))
                self.assertFalse(any(row.get(f"train/grad_{direction}/bottleneck") for row in rows))
            self.assertTrue((Path(logger.log_dir) / "gradients.png").is_file())
            self.assertEqual(figure_during_training, [True])

    def test_accumulation_averages_gradients_and_freeze_starts_after_epoch(self):
        opt = load_opt(Path("src/model/model_config.yaml"), Path("src/training/training_config.yaml"))
        opt.ngf = opt.ndf = 2
        opt.lambda_embedding = 0
        opt.pool_size = 0
        opt.global_losses = {}
        opt.accumulate_gradients = True
        opt.blocks = {name: {"loss": "none", "period": 3, "phase": 2, "freeze_after_epoch": 1}
                      for name in ("encoder_low_features", "encoder_high_features", "bottleneck",
                                   "decoder_high_features", "decoder_low_features")}
        model = CycleGANModel(opt)
        parameter = next(model.netG_A.blocks["encoder_low_features"].parameters())
        gradients, applied, states = [], [], []
        parameter.register_hook(lambda grad: gradients.append(grad.detach().clone()))

        class Capture(pl.Callback):
            def on_train_batch_end(self, trainer, module, outputs, batch, batch_idx):
                if trainer.current_epoch == 0 and batch_idx == 2:
                    applied.append(parameter.grad.detach().clone())
                states.append(parameter.detach().clone())

        loader = torch.utils.data.DataLoader([
            {"A": torch.randn(3, 32, 32), "B": torch.randn(3, 32, 32)} for _ in range(3)
        ], batch_size=1)
        trainer = pl.Trainer(max_epochs=2, accelerator="cpu", logger=False, enable_checkpointing=False,
                             enable_progress_bar=False, enable_model_summary=False,
                             limit_val_batches=0, callbacks=[Capture()])
        trainer.fit(model, loader)
        self.assertEqual(len(gradients), 3)
        torch.testing.assert_close(applied[0], torch.stack(gradients).mean(0))
        torch.testing.assert_close(states[0], states[1], rtol=0, atol=0)
        self.assertFalse(torch.equal(states[1], states[2]))
        for state in states[3:]:
            torch.testing.assert_close(states[2], state, rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
