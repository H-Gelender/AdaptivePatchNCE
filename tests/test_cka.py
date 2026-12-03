import csv
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
import warnings

import lightning.pytorch as pl
import torch
from torch import nn

from src.model.cycle_gan_model import CycleGANModel
from src.training.callbacks import CKACallback, GradientPlotCallback
from src.training.cka import collect_block_representations, linear_cka_matrix, save_results
from src.training.train import load_opt


class Generator(nn.Module):
    def forward(self, image, return_features=False):
        features = {"one": image, "two": image[:, :1, ::2, ::2]}
        return (image, features) if return_features else image


class CKATests(unittest.TestCase):
    def test_linear_cka_identity_rotation_and_constant(self):
        torch.manual_seed(7)
        x = torch.randn(40, 4, dtype=torch.float64)
        rotation, _ = torch.linalg.qr(torch.randn(4, 4, dtype=torch.float64))
        matrix = linear_cka_matrix({"x": x, "transformed": 3 * x @ rotation + 5,
                                    "constant": torch.ones(40, 2)})
        self.assertAlmostEqual(matrix[0, 0].item(), 1, places=10)
        self.assertAlmostEqual(matrix[0, 1].item(), 1, places=10)
        self.assertTrue(torch.isnan(matrix[0, 2]))
        self.assertTrue(torch.isnan(matrix[2, 2]))

    def test_cka_rejects_misaligned_or_insufficient_examples(self):
        with self.assertRaises(ValueError):
            linear_cka_matrix({"x": torch.randn(3, 5)})
        with self.assertRaises(ValueError):
            linear_cka_matrix({"x": torch.randn(6, 5), "y": torch.randn(5, 5)})

    def test_collection_uses_paired_inputs_and_caps_samples(self):
        model = nn.Module()
        model.netG_A, model.netG_B = Generator(), Generator()
        model.opt = SimpleNamespace(direction="BtoA")
        batches = [{"A": torch.zeros(3, 3, 8, 8), "B": torch.ones(3, 3, 8, 8)} for _ in range(2)]
        with self.assertWarns(UserWarning):
            representations = collect_block_representations(model, batches, "cpu", max_samples=5, pool_size=2)
        self.assertEqual(representations["G_A/one"].shape, (5, 12))
        self.assertTrue(torch.all(representations["G_A/one"] == 1))
        self.assertTrue(torch.all(representations["G_B/one"] == 0))

    def test_outputs_include_undefined_values(self):
        with tempfile.TemporaryDirectory() as folder:
            save_results(torch.tensor([[1.0, float("nan")], [float("nan"), float("nan")]]),
                         ["A", "B"], folder, {"samples": 4})
            with (Path(folder) / "cka.csv").open(encoding="utf-8", newline="") as file:
                rows = list(csv.reader(file))
            self.assertEqual(rows[1], ["A", "1.000000", ""])
            self.assertTrue((Path(folder) / "cka.png").is_file())
            self.assertTrue((Path(folder) / "metadata.json").is_file())

    def test_training_saves_gradients_and_cka_on_selected_epochs(self):
        opt = load_opt(Path("src/model/model_config.yaml"), Path("src/training/training_config.yaml"))
        opt.ngf = opt.ndf = 2
        opt.lambda_embedding = 0
        opt.pool_size = 0
        opt.global_losses, opt.blocks = {}, {}
        model = CycleGANModel(opt)
        loader = torch.utils.data.DataLoader([
            {"A": torch.randn(3, 32, 32), "B": torch.randn(3, 32, 32)} for _ in range(4)
        ], batch_size=2)
        with tempfile.TemporaryDirectory() as folder, warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            logger = pl.loggers.CSVLogger(folder, name="run")
            trainer = pl.Trainer(max_epochs=2, accelerator="cpu", logger=logger, enable_checkpointing=False,
                                 enable_progress_bar=False, enable_model_summary=False, num_sanity_val_steps=0,
                                 callbacks=[GradientPlotCallback(), CKACallback(4, 2, 2)])
            trainer.fit(model, loader, loader)
            run = Path(logger.log_dir)
            self.assertTrue((run / "gradients.png").is_file())
            self.assertFalse((run / "cka" / "epoch_001").exists())
            self.assertTrue((run / "cka" / "epoch_002" / "cka.png").is_file())
            self.assertTrue((run / "cka" / "epoch_002" / "cka.csv").is_file())
            self.assertTrue((run / "cka" / "epoch_002" / "metadata.json").is_file())


if __name__ == "__main__":
    unittest.main()
