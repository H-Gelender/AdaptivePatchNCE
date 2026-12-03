import csv
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import optuna
import torch
import yaml

from src.training.metrics import ImageWasserstein
from src.training.optuna_search import FIDPruningCallback, STAGES, export_results, main, make_storage, suggest_options
from src.training.train import load_opt


class BenchmarkTests(unittest.TestCase):
    def setUp(self):
        with Path("src/training/optuna_config.yaml").open(encoding="utf-8") as file:
            self.search = yaml.safe_load(file)
        self.opt = load_opt(Path("src/model/model_config.yaml"), Path("src/training/training_config.yaml"))

    def test_histogram_wasserstein_matches_known_extremes(self):
        metric = ImageWasserstein()
        black = torch.zeros(2, 3, 8, 8)
        metric.update(black, torch.ones_like(black))
        self.assertAlmostEqual(metric.compute().item(), 255 / 256)
        metric.reset()
        metric.update(black, black)
        self.assertEqual(metric.compute().item(), 0)

    def test_four_stages_inherit_previous_configuration(self):
        base = self.opt
        for stage in range(1, 5):
            study = optuna.create_study(direction="minimize")
            trial = study.ask()
            updated = suggest_options(trial, base, self.search, stage)
            self.assertEqual(set(updated.blocks), set(base.blocks))
            if stage == 1:
                self.assertEqual(updated.lambda_A, updated.lambda_B)
                self.assertTrue(all(block["lr"] == updated.lr for block in updated.blocks.values()))
            if stage == 2:
                for block in updated.blocks.values():
                    self.assertLess(block["phase"], block["period"])
                    self.assertGreaterEqual(block["lr"], updated.lr * 0.25)
                    self.assertLessEqual(block["lr"], updated.lr * 4)
            if stage == 3:
                for block in updated.blocks.values():
                    if block["loss"] == "none":
                        self.assertEqual(block["loss_weight"], 0)
            if stage == 4:
                self.assertTrue(all(block["freeze_after_epoch"] in (None, 3, 6)
                                    for block in updated.blocks.values()))
            base = updated

    def test_pruning_and_ssim_constraint_use_same_epoch(self):
        class Trial:
            def __init__(self):
                self.reports, self.attrs, self.prune = [], {}, False
            def set_user_attr(self, key, value):
                self.attrs[key] = value
            def report(self, value, step):
                self.reports.append((step, value))
            def should_prune(self):
                return self.prune
        trial = Trial()
        callback = FIDPruningCallback(trial, ssim_min=0.4)
        trainer = SimpleNamespace(sanity_checking=False, current_epoch=1, callback_metrics={})
        for epoch, values in ((1, (20, 0.2, 10, 0.1)), (3, (30, 0.5, 11, 0.2)),
                              (5, (10, 0.6, 12, 0.3))):
            trainer.current_epoch = epoch
            trainer.callback_metrics = {f"val/{key}": torch.tensor(value) for key, value in
                                        zip(("fid", "ssim", "psnr", "wd"), values)}
            callback.on_validation_end(trainer, None)
        self.assertEqual(trial.reports, [(4, 30), (6, 10)])
        self.assertEqual(callback.best["epoch"], 6)
        self.assertEqual(callback.best["fid"], 10)
        self.assertAlmostEqual(callback.best["ssim"], 0.6, places=5)
        trial.prune = True
        with self.assertRaises(optuna.TrialPruned):
            callback.on_validation_end(trainer, None)

    def test_journal_and_export(self):
        with tempfile.TemporaryDirectory() as folder:
            study = optuna.create_study(study_name="test", storage=make_storage(folder), direction="minimize")
            trial = study.ask()
            trial.suggest_float("ssim", 0.1, 0.9)
            trial.set_user_attr("best_validation", {"fid": 10.0, "ssim": 0.5, "psnr": 15, "wd": 0.2, "epoch": 2})
            study.tell(trial, 10.0)
            loaded = optuna.load_study(study_name="test", storage=make_storage(folder))
            self.assertEqual(loaded.best_value, 10.0)
            export_results(loaded, folder)
            with (Path(folder) / "trials.csv").open(encoding="utf-8", newline="") as file:
                rows = list(csv.DictReader(file))
            self.assertEqual(rows[0]["fid"], "10.0")
            self.assertEqual(rows[0]["ssim"], "0.5")
            self.assertIn("param/ssim", rows[0])
            (Path(folder) / "study.db").touch()
            self.assertTrue((Path(folder) / "study.log").exists())

    def test_existing_sqlite_is_not_replaced(self):
        with tempfile.TemporaryDirectory() as folder:
            (Path(folder) / "study.db").touch()
            with self.assertRaisesRegex(RuntimeError, "SQLite"):
                make_storage(folder)

    def test_command_resumes_and_inherits_stage(self):
        with tempfile.TemporaryDirectory() as folder:
            previous = os.getcwd()
            os.chdir(folder)
            try:
                config = Path("config.yaml")
                config.write_text(yaml.safe_dump(self.search), encoding="utf-8")
                def fake_trial(trial, options, search, study_dir, stage):
                    trial.set_user_attr("resolved_options", vars(options))
                    trial.set_user_attr("best_validation", {"fid": 10.0, "ssim": 0.5, "psnr": 15, "wd": 0.2, "epoch": 2})
                    return 10.0
                with patch("src.training.optuna_search.load_opt", return_value=self.opt), \
                     patch("src.training.optuna_search.run_trial", side_effect=fake_trial):
                    for stage in (1, 1, 2):
                        with patch("sys.argv", ["optuna_search", "--config", str(config), "--stage", str(stage), "--n-trials", "1"]):
                            main()
                root = Path("outputs/optuna") / self.search["study_name"]
                stage1 = optuna.load_study(study_name=STAGES[0], storage=make_storage(root / STAGES[0]))
                stage2 = optuna.load_study(study_name=STAGES[1], storage=make_storage(root / STAGES[1]))
                self.assertEqual(len(stage1.trials), 2)
                self.assertEqual(stage2.user_attrs["parent_trial"], stage1.best_trial.number)
                interrupted = stage1.ask()
                interrupted.suggest_float("lr_g", 5e-5, 5e-4, log=True)
                with patch("src.training.optuna_search.load_opt", return_value=self.opt), \
                     patch("src.training.optuna_search.run_trial", side_effect=fake_trial), \
                     patch("sys.argv", ["optuna_search", "--config", str(config), "--stage", "1",
                                        "--n-trials", "1", "--retry-interrupted"]):
                    main()
                stage1 = optuna.load_study(study_name=STAGES[0], storage=make_storage(root / STAGES[0]))
                self.assertEqual(stage1.trials[2].state, optuna.trial.TrialState.FAIL)
                self.assertEqual(stage1.trials[3].state, optuna.trial.TrialState.COMPLETE)
                self.assertEqual(stage1.trials[3].user_attrs["retry_of"], 2)
            finally:
                os.chdir(previous)


if __name__ == "__main__":
    unittest.main()
