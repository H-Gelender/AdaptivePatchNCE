import csv
import warnings
from pathlib import Path

import lightning.pytorch as pl
import torch
from torchvision.utils import save_image


def save_sample_images(real_a, fake_b, real_b, out_path):
    """Save up to four input, generated and target images."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    grid = torch.cat([real_a[:4], fake_b[:4], real_b[:4]], dim=0)
    save_image((grid + 1.0) / 2.0, out_path, nrow=min(4, real_a.size(0)))


def plot_block_gradients(metrics_path, out_path):
    """Plot the epoch-averaged gradient norms recorded in Lightning's CSV log."""
    metrics_path, out_path = Path(metrics_path), Path(out_path)
    if not metrics_path.exists():
        return False
    with metrics_path.open(newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        columns = [name for name in (reader.fieldnames or []) if name.startswith(("train/grad_A/", "train/grad_B/"))]
        if not columns:
            return False
        series = {name: [] for name in columns}
        for row in reader:
            if not row.get("epoch"):
                continue
            for name in columns:
                if row.get(name):
                    series[name].append((int(row["epoch"]) + 1, float(row[name])))
    if not any(series.values()):
        return False

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(2, 1, figsize=(11, 8), sharex=True, constrained_layout=True)
    for direction, ax in zip(("A", "B"), axes):
        prefix = f"train/grad_{direction}/"
        for name, points in series.items():
            if name.startswith(prefix) and points:
                epochs, values = zip(*points)
                ax.plot(epochs, values, marker=".", label=name.removeprefix(prefix))
        ax.set_title(f"G_{direction} — norme des gradients par bloc")
        ax.set_ylabel("Norme L2 moyenne")
        ax.grid(True, alpha=0.25)
        if ax.lines:
            ax.legend(fontsize="small")
    axes[-1].set_xlabel("Époque")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(out_path, dpi=150)
    plt.close(figure)
    return True


class GradientPlotCallback(pl.Callback):
    """Update the figure from completed epochs and once training finishes."""

    def update_plot(self, trainer):
        if not trainer.is_global_zero or trainer.fast_dev_run or trainer.logger is None:
            return
        trainer.logger.save()
        log_dir = Path(trainer.logger.log_dir)
        plot_block_gradients(log_dir / "metrics.csv", log_dir / "gradients.png")

    def on_train_epoch_start(self, trainer, pl_module):
        self.update_plot(trainer)

    def on_fit_end(self, trainer, pl_module):
        self.update_plot(trainer)

    def on_exception(self, trainer, pl_module, exception):
        self.update_plot(trainer)


class CKACallback(pl.Callback):
    """Collect validation features during fit and save one CKA matrix per selected epoch."""

    def __init__(self, max_samples=128, every_n_epochs=1, pool_size=4):
        super().__init__()
        if max_samples < 4 or every_n_epochs < 1 or pool_size < 1:
            raise ValueError("CKA : max_samples doit être >= 4, every_n_epochs et pool_size >= 1.")
        self.max_samples = max_samples
        self.every_n_epochs = every_n_epochs
        self.pool_size = pool_size
        self.features = {}
        self.count = 0
        self.active = False

    def on_validation_epoch_start(self, trainer, pl_module):
        self.features, self.count = {}, 0
        self.active = (not trainer.sanity_checking and not trainer.fast_dev_run and trainer.is_global_zero
                       and trainer.logger is not None and (trainer.current_epoch + 1) % self.every_n_epochs == 0)
        if self.active and trainer.world_size != 1:
            warnings.warn("CKA pendant l'entraînement requiert un seul processus ; calcul ignoré.")
            self.active = False

    def on_validation_batch_end(self, trainer, pl_module, outputs, batch, batch_idx, dataloader_idx=0):
        if not self.active or dataloader_idx != 0 or self.count >= self.max_samples:
            return
        from .cka import collect_batch_representations

        values, size = collect_batch_representations(pl_module, batch, pl_module.device,
                                                      self.max_samples - self.count, self.pool_size)
        for name, value in values.items():
            self.features.setdefault(name, []).append(value)
        self.count += size

    def on_validation_epoch_end(self, trainer, pl_module):
        if not self.active:
            return
        if self.count < 4:
            warnings.warn(f"CKA ignorée : {self.count} paires de validation, au moins 4 sont nécessaires.")
        else:
            from .cka import linear_cka_matrix, save_results

            if self.count < 32:
                warnings.warn(f"CKA calculée sur {self.count} paires : résultat potentiellement instable ou biaisé.")
            representations = {name: torch.cat(parts) for name, parts in self.features.items()}
            matrix = linear_cka_matrix(representations)
            epoch = trainer.current_epoch + 1
            save_results(matrix, list(representations), Path(trainer.logger.log_dir) / "cka" / f"epoch_{epoch:03d}", {
                "epoch": epoch, "samples": self.count, "max_samples": self.max_samples,
                "pool_size": self.pool_size, "split": "validation", "direction": pl_module.opt.direction,
                "cka": "linear_biased_centered_gram",
            })
        self.features = {}
        self.active = False
