import csv
import math
from pathlib import Path

import matplotlib.pyplot as plt
import torch
from torchvision.utils import save_image


class EarlyStopping:
    def __init__(self, metric_name: str = "ssim", patience: int = 15, min_delta: float = 1e-4) -> None:
        self.metric_name = metric_name
        self.patience = patience
        self.min_delta = min_delta
        self.best_score = -float("inf")
        self.best_epoch: int | None = None
        self.counter = 0
        self.stop_epoch: int | None = None
        self.stop_reason: str | None = None

    def step(self, epoch: int, losses: dict[str, float], metrics: dict[str, float]) -> bool:
        if any(not math.isfinite(v) for v in losses.values()):
            self.stop_epoch = epoch
            self.stop_reason = "Crash de gradient (NaN/Inf)"
            return True

        score = metrics[self.metric_name]
        if score > self.best_score + self.min_delta:
            self.best_score = score
            self.best_epoch = epoch
            self.counter = 0
            return False

        self.counter += 1
        if self.counter < self.patience:
            return False
        self.stop_epoch = epoch
        self.stop_reason = f"Early stopping ({self.metric_name} stagnant x{self.patience})"
        return True


def plot_history(
    csv_path: Path,
    out_path: Path,
    best_epoch: int | None = None,
    stop_epoch: int | None = None,
    stop_reason: str | None = None,
) -> None:
    """Trace les courbes de losses, PSNR et SSIM avec marqueurs d'early stopping."""
    with open(csv_path, "r") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        return

    epochs = [int(r["epoch"]) for r in rows]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))

    for key in ("G_A", "D_A", "G_B", "D_B", "cycle_A", "cycle_B"):
        if key in rows[0]:
            axes[0].plot(epochs, [float(r[key]) for r in rows], label=key)
    axes[0].set_title("Losses")
    axes[0].legend(fontsize=8)

    for ax, metric, color in zip(axes[1:], ("psnr", "ssim"), ("tab:blue", "tab:green")):
        ax.plot(epochs, [float(row[metric]) for row in rows], color=color)
        ax.set_title(f"Validation {metric.upper()}")

    for ax in axes:
        ax.set_xlabel("Epoch")
        ax.grid(True, alpha=0.3)
        if best_epoch is not None:
            ax.axvline(best_epoch, color="green", linestyle="--", alpha=0.7, label=f"Best ({best_epoch})")
        if stop_epoch is not None:
            ax.axvline(stop_epoch, color="red", linestyle="--", alpha=0.8, label=f"Stop ({stop_epoch})")

    if stop_reason:
        fig.suptitle(f"Arrêt à l'epoch {stop_epoch} : {stop_reason}", color="red", fontsize=11)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def save_sample_images(
    real_a: torch.Tensor,
    fake_b: torch.Tensor,
    real_b: torch.Tensor,
    out_path: Path,
) -> None:
    """Sauvegarde une grille [HE | IHC généré | IHC réel] pour suivi visuel."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    grid = torch.cat([real_a[:4], fake_b[:4], real_b[:4]], dim=0)
    save_image((grid + 1.0) / 2.0, out_path, nrow=min(4, real_a.size(0)))


class CSVLogger:
    def __init__(self, filepath: Path) -> None:
        self.filepath = filepath
        self.filepath.parent.mkdir(parents=True, exist_ok=True)
        self._header_written = filepath.exists()

    def log(self, row: dict) -> None:
        with open(self.filepath, "a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=row.keys())
            if not self._header_written:
                writer.writeheader()
                self._header_written = True
            writer.writerow(row)


class BestCheckpoint:
    def __init__(self, metric_name: str = "ssim") -> None:
        self.metric_name = metric_name
        self.best_score = -float("inf")

    def step(self, model, metrics: dict[str, float]) -> bool:
        score = metrics[self.metric_name]
        if score > self.best_score:
            self.best_score = score
            model.save_networks("best")
            return True
        return False
