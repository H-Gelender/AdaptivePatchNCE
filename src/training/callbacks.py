import csv
import math
import os
import tempfile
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
            reason = "Crash de gradient (NaN/Inf)"
        else:
            score = metrics[self.metric_name]
            if score > self.best_score + self.min_delta:
                self.best_score, self.best_epoch, self.counter = score, epoch, 0
                return False
            self.counter += 1
            if self.counter < self.patience:
                return False
            reason = f"Early stopping ({self.metric_name} stagnant x{self.patience})"

        self.stop_epoch = epoch
        self.stop_reason = reason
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

    for key in ("G_A", "D_A", "G_B", "D_B", "cycle_A", "cycle_B", "embedding_A", "embedding_B"):
        if key in rows[0]:
            points = [(int(row["epoch"]), float(row[key])) for row in rows if row.get(key)]
            if points:
                x, y = zip(*points)
                axes[0].plot(x, y, label=key)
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


def plot_embedding_distributions(features: dict, out_path: Path) -> None:
    """Compare activations des discriminateurs sur le premier lot de validation."""
    fig, axes = plt.subplots(1, len(features), figsize=(6 * len(features), 4), squeeze=False)
    for ax, (domain, (generated, target)) in zip(axes[0], features.items()):
        distributions = []
        for tensor in (generated, target):
            values = tensor.detach().reshape(-1)
            distributions.append(values[::max(1, values.numel() // 100_000)].cpu().numpy())
        ax.hist(distributions, bins=60, density=True, histtype="step", label=("Généré", "Cible"))
        ax.set(title=domain, xlabel="Activation", ylabel="Densité")
        ax.legend()
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


class CSVLogger:
    def __init__(self, filepath: Path) -> None:
        self.filepath = filepath
        self.filepath.parent.mkdir(parents=True, exist_ok=True)
        self.fieldnames = []
        if filepath.exists():
            with open(filepath, newline="") as f:
                self.fieldnames = next(csv.reader(f), [])

    def log(self, row: dict) -> None:
        new_fields = [key for key in row if key not in self.fieldnames]
        if self.fieldnames and new_fields:
            with open(self.filepath, newline="") as source:
                rows = list(csv.DictReader(source))
            self.fieldnames.extend(new_fields)
            temporary_path = None
            try:
                with tempfile.NamedTemporaryFile(
                    mode="w", newline="", dir=self.filepath.parent, delete=False
                ) as temporary:
                    temporary_path = temporary.name
                    writer = csv.DictWriter(temporary, fieldnames=self.fieldnames)
                    writer.writeheader()
                    writer.writerows(rows)
                os.replace(temporary_path, self.filepath)
            finally:
                if temporary_path and os.path.exists(temporary_path):
                    os.unlink(temporary_path)
        elif not self.fieldnames:
            self.fieldnames = list(row)
            with open(self.filepath, "w", newline="") as f:
                csv.DictWriter(f, fieldnames=self.fieldnames).writeheader()

        with open(self.filepath, "a", newline="") as f:
            csv.DictWriter(f, fieldnames=self.fieldnames).writerow(row)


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
