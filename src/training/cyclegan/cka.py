"""Compare block representations with linear CKA on validation images."""

import argparse
import csv
import json
import warnings
from pathlib import Path
from types import SimpleNamespace

import lightning.pytorch as pl
import torch
from torch.nn import functional as F

def linear_cka_matrix(representations):
    """Biased linear CKA using centered sample Gram matrices."""
    if not representations:
        raise ValueError("Aucune représentation fournie.")
    arrays = [x.detach().to(device="cpu", dtype=torch.float64) for x in representations.values()]
    count = arrays[0].shape[0]
    if count < 4 or any(x.ndim != 2 or x.shape[0] != count for x in arrays):
        raise ValueError("CKA nécessite au moins 4 exemples communs et une matrice 2D par bloc.")
    grams = []
    for array in arrays:
        centered = array - array.mean(dim=0, keepdim=True)
        grams.append(centered @ centered.T)
    grams = torch.stack(grams).flatten(start_dim=1)
    norms = torch.linalg.vector_norm(grams, dim=1)
    denominator = norms[:, None] * norms[None, :]
    numerator = grams @ grams.T
    result = torch.full_like(numerator, torch.nan)
    valid = denominator > 0
    result[valid] = (numerator[valid] / denominator[valid]).clamp(0, 1)
    return result


@torch.inference_mode()
def collect_batch_representations(model, batch, device, remaining, pool_size):
    first, second = ((batch["A"], batch["B"]) if model.opt.direction == "AtoB"
                     else (batch["B"], batch["A"]))
    first, second = first[:remaining].to(device), second[:remaining].to(device)
    features = {}
    for direction, generator, images in (("G_A", model.netG_A, first), ("G_B", model.netG_B, second)):
        _, activations = generator(images, return_features=True)
        for name, activation in activations.items():
            pooled = F.adaptive_avg_pool2d(activation, (pool_size, pool_size)).flatten(1)
            features[f"{direction}/{name}"] = pooled.float().cpu()
    return features, first.shape[0]


@torch.inference_mode()
def collect_block_representations(model, loader, device, max_samples, pool_size=4):
    """Use aligned HE/IHC pairs; pool each block's features to a spatial grid."""
    if max_samples < 4 or pool_size < 1:
        raise ValueError("max_samples doit être >= 4 et pool_size >= 1.")
    model.to(device).eval()
    features = {}
    count = 0
    for batch in loader:
        remaining = max_samples - count
        if remaining <= 0:
            break
        values, size = collect_batch_representations(model, batch, device, remaining, pool_size)
        for name, value in values.items():
            features.setdefault(name, []).append(value)
        count += size
    if count < 4:
        raise ValueError(f"Seulement {count} images disponibles : au moins 4 sont nécessaires pour CKA.")
    if count < 32:
        warnings.warn(f"Seulement {count} images : la CKA peut être très instable ou biaisée.")
    return {name: torch.cat(parts) for name, parts in features.items()}


def save_results(matrix, labels, output_dir, metadata):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    values = matrix.detach().cpu().numpy()
    with (output_dir / "cka.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["block", *labels])
        for name, row in zip(labels, values):
            writer.writerow([name, *[f"{v:.6f}" if torch.isfinite(torch.tensor(v)) else "" for v in row]])
    (output_dir / "metadata.json").write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    fig, ax = plt.subplots(figsize=(11, 9), constrained_layout=True)
    cmap = plt.get_cmap("viridis").copy()
    cmap.set_bad("lightgray")
    image = ax.imshow(np.ma.masked_invalid(values), cmap=cmap, vmin=0, vmax=1)
    ax.set_xticks(range(len(labels)), labels, rotation=45, ha="right", fontsize=8)
    ax.set_yticks(range(len(labels)), labels, fontsize=8)
    for row in range(len(labels)):
        for col in range(len(labels)):
            value = values[row, col]
            ax.text(col, row, f"{value:.2f}" if np.isfinite(value) else "—", ha="center", va="center",
                    color="black" if not np.isfinite(value) or value > 0.6 else "white", fontsize=7)
    fig.colorbar(image, ax=ax, label="CKA linéaire")
    ax.set_title(f"Similarité des blocs · {metadata['samples']} paires de validation")
    fig.savefig(output_dir / "cka.png", dpi=160)
    plt.close(fig)


def main():
    from src.model.cyclegan.cycle_gan_model import CycleGANModel
    from src.training.cyclegan.train import build_dataloaders

    parser = argparse.ArgumentParser(description="Comparer les blocs d'un checkpoint CycleGAN avec CKA linéaire.")
    parser.add_argument("checkpoint", type=Path, help="Checkpoint Lightning .ckpt à analyser")
    parser.add_argument("--max-samples", type=int, default=128, help="Nombre maximal de paires de validation")
    parser.add_argument("--batch-size", type=int, default=1, help="Batch d'inférence (1 par défaut)")
    parser.add_argument("--pool-size", type=int, default=4, help="Taille de la grille de pooling (4 par défaut)")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--output", type=Path, help="Dossier des résultats")
    args = parser.parse_args()
    if args.max_samples < 4 or args.batch_size < 1 or args.pool_size < 1:
        parser.error("--max-samples doit être >= 4 ; --batch-size et --pool-size doivent être >= 1")

    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    saved_options = checkpoint.get("hyper_parameters", {}).get("opt")
    if not isinstance(saved_options, dict):
        raise ValueError("Checkpoint incompatible : configuration du modèle absente.")
    opt = SimpleNamespace(**saved_options)
    opt.crop_size = getattr(opt, "crop_size", None)
    opt.batch_size, opt.num_workers = args.batch_size, 0
    pl.seed_everything(opt.seed, workers=True)
    _, loader = build_dataloaders(opt, sample_limit=getattr(opt, "sample_limit", None))
    model = CycleGANModel(opt)
    model.load_state_dict(checkpoint["state_dict"])
    device = "cuda" if args.device == "auto" and torch.cuda.is_available() else args.device
    device = "cpu" if device == "auto" else device
    representations = collect_block_representations(model, loader, device, args.max_samples, args.pool_size)
    matrix = linear_cka_matrix(representations)
    count = next(iter(representations.values())).shape[0]
    output = args.output or Path("outputs/cka") / args.checkpoint.parent.name / args.checkpoint.stem
    save_results(matrix, list(representations), output, {
        "checkpoint": str(args.checkpoint.resolve()), "checkpoint_epoch_zero_based": checkpoint.get("epoch"),
        "samples": count, "max_samples": args.max_samples, "pool_size": args.pool_size,
        "split": "validation", "seed": opt.seed, "sample_limit": getattr(opt, "sample_limit", None),
        "direction": opt.direction, "device": device, "cka": "linear_biased_centered_gram",
        "validation_files": [loader.dataset.dataset.he_paths[i].name for i in loader.dataset.indices[:count]],
    })
    print(f"CKA calculée sur {count} paires. Résultats : {output}")


if __name__ == "__main__":
    main()
