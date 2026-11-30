from pathlib import Path
import matplotlib.pyplot as plt
from PIL import Image
from src.preprocessing.preprocessing import load_config
from src.preprocessing.schema import PreprocessingConfig


def plot_pairs(
    he_paths: list[Path],
    ihc_paths: list[Path],
    title: str = "",
    save_path: Path | None = None,
) -> None:
    """Affiche une ou plusieurs paires (H&E en haut, IHC en bas)."""
    n = len(he_paths)
    fig, axes = plt.subplots(2, n, figsize=(4 * n, 8), squeeze=False)

    for i, (he_p, ihc_p) in enumerate(zip(he_paths, ihc_paths)):
        axes[0, i].imshow(Image.open(he_p))
        axes[0, i].set_title(f"HE: {he_p.name}", fontsize=9)
        axes[0, i].axis("off")

        axes[1, i].imshow(Image.open(ihc_p))
        axes[1, i].set_title(f"IHC: {ihc_p.name}", fontsize=9)
        axes[1, i].axis("off")

    if title:
        fig.suptitle(title, fontsize=12)
    plt.tight_layout()

    if save_path:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
    else:
        plt.show()


def plot_raw_vs_tiles(
    config: PreprocessingConfig,
    split: str = "train",
    index: int = 0,
    save_dir: Path | None = None,
) -> None:
    """Compare une image brute (HE/IHC) et toutes ses tuiles preprocessées."""
    paths = config.paths
    he_raw_files = sorted((paths.raw_dir / paths.he_subdir / split).glob("*.png"))
    he_raw = he_raw_files[index]
    ihc_raw = paths.raw_dir / paths.ihc_subdir / split / he_raw.name

    # 1. Paire brute
    plot_pairs(
        [he_raw],
        [ihc_raw],
        title=f"Raw ({split}) - {he_raw.stem}",
        save_path=save_dir / f"{he_raw.stem}_raw.png" if save_dir else None,
    )

    # 2. Tuiles correspondantes
    he_tiles = sorted((paths.output_dir / paths.he_subdir / split).glob(f"{he_raw.stem}_tile_*.png"))
    ihc_tiles = [paths.output_dir / paths.ihc_subdir / split / p.name for p in he_tiles]

    plot_pairs(
        he_tiles,
        ihc_tiles,
        title=f"Tiles ({split}) - {he_raw.stem} ({len(he_tiles)} tuiles)",
        save_path=save_dir / f"{he_raw.stem}_tiles.png" if save_dir else None,
    )


if __name__ == "__main__":
    cfg = load_config(Path("src/preprocessing/preprocessing-conf.yaml"))
    plot_raw_vs_tiles(cfg, split="train", index=0, save_dir=Path("outputs/vis"))