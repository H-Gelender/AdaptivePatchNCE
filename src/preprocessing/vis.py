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

    for column, he_path, ihc_path in zip(axes.T, he_paths, ihc_paths):
        for ax, label, path in zip(column, ("HE", "IHC"), (he_path, ihc_path)):
            with Image.open(path) as image:
                ax.imshow(image)
            ax.set_title(f"{label}: {path.name}", fontsize=9)
            ax.axis("off")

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

    plot_pairs(
        [he_raw],
        [ihc_raw],
        title=f"Raw ({split}) - {he_raw.stem}",
        save_path=save_dir / f"{he_raw.stem}_raw.png" if save_dir else None,
    )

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
