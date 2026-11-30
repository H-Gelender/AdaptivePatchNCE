from pathlib import Path
import yaml
from PIL import Image
from src.preprocessing.schema import PreprocessingConfig


class ImageTiler:
    def __init__(self, config: PreprocessingConfig) -> None:
        self.config = config
        self.tile_size = config.tile.tile_size
        self.stride = config.tile.stride

    def _tile_image(self, img_path: Path, out_dir: Path) -> int:
        img = Image.open(img_path)
        w, h = img.size
        count = 0

        for row, y in enumerate(range(0, h - self.tile_size + 1, self.stride)):
            for col, x in enumerate(range(0, w - self.tile_size + 1, self.stride)):
                tile = img.crop((x, y, x + self.tile_size, y + self.tile_size))
                tile_name = f"{img_path.stem}_tile_{row}_{col}{img_path.suffix}"
                tile.save(out_dir / tile_name)
                count += 1

        return count

    def run(self) -> None:
        paths = self.config.paths

        for split in paths.splits:
            he_in = paths.raw_dir / paths.he_subdir / split
            ihc_in = paths.raw_dir / paths.ihc_subdir / split
            he_out = paths.output_dir / paths.he_subdir / split
            ihc_out = paths.output_dir / paths.ihc_subdir / split

            he_out.mkdir(parents=True, exist_ok=True)
            ihc_out.mkdir(parents=True, exist_ok=True)

            he_files = sorted(he_in.glob("*.png"))
            he_total, ihc_total = 0, 0

            for he_path in he_files:
                ihc_path = ihc_in / he_path.name
                if not ihc_path.exists():
                    raise FileNotFoundError(f"Paire IHC manquante pour {he_path.name}")

                he_total += self._tile_image(he_path, he_out)
                ihc_total += self._tile_image(ihc_path, ihc_out)

            print(f"[{split}] Taille finale -> HE: {he_total} images | IHC: {ihc_total} images")


def load_config(path: Path) -> PreprocessingConfig:
    with open(path, "r") as f:
        return PreprocessingConfig(**yaml.safe_load(f))


if __name__ == "__main__":
    cfg = load_config(Path("src/preprocessing/preprocessing-conf.yaml"))
    ImageTiler(cfg).run()