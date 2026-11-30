from pathlib import Path
from pydantic import BaseModel, Field, model_validator


class PathsConfig(BaseModel):
    raw_dir: Path = Path("data/BCI_dataset")
    output_dir: Path = Path("data/processed")
    he_subdir: str = "HE"
    ihc_subdir: str = "IHC"
    splits: list[str] = ["train", "test"]


class TileConfig(BaseModel):
    tile_size: int = Field(default=512, gt=0)
    stride: int = Field(default=512, gt=0)


class PreprocessingConfig(BaseModel):
    paths: PathsConfig = PathsConfig()
    tile: TileConfig = TileConfig()

    @model_validator(mode="after")
    def validate_datasets(self) -> "PreprocessingConfig":
        for split in self.paths.splits:
            he_dir = self.paths.raw_dir / self.paths.he_subdir / split
            ihc_dir = self.paths.raw_dir / self.paths.ihc_subdir / split

            if not he_dir.exists() or not ihc_dir.exists():
                raise ValueError(f"Dossier manquant pour le split '{split}': {he_dir} ou {ihc_dir}")

            he_files = sorted(he_dir.glob("*.png"))
            ihc_files = sorted(ihc_dir.glob("*.png"))

            if len(he_files) != len(ihc_files):
                raise ValueError(
                    f"Tailles différentes pour '{split}': HE={len(he_files)}, IHC={len(ihc_files)}"
                )
        return self