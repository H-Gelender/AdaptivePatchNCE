import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from PIL import Image

from src.training.train import BCIDataset, build_dataloaders


class TrainingCropTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        rows, cols = np.indices((300, 320))
        self.pixels = np.stack((rows % 256, cols % 256, (rows + cols) % 256), axis=-1).astype(np.uint8)
        for domain in ("HE", "IHC"):
            path = self.root / domain / "train"
            path.mkdir(parents=True)
            for name in ("one_tile_0_0.png", "two_tile_0_0.png"):
                Image.fromarray(self.pixels).save(path / name)

    def test_paired_crop_is_a_slice_without_resize(self):
        dataset = BCIDataset(self.root, "HE", "IHC", "train", crop_size=256)
        torch.manual_seed(42)
        batch = dataset[0]
        self.assertEqual(tuple(batch["A"].shape), (3, 256, 256))
        torch.testing.assert_close(batch["A"], batch["B"], rtol=0, atol=0)
        pixels = ((batch["A"].permute(1, 2, 0) + 1) * 127.5).round().byte().numpy()
        top, left = int(pixels[0, 0, 0]), int(pixels[0, 0, 1])
        np.testing.assert_array_equal(pixels, self.pixels[top:top + 256, left:left + 256])
        with Image.open(dataset.he_paths[0]) as original:
            self.assertEqual(original.size, (320, 300))

    def test_crop_only_applies_to_training_split(self):
        opt = SimpleNamespace(data_dir=self.root, he_subdir="HE", ihc_subdir="IHC", crop_size=256,
                              val_fraction=0.5, seed=42, batch_size=1, num_workers=0)
        train, validation = build_dataloaders(opt)
        self.assertEqual(tuple(next(iter(train))["A"].shape[-2:]), (256, 256))
        self.assertEqual(tuple(next(iter(validation))["A"].shape[-2:]), (300, 320))

    def test_too_large_crop_fails_without_padding(self):
        dataset = BCIDataset(self.root, "HE", "IHC", "train", crop_size=400)
        with self.assertRaisesRegex(ValueError, "trop petite"):
            dataset[0]


if __name__ == "__main__":
    unittest.main()
