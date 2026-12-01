import torch
from torchmetrics.image import PeakSignalNoiseRatio, StructuralSimilarityIndexMeasure


class ImageMetrics:
    def __init__(self, device: torch.device) -> None:
        self.psnr = PeakSignalNoiseRatio(data_range=1.0).to(device)
        self.ssim = StructuralSimilarityIndexMeasure(data_range=1.0).to(device)

    @staticmethod
    def _to_01(tensor: torch.Tensor) -> torch.Tensor:
        return ((tensor.detach() + 1.0) / 2.0).clamp(0.0, 1.0)

    def update(self, fake_b: torch.Tensor, real_b: torch.Tensor) -> None:
        fake, real = self._to_01(fake_b), self._to_01(real_b)
        self.psnr.update(fake, real)
        self.ssim.update(fake, real)

    def compute(self) -> dict[str, float]:
        return {
            "psnr": self.psnr.compute().item(),
            "ssim": self.ssim.compute().item(),
        }

    def reset(self) -> None:
        self.psnr.reset()
        self.ssim.reset()
