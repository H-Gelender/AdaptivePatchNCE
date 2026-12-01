import torch
from torch import nn
from torchmetrics.image import PeakSignalNoiseRatio, StructuralSimilarityIndexMeasure


class ImageMetrics(nn.Module):
    def __init__(self):
        super().__init__()
        self.psnr = PeakSignalNoiseRatio(data_range=1.0)
        self.ssim = StructuralSimilarityIndexMeasure(data_range=1.0)

    def update(self, generated, target):
        generated, target = (((x.detach() + 1) / 2).clamp(0, 1) for x in (generated, target))
        self.psnr.update(generated, target)
        self.ssim.update(generated, target)

    def compute(self):
        return {"psnr": self.psnr.compute(), "ssim": self.ssim.compute()}

    def reset(self):
        self.psnr.reset()
        self.ssim.reset()
