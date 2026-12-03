import torch
from torch import nn
from torchmetrics.image import PeakSignalNoiseRatio, StructuralSimilarityIndexMeasure


class ImageWasserstein(nn.Module):
    """Mean 1-Wasserstein distance between RGB intensity histograms in [0, 1]."""

    def __init__(self, bins=256):
        super().__init__()
        self.bins = bins
        self.register_buffer("generated_hist", torch.zeros(3, bins, dtype=torch.float64))
        self.register_buffer("target_hist", torch.zeros(3, bins, dtype=torch.float64))

    def update(self, generated, target):
        for images, histogram in ((generated, self.generated_hist), (target, self.target_hist)):
            images = images.detach().float().cpu()
            for channel in range(3):
                histogram[channel] += torch.histc(images[:, channel], bins=self.bins, min=0, max=1).to(histogram.device)

    def compute(self):
        if self.generated_hist.sum() == 0 or self.target_hist.sum() == 0:
            raise ValueError("La distance de Wasserstein nécessite des images générées et cibles.")
        generated = self.generated_hist / self.generated_hist.sum(dim=1, keepdim=True)
        target = self.target_hist / self.target_hist.sum(dim=1, keepdim=True)
        return (generated.cumsum(dim=1) - target.cumsum(dim=1)).abs()[:, :-1].sum(dim=1).mean() / self.bins

    def reset(self):
        self.generated_hist.zero_()
        self.target_hist.zero_()


class ImageMetrics(nn.Module):
    def __init__(self, distribution_metrics=False):
        super().__init__()
        self.psnr = PeakSignalNoiseRatio(data_range=1.0)
        self.ssim = StructuralSimilarityIndexMeasure(data_range=1.0)
        if distribution_metrics:
            from torchmetrics.image.fid import FrechetInceptionDistance
            self.fid = FrechetInceptionDistance(feature=2048, normalize=True).set_dtype(torch.float64)
            self.wd = ImageWasserstein()
        else:
            self.fid = None
            self.wd = None

    def update(self, generated, target):
        generated, target = (((x.detach() + 1) / 2).clamp(0, 1) for x in (generated, target))
        self.psnr.update(generated, target)
        self.ssim.update(generated, target)
        if self.fid is not None:
            self.fid.update(generated, real=False)
            self.fid.update(target, real=True)
            self.wd.update(generated, target)

    def compute(self):
        scores = {"psnr": self.psnr.compute(), "ssim": self.ssim.compute()}
        if self.fid is not None:
            scores.update(fid=self.fid.compute(), wd=self.wd.compute())
        return scores

    def reset(self):
        self.psnr.reset()
        self.ssim.reset()
        if self.fid is not None:
            self.fid.reset()
            self.wd.reset()
