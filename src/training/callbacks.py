import torch
from torchvision.utils import save_image


def save_sample_images(real_a, fake_b, real_b, out_path):
    """Save up to four input, generated and target images."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    grid = torch.cat([real_a[:4], fake_b[:4], real_b[:4]], dim=0)
    save_image((grid + 1.0) / 2.0, out_path, nrow=min(4, real_a.size(0)))
