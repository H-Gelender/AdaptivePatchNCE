import itertools

import lightning.pytorch as pl
import torch
from torch import nn

from . import networks
from .image_pool import ImagePool


class CycleGANModel(pl.LightningModule):
    """CycleGAN with manual optimization for the two adversarial optimizers."""

    def __init__(self, opt):
        super().__init__()
        self.save_hyperparameters({"opt": vars(opt)})
        self.opt = opt
        self.automatic_optimization = False
        self.netG_A = networks.define_G(opt.input_nc, opt.output_nc, opt.ngf, opt.netG, opt.norm, not opt.no_dropout)
        self.netG_B = networks.define_G(opt.output_nc, opt.input_nc, opt.ngf, opt.netG, opt.norm, not opt.no_dropout)
        self.netD_A = networks.define_D(opt.output_nc, opt.ndf, opt.netD, opt.n_layers_D, opt.norm)
        self.netD_B = networks.define_D(opt.input_nc, opt.ndf, opt.netD, opt.n_layers_D, opt.norm)
        for net in (self.netG_A, self.netG_B, self.netD_A, self.netD_B):
            networks.init_weights(net, opt.init_type, opt.init_gain)
        if opt.lambda_identity > 0 and opt.input_nc != opt.output_nc:
            raise ValueError("Identity loss requires matching input and output channels")
        self.fake_A_pool = ImagePool(opt.pool_size)
        self.fake_B_pool = ImagePool(opt.pool_size)
        if opt.gan_mode == "wgangp":
            raise ValueError("wgangp nécessite une pénalité de gradient qui n’est pas encore intégrée")
        self.gan_loss = networks.GANLoss(opt.gan_mode)
        self.l1 = nn.L1Loss()
        self.embedding_loss = networks.EmbeddingDistributionLoss()
        from src.training.metrics import ImageMetrics
        self.val_metrics = ImageMetrics()

    def forward(self, image):
        """Translate from domain A to B; input and output are in [-1, 1]."""
        return self.netG_A(image)

    def configure_optimizers(self):
        args = dict(lr=self.opt.lr, betas=(self.opt.beta1, 0.999))
        gen = torch.optim.Adam(itertools.chain(self.netG_A.parameters(), self.netG_B.parameters()), **args)
        disc = torch.optim.Adam(itertools.chain(self.netD_A.parameters(), self.netD_B.parameters()), **args)
        return [gen, disc], [networks.get_scheduler(gen, self.opt), networks.get_scheduler(disc, self.opt)]

    def training_step(self, batch, batch_idx):
        real_A, real_B = (batch["A"], batch["B"]) if self.opt.direction == "AtoB" else (batch["B"], batch["A"])
        fake_B, fake_A = self.netG_A(real_A), self.netG_B(real_B)
        opt_G, opt_D = self.optimizers()

        self.toggle_optimizer(opt_G)
        opt_G.zero_grad()
        losses = {}
        for name, discriminator, fake, real in (
            ("A", self.netD_A, fake_B, real_B), ("B", self.netD_B, fake_A, real_A)
        ):
            if self.opt.lambda_embedding:
                prediction, fake_features = discriminator(fake, return_features=True)
                with torch.no_grad():
                    _, real_features = discriminator(real, return_features=True)
                losses[f"embedding_{name}"] = self.embedding_loss(fake_features, real_features)
            else:
                prediction = discriminator(fake)
            losses[f"G_{name}"] = self.gan_loss(prediction, True)
        losses["cycle_A"] = self.l1(self.netG_B(fake_B), real_A) * self.opt.lambda_A
        losses["cycle_B"] = self.l1(self.netG_A(fake_A), real_B) * self.opt.lambda_B
        if self.opt.lambda_identity:
            losses["idt_A"] = self.l1(self.netG_A(real_B), real_B) * self.opt.lambda_B * self.opt.lambda_identity
            losses["idt_B"] = self.l1(self.netG_B(real_A), real_A) * self.opt.lambda_A * self.opt.lambda_identity
        loss_G = sum(value * (self.opt.lambda_embedding if key.startswith("embedding_") else 1)
                     for key, value in losses.items())
        if not torch.isfinite(loss_G):
            raise RuntimeError("Loss générateur non finie")
        self.manual_backward(loss_G)
        opt_G.step()
        self.untoggle_optimizer(opt_G)

        self.toggle_optimizer(opt_D)
        opt_D.zero_grad()
        for name, discriminator, real, fake, pool in (
            ("A", self.netD_A, real_B, fake_B, self.fake_B_pool),
            ("B", self.netD_B, real_A, fake_A, self.fake_A_pool),
        ):
            losses[f"D_{name}"] = (self.gan_loss(discriminator(real), True) +
                                    self.gan_loss(discriminator(pool.query(fake).detach()), False)) * 0.5
        loss_D = losses["D_A"] + losses["D_B"]
        if not torch.isfinite(loss_D):
            raise RuntimeError("Loss discriminateur non finie")
        self.manual_backward(loss_D)
        opt_D.step()
        self.untoggle_optimizer(opt_D)
        self.log_dict({f"train/{key}": value.detach() for key, value in losses.items()},
                      on_step=False, on_epoch=True, batch_size=real_A.size(0))

    def validation_step(self, batch, batch_idx):
        real_A, real_B = (batch["A"], batch["B"]) if self.opt.direction == "AtoB" else (batch["B"], batch["A"])
        fake_B = self(real_A)
        self.val_metrics.update(fake_B, real_B)
        if batch_idx == 0 and not self.trainer.sanity_checking and not self.trainer.fast_dev_run and self.trainer.is_global_zero:
            from pathlib import Path
            from src.training.callbacks import save_sample_images
            save_sample_images(real_A, fake_B, real_B,
                               Path(self.logger.log_dir) / "samples" / f"epoch_{self.current_epoch + 1:03d}.png")

    def on_validation_epoch_end(self):
        scores = self.val_metrics.compute()
        self.log_dict({f"val/{key}": value for key, value in scores.items()}, prog_bar=True, sync_dist=True)
        self.val_metrics.reset()

    def on_train_epoch_end(self):
        for scheduler in self.lr_schedulers():
            if self.opt.lr_policy == "plateau":
                scheduler.step(-self.trainer.callback_metrics["val/ssim"])
            else:
                scheduler.step()
