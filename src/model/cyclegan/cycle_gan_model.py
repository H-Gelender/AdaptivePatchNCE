import itertools

import lightning.pytorch as pl
import torch
from torch import nn

from . import networks
from .image_pool import ImagePool
from .losses import ContentConsistencyLoss, EmbeddingDistributionLoss, GANLoss, GLOBAL_LOSSES, GlobalLossConfig


class CycleGANModel(pl.LightningModule):
    """CycleGAN with manual optimization for the two adversarial optimizers."""

    def __init__(self, opt):
        super().__init__()
        self.save_hyperparameters({"opt": vars(opt)})
        self.opt = opt
        self.automatic_optimization = False
        generator_args = (opt.ngf, opt.netG, opt.norm, not opt.no_dropout)
        block_configs = getattr(opt, "blocks", {})
        self.netG_A = networks.define_G(opt.input_nc, opt.output_nc, *generator_args, block_configs=block_configs)
        self.netG_B = networks.define_G(opt.output_nc, opt.input_nc, *generator_args, block_configs=block_configs)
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
        self.gan_loss = GANLoss(opt.gan_mode)
        self.l1 = ContentConsistencyLoss()
        self.embedding_loss = EmbeddingDistributionLoss()
        self.global_loss_weights = GlobalLossConfig.model_validate(getattr(opt, "global_losses", {})).model_dump()
        self.global_losses = nn.ModuleDict({name: GLOBAL_LOSSES[name]() for name, weight in
                                            self.global_loss_weights.items() if weight > 0})
        self.register_buffer("training_batch_count", torch.zeros((), dtype=torch.long))
        self._pending_gradients = {}
        self._pending_samples = {}
        from src.training.cyclegan.metrics import ImageMetrics
        self.val_metrics = ImageMetrics(distribution_metrics=getattr(opt, "distribution_metrics", False))

    def forward(self, image):
        """Translate from domain A to B; input and output are in [-1, 1]."""
        return self.netG_A(image)

    def configure_optimizers(self):
        args = dict(lr=self.opt.lr, betas=(self.opt.beta1, 0.999))
        groups = [
            {"params": list(block.parameters()) + list(self.netG_B.blocks[name].parameters()),
             "lr": block.spec.lr or self.opt.lr}
            for name, block in self.netG_A.blocks.items()
        ]
        gen = torch.optim.Adam(groups, **args)
        disc = torch.optim.Adam(itertools.chain(self.netD_A.parameters(), self.netD_B.parameters()),
                                lr=getattr(self.opt, "lr_d", self.opt.lr), betas=args["betas"])
        return [gen, disc], [networks.get_scheduler(gen, self.opt), networks.get_scheduler(disc, self.opt)]

    def on_train_epoch_start(self):
        for direction, generator in (("A", self.netG_A), ("B", self.netG_B)):
            for name, block in generator.blocks.items():
                frozen = (block.spec.freeze_after_epoch is not None and
                          self.current_epoch >= block.spec.freeze_after_epoch)
                block.layers.requires_grad_(block.spec.requires_grad and not frozen)
                if frozen:
                    key = (direction, name)
                    self._pending_gradients.pop(key, None)
                    self._pending_samples.pop(key, None)

    def training_step(self, batch, batch_idx):
        real_A, real_B = (batch["A"], batch["B"]) if self.opt.direction == "AtoB" else (batch["B"], batch["A"])
        step = int(self.training_batch_count.item())
        local_enabled = any(block.loss is not None and block.spec.loss_weight > 0 and block.should_update(step)
                            for block in self.netG_A.blocks.values())
        if local_enabled:
            fake_B, features_A = self.netG_A(real_A, return_features=True)
            fake_A, features_B = self.netG_B(real_B, return_features=True)
        else:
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
        rec_A, rec_B = self.netG_B(fake_B), self.netG_A(fake_A)
        losses["cycle_A"] = self.l1(rec_A, real_A) * self.opt.lambda_A
        losses["cycle_B"] = self.l1(rec_B, real_B) * self.opt.lambda_B
        for name, loss in self.global_losses.items():
            losses[f"global_{name}"] = (loss(rec_A, real_A) + loss(rec_B, real_B)) * self.global_loss_weights[name]
        if self.opt.lambda_identity:
            losses["idt_A"] = self.l1(self.netG_A(real_B), real_B) * self.opt.lambda_B * self.opt.lambda_identity
            losses["idt_B"] = self.l1(self.netG_B(real_A), real_A) * self.opt.lambda_A * self.opt.lambda_identity
        loss_G = sum(value * (self.opt.lambda_embedding if key.startswith("embedding_") else 1)
                     for key, value in losses.items())
        if local_enabled:
            for direction, generator, reconstruction, targets in (
                ("A", self.netG_A, rec_A, features_A), ("B", self.netG_B, rec_B, features_B)
            ):
                for name, local_loss in self.local_cycle_losses(generator, reconstruction, targets, step).items():
                    losses[f"local_{direction}/{name}"] = local_loss
                    loss_G = loss_G + local_loss * generator.blocks[name].spec.loss_weight
        if not torch.isfinite(loss_G):
            raise RuntimeError("Loss générateur non finie")
        if loss_G.requires_grad:
            self.manual_backward(loss_G)
        gradients = {}
        accumulate = getattr(self.opt, "accumulate_gradients", False)
        for direction, generator in (("A", self.netG_A), ("B", self.netG_B)):
            for name, block in generator.blocks.items():
                parameters = list(block.parameters())
                active = block.should_update(step)
                if accumulate and any(p.requires_grad for p in parameters):
                    key = (direction, name)
                    pending = self._pending_gradients.setdefault(key, [None] * len(parameters))
                    self._pending_samples[key] = self._pending_samples.get(key, 0) + real_A.size(0)
                    for index, parameter in enumerate(parameters):
                        if parameter.grad is not None:
                            value = parameter.grad.detach() * real_A.size(0)
                            pending[index] = value if pending[index] is None else pending[index] + value
                        parameter.grad = None
                    if active:
                        for parameter, value in zip(parameters, pending):
                            if value is not None:
                                parameter.grad = value / self._pending_samples[key]
                        self._pending_gradients.pop(key)
                        self._pending_samples.pop(key)
                elif not active:
                    for parameter in parameters:
                        parameter.grad = None
                if active:
                    norms = [parameter.grad.detach().norm(2) for parameter in parameters if parameter.grad is not None]
                    if norms:
                        gradients[f"train/grad_{direction}/{name}"] = torch.stack(norms).norm(2)
        if gradients:
            self.log_dict(gradients, on_step=False, on_epoch=True, batch_size=real_A.size(0))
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
        self.training_batch_count += 1
        self.log_dict({f"train/{key}": value.detach() for key, value in losses.items()},
                      on_step=False, on_epoch=True, batch_size=real_A.size(0))

    @staticmethod
    def local_cycle_losses(generator, reconstruction, targets, step):
        """Match features of reconstructed and original images, one block at a time."""
        losses = {}
        x = reconstruction.detach()
        for name, block in generator.blocks.items():
            active = block.loss is not None and block.spec.loss_weight > 0 and block.should_update(step)
            with torch.set_grad_enabled(active):
                x = block(x.detach())
                if active:
                    losses[name] = block.loss(x, targets[name].detach())
        return losses

    def validation_step(self, batch, batch_idx):
        real_A, real_B = (batch["A"], batch["B"]) if self.opt.direction == "AtoB" else (batch["B"], batch["A"])
        fake_B = self(real_A)
        self.val_metrics.update(fake_B, real_B)
        if batch_idx == 0 and not self.trainer.sanity_checking and not self.trainer.fast_dev_run and self.trainer.is_global_zero:
            from pathlib import Path
            from src.training.cyclegan.callbacks import save_sample_images
            save_sample_images(real_A, fake_B, real_B,
                               Path(self.logger.log_dir) / "samples" / f"epoch_{self.current_epoch + 1:03d}.png")

    def on_validation_epoch_end(self):
        scores = self.val_metrics.compute()
        self.log_dict({f"val/{key}": value for key, value in scores.items()}, prog_bar=True, sync_dist=True)
        self.val_metrics.reset()

    def on_train_epoch_end(self):
        for scheduler in self.lr_schedulers():
            if self.opt.lr_policy == "plateau":
                interval = self.trainer.check_val_every_n_epoch or 1
                if (self.current_epoch + 1) % interval == 0:
                    scheduler.step(-self.trainer.callback_metrics["val/ssim"])
            else:
                scheduler.step()
