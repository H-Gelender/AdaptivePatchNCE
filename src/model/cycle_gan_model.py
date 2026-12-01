import itertools

import torch

from .image_pool import ImagePool
from .base_model import BaseModel
from . import networks


class CycleGANModel(BaseModel):
    """CycleGAN for unpaired image translation (https://arxiv.org/abs/1703.10593)."""

    @staticmethod
    def modify_commandline_options(parser, is_train=True):
        parser.set_defaults(no_dropout=True)
        if is_train:
            parser.add_argument("--lambda_A", type=float, default=10.0, help="weight for cycle loss (A -> B -> A)")
            parser.add_argument("--lambda_B", type=float, default=10.0, help="weight for cycle loss (B -> A -> B)")
            parser.add_argument("--lambda_embedding", type=float, default=0.0, help="weight for embedding distribution loss")
            parser.add_argument(
                "--lambda_identity",
                type=float,
                default=0.5,
                help="weight for identity loss relative to cycle loss",
            )

        return parser

    def __init__(self, opt):
        super().__init__(opt)
        self.loss_names = ["D_A", "G_A", "cycle_A", "idt_A", "D_B", "G_B", "cycle_B", "idt_B"]
        self.lambda_embedding = getattr(opt, "lambda_embedding", 0.0)
        if self.isTrain and self.lambda_embedding:
            self.loss_names += ["embedding_A", "embedding_B"]
        self.lambda_embedding = getattr(opt, "lambda_embedding", 0.0)
        if self.isTrain and self.lambda_embedding:
            self.loss_names += ["embedding_A", "embedding_B"]
        visual_names_A = ["real_A", "fake_B", "rec_A"]
        visual_names_B = ["real_B", "fake_A", "rec_B"]
        if self.isTrain and self.opt.lambda_identity > 0.0:
            visual_names_A.append("idt_B")
            visual_names_B.append("idt_A")

        self.visual_names = visual_names_A + visual_names_B
        self.model_names = ["G_A", "G_B"]
        if self.isTrain:
            self.model_names += ["D_A", "D_B"]

        generator_args = opt.ngf, opt.netG, opt.norm, not opt.no_dropout
        self.netG_A = networks.define_G(opt.input_nc, opt.output_nc, *generator_args)
        self.netG_B = networks.define_G(opt.output_nc, opt.input_nc, *generator_args)

        if self.isTrain:
            discriminator_args = opt.ndf, opt.netD, opt.n_layers_D, opt.norm
            self.netD_A = networks.define_D(opt.output_nc, *discriminator_args)
            self.netD_B = networks.define_D(opt.input_nc, *discriminator_args)
            if opt.lambda_identity > 0.0:
                assert opt.input_nc == opt.output_nc
            self.fake_A_pool = ImagePool(opt.pool_size)
            self.fake_B_pool = ImagePool(opt.pool_size)
            self.criterionGAN = networks.GANLoss(opt.gan_mode).to(self.device)
            self.criterionCycle = torch.nn.L1Loss()
            self.criterionIdt = torch.nn.L1Loss()
            self.criterionEmbedding = networks.EmbeddingDistributionLoss()
            self.criterionEmbedding = networks.EmbeddingDistributionLoss()
            adam_args = dict(lr=opt.lr, betas=(opt.beta1, 0.999))
            self.optimizer_G = torch.optim.Adam(
                itertools.chain(self.netG_A.parameters(), self.netG_B.parameters()), **adam_args
            )
            self.optimizer_D = torch.optim.Adam(
                itertools.chain(self.netD_A.parameters(), self.netD_B.parameters()), **adam_args
            )
            self.legacy_optimizers.extend((self.optimizer_G, self.optimizer_D))

    def set_input(self, input):
        source, target = ("A", "B") if self.opt.direction == "AtoB" else ("B", "A")
        self.real_A = input[source].to(self.device)
        self.real_B = input[target].to(self.device)
        self.image_paths = input[f"{source}_paths"]

    def forward(self):
        self.fake_B = self.netG_A(self.real_A)
        self.rec_A = self.netG_B(self.fake_B)
        self.fake_A = self.netG_B(self.real_B)
        self.rec_B = self.netG_A(self.fake_A)

    @torch.no_grad()
    def translate(self, image):
        """Translate an NCHW tensor in [-1, 1] from domain A to B."""
        training = self.netG_A.training
        self.netG_A.eval()
        try:
            return self.netG_A(image.to(self.device))
        finally:
            self.netG_A.train(training)

    def backward_D_basic(self, netD, real, fake):
        pred_real = netD(real)
        loss_D_real = self.criterionGAN(pred_real, True)
        pred_fake = netD(fake.detach())
        loss_D_fake = self.criterionGAN(pred_fake, False)
        loss_D = (loss_D_real + loss_D_fake) * 0.5
        loss_D.backward()
        return loss_D

    def backward_D_A(self):
        fake_B = self.fake_B_pool.query(self.fake_B)
        self.loss_D_A = self.backward_D_basic(self.netD_A, self.real_B, fake_B)

    def backward_D_B(self):
        fake_A = self.fake_A_pool.query(self.fake_A)
        self.loss_D_B = self.backward_D_basic(self.netD_B, self.real_A, fake_A)

    def backward_G(self):
        lambda_idt = self.opt.lambda_identity
        lambda_A = self.opt.lambda_A
        lambda_B = self.opt.lambda_B
        if lambda_idt > 0:
            self.idt_A = self.netG_A(self.real_B)
            self.loss_idt_A = self.criterionIdt(self.idt_A, self.real_B) * lambda_B * lambda_idt
            self.idt_B = self.netG_B(self.real_A)
            self.loss_idt_B = self.criterionIdt(self.idt_B, self.real_A) * lambda_A * lambda_idt
        else:
            self.loss_idt_A = 0
            self.loss_idt_B = 0

        if self.lambda_embedding:
            pred_B, fake_features_B = self.netD_A(self.fake_B, return_features=True)
            pred_A, fake_features_A = self.netD_B(self.fake_A, return_features=True)
            with torch.no_grad():
                _, real_features_B = self.netD_A(self.real_B, return_features=True)
                _, real_features_A = self.netD_B(self.real_A, return_features=True)
            self.loss_embedding_A = self.criterionEmbedding(fake_features_B, real_features_B)
            self.loss_embedding_B = self.criterionEmbedding(fake_features_A, real_features_A)
        else:
            pred_B = self.netD_A(self.fake_B)
            pred_A = self.netD_B(self.fake_A)

        self.loss_G_A = self.criterionGAN(pred_B, True)
        self.loss_G_B = self.criterionGAN(pred_A, True)
        self.loss_cycle_A = self.criterionCycle(self.rec_A, self.real_A) * lambda_A
        self.loss_cycle_B = self.criterionCycle(self.rec_B, self.real_B) * lambda_B
        self.loss_G = self.loss_G_A + self.loss_G_B + self.loss_cycle_A + self.loss_cycle_B + self.loss_idt_A + self.loss_idt_B
        if self.lambda_embedding:
            self.loss_G += self.lambda_embedding * (self.loss_embedding_A + self.loss_embedding_B)
        self.loss_G.backward()

    def optimize_parameters(self):
        self.forward()
        discriminators = [self.netD_A, self.netD_B]
        self.set_requires_grad(discriminators, False)
        self.optimizer_G.zero_grad()
        self.backward_G()
        self.optimizer_G.step()
        self.set_requires_grad(discriminators, True)
        self.optimizer_D.zero_grad()
        self.backward_D_A()
        self.backward_D_B()
        self.optimizer_D.step()
        return self.get_current_losses()
