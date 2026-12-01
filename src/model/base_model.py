import os
from abc import ABC, abstractmethod
from collections import OrderedDict
from pathlib import Path

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel

from . import networks


class BaseModel(ABC):
    def __init__(self, opt):
        self.opt = opt
        self.isTrain = opt.isTrain
        self.save_dir = Path(opt.checkpoints_dir) / opt.name
        self.device = opt.device
        if opt.preprocess != "scale_width":
            torch.backends.cudnn.benchmark = True
        self.loss_names = []
        self.model_names = []
        self.visual_names = []
        self.optimizers = []
        self.image_paths = []
        self.metric = 0

    @staticmethod
    def modify_commandline_options(parser, is_train):
        return parser

    @abstractmethod
    def set_input(self, input):
        pass

    @abstractmethod
    def forward(self):
        pass

    @abstractmethod
    def optimize_parameters(self):
        pass

    def _named_networks(self):
        for name in self.model_names:
            if isinstance(name, str):
                yield name, getattr(self, f"net{name}")

    def setup(self, opt):
        for name, net in self._named_networks():
            net = networks.init_net(net, opt.init_type, opt.init_gain)
            if not self.isTrain or opt.continue_train:
                suffix = f"iter_{opt.load_iter}" if opt.load_iter > 0 else opt.epoch
                self._load_network(name, net, suffix)

            net.to(self.device)
            if dist.is_initialized():
                if self.opt.norm == "syncbatch":
                    raise ValueError(
                        f"For distributed training, opt.norm must be 'syncbatch' or 'inst', "
                        f"but got '{self.opt.norm}'. Please set --norm syncbatch for multi-GPU training."
                    )
                net = DistributedDataParallel(net, device_ids=[self.device.index])
                dist.barrier()

            setattr(self, f"net{name}", net)

        self.print_networks(opt.verbose)
        if self.isTrain:
            self.schedulers = [networks.get_scheduler(optimizer, opt) for optimizer in self.optimizers]

    def _set_training_mode(self, training):
        for _, net in self._named_networks():
            net.train(training)

    def eval(self):
        self._set_training_mode(False)

    def train(self):
        self._set_training_mode(True)

    @torch.no_grad()
    def test(self):
        self.forward()
        self.compute_visuals()

    def compute_visuals(self):
        pass

    def get_image_paths(self):
        return self.image_paths

    def update_learning_rate(self):
        params = self.optimizers[0].param_groups[0]
        old_lr = params["lr"]
        for scheduler in self.schedulers:
            if self.opt.lr_policy == "plateau":
                scheduler.step(self.metric)
            else:
                scheduler.step()
        print(f"learning rate {old_lr:.7f} -> {params['lr']:.7f}")

    def get_current_visuals(self):
        return OrderedDict(
            (name, getattr(self, name)) for name in self.visual_names if isinstance(name, str)
        )

    def get_current_losses(self):
        losses = OrderedDict()
        for name in self.loss_names:
            if isinstance(name, str):
                loss = getattr(self, f"loss_{name}")
                losses[name] = float(loss.detach() if torch.is_tensor(loss) else loss)
        return losses

    def _checkpoint_path(self, epoch, name):
        return self.save_dir / f"{epoch}_net_{name}.pth"

    def save_networks(self, epoch):
        if dist.is_initialized() and dist.get_rank() != 0:
            return

        for name, net in self._named_networks():
            net = getattr(net, "module", net)
            net = getattr(net, "_orig_mod", net)
            torch.save(net.state_dict(), self._checkpoint_path(epoch, name))

    def _load_network(self, name, net, epoch):
        if isinstance(net, DistributedDataParallel):
            net = net.module
        path = self._checkpoint_path(epoch, name)
        print(f"loading the model from {path}")
        state_dict = torch.load(path, map_location=str(self.device), weights_only=True)
        if hasattr(state_dict, "_metadata"):
            del state_dict._metadata

        # Older InstanceNorm checkpoints can contain unused statistics.
        for key in list(state_dict):
            module_path, _, buffer = key.rpartition(".")
            if buffer not in {"running_mean", "running_var", "num_batches_tracked"}:
                continue
            module = net.get_submodule(module_path)
            if module.__class__.__name__.startswith("InstanceNorm"):
                if buffer == "num_batches_tracked" or getattr(module, buffer) is None:
                    del state_dict[key]
        net.load_state_dict(state_dict)

    def load_networks(self, epoch):
        for name, net in self._named_networks():
            self._load_network(name, net, epoch)
        if dist.is_initialized():
            dist.barrier()

    def print_networks(self, verbose):
        print("---------- Networks initialized -------------")
        for name, net in self._named_networks():
            num_params = sum(param.numel() for param in net.parameters())
            if verbose:
                print(net)
            print(f"[Network {name}] Total number of parameters : {num_params / 1e6:.3f} M")
        print("-----------------------------------------------")

    def set_requires_grad(self, nets, requires_grad=False):
        if not isinstance(nets, list):
            nets = [nets]
        for net in nets:
            if net is not None:
                net.requires_grad_(requires_grad)

    def init_networks(self, init_type="normal", init_gain=0.02):
        device = (
            torch.device("cuda", int(os.environ.get("LOCAL_RANK", 0)))
            if torch.cuda.is_available()
            else torch.device("cpu")
        )
        for name, net in self._named_networks():
            net.to(device)
            print(f"Initialized network {name} with device {device}")
            networks.init_weights(net, init_type, init_gain)
