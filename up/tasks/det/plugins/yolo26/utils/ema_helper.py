"""Official YOLO26 EMA exposed through UP's existing EMA registry."""

import math
from copy import deepcopy

import torch

from up.runtime import get_runtime
from up.utils.general.registry_factory import EMA_REGISTRY

from ..models.model import official_model


class ModelEMA:
    def __init__(self, model):
        self.ema = deepcopy(model).eval()
        self.ema.requires_grad_(False)
        self.updates = 0

    @torch.no_grad()
    def update(self, model, kernels=None):
        self.updates += 1
        decay = 0.9999 * (1 - math.exp(-self.updates / 2000))
        source = model.state_dict()
        state = self.ema.state_dict()
        if kernels is not None:
            names = [name for name, value in state.items() if value.is_floating_point()]
            if kernels.try_ema(
                [state[k] for k in names], [source[k] for k in names], decay
            ):
                return
        for name, value in state.items():
            if value.dtype.is_floating_point:
                value *= decay
                value += (1 - decay) * source[name].detach()

    def update_attr(self, model, include):
        for name in include:
            if hasattr(model, name):
                setattr(self.ema, name, getattr(model, name))


@EMA_REGISTRY.register("official_yolo26")
class YOLO26EMA:
    def __init__(self, model):
        # Keep the same UP model/weight keys around the official EMA network.
        self.model = deepcopy(
            model.module if hasattr(model, "module") else model
        ).eval()
        self.official = ModelEMA(official_model(model).network)
        official_model(self.model).network = self.official.ema

    def step(self, model, curr_step=None):
        self.official.update(official_model(model).network, get_runtime().yolo_kernels)

    def state_dict(self):
        return {
            "ema_state_dict": self.model.state_dict(),
            "updates": self.official.updates,
        }

    def load_state_dict(self, state):
        self.model.load_state_dict(state["ema_state_dict"])
        self.official.updates = state["updates"]
