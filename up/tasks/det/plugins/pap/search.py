"""PAP binds a sampled policy to UP's two detection losses."""

import json
from dataclasses import dataclass
from itertools import chain
from pathlib import Path

from up.search.ppo import PPOSearch
from up.utils.general.cfg_helper import merge_opts_into_cfg

from .codec import CURVES_PER_STAGE, decode_theta, encode_parameters


@dataclass(kw_only=True)
class PAPSearch(PPOSearch):
    initial_curve: list
    initial_weights: list
    reference_lr: float
    reference_batch_size: int
    candidate: dict
    epochs: int
    policies: dict
    final_epochs: int | None = None
    final_batch_size_per_gpu: int | None = None

    def initial_mean(self):
        return self.initial_curve * (2 * CURVES_PER_STAGE) + self.initial_weights

    def load_policy(self):
        data = self.policies.get(self.policy)
        if data is None:
            data = json.loads(
                Path(self.policy).expanduser().read_text(encoding="utf-8")
            )
        if "theta" in data or "policy_center_theta" in data:
            return data.get("theta", data.get("policy_center_theta"))
        return encode_parameters(data)

    @staticmethod
    def parameters(theta):
        return decode_theta(theta)

    def recipe(self, base, theta, world_size, *, candidate):
        if candidate:
            overrides = {**self.candidate, "trainer.max_epoch": self.epochs}
        else:
            # Existing launchers can still set the two final-only options.
            overrides = {}
            if self.final_epochs is not None:
                overrides["trainer.max_epoch"] = self.final_epochs
            if self.final_batch_size_per_gpu is not None:
                overrides["dataset.train.batch_sampler.kwargs.batch_size"] = (
                    self.final_batch_size_per_gpu
                )
        cfg = merge_opts_into_cfg(list(chain.from_iterable(overrides.items())), base)
        batch = cfg["dataset"]["train"]["batch_sampler"]["kwargs"]["batch_size"]
        if (
            min(
                batch,
                world_size,
                self.reference_batch_size,
                cfg["trainer"]["max_epoch"],
            )
            < 1
        ):
            raise ValueError(
                "PAP batch size, world size and epoch count must be positive"
            )
        optimizer = cfg["trainer"]["optimizer"]["kwargs"]
        if optimizer["lr"] is None:
            optimizer["lr"] = self.reference_lr * (
                batch * world_size / self.reference_batch_size
            )

        values = self.parameters(theta)
        modules = {module["name"]: module for module in cfg["net"]}
        for name, stage in (
            ("rpn_post_process", "rpn"),
            ("bbox_head_post_process", "roi"),
        ):
            head = modules[name]["kwargs"]["cfg"]
            head["reg_weight"] = values["reg_weights"][stage]
            head["pap_loss"]["kwargs"]["ctrl_points"] = values[f"{stage}_ctrl_points"]
        return cfg
