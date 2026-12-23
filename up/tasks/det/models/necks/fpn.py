"""Feature pyramid following the original UP module and parameter layout."""

import torch
import torch.nn.functional as F
from torch import nn

from up.runtime import get_runtime
from up.utils.general.registry_factory import MODULE_ZOO_REGISTRY
from up.utils.model.initializer import initialize_from_cfg
from up.utils.model.normalize import build_conv_norm


@MODULE_ZOO_REGISTRY.register("FPN")
class FPN(nn.Module):
    def __init__(
        self,
        inplanes,
        outplanes=256,
        start_level=2,
        num_level=5,
        out_strides=(4, 8, 16, 32, 64),
        downsample="pool",
        upsample="nearest",
        normalize=None,
        initializer=None,
        align_corners=True,
        use_p5=False,
    ):
        super().__init__()
        if downsample not in ("pool", "conv") or num_level != len(out_strides):
            raise ValueError("Invalid FPN levels or downsampling")
        if not 0 < len(inplanes) <= num_level:
            raise ValueError("FPN needs one input per backbone level")
        self.inplanes, self.outplanes = list(inplanes), outplanes
        self.start_level, self.num_level = start_level, num_level
        self.outstrides = tuple(out_strides)
        self.downsample, self.upsample, self.use_p5 = downsample, upsample, use_p5
        self.align_corners = None if upsample == "nearest" else align_corners
        for index, channels in enumerate(inplanes):
            level = index + start_level
            self.add_module(
                f"c{level}_lateral",
                build_conv_norm(channels, outplanes, 1, normalize=normalize),
            )
            self.add_module(
                f"p{level}_conv",
                build_conv_norm(
                    outplanes, outplanes, 3, padding=1, normalize=normalize
                ),
            )
        for index in range(len(inplanes), num_level):
            channels = outplanes if use_p5 or index > len(inplanes) else inplanes[-1]
            layer = (
                nn.MaxPool2d(1, stride=2)
                if downsample == "pool"
                else nn.Conv2d(channels, outplanes, 3, stride=2, padding=1)
            )
            self.add_module(f"p{index + start_level}_{downsample}", layer)
        initialize_from_cfg(self, initializer)

    def forward(self, input):
        features = input["features"]
        project = None
        if self.training and torch.is_grad_enabled() and not features[0].is_cpu:
            project = getattr(get_runtime().native_ops, "fpn_lateral", None)
        lateral = []
        for index, feature in enumerate(features):
            layer = getattr(self, f"c{index + self.start_level}_lateral")
            lateral.append(
                layer(feature) if project is None else project(layer, feature)
            )
        outputs = []
        for index in reversed(range(len(lateral))):
            if index < len(lateral) - 1:
                lateral[index] = lateral[index] + F.interpolate(
                    lateral[index + 1],
                    size=lateral[index].shape[-2:],
                    mode=self.upsample,
                    align_corners=self.align_corners,
                )
            outputs.append(
                getattr(self, f"p{index + self.start_level}_conv")(lateral[index])
            )
        outputs.reverse()
        extra = (
            outputs[-1]
            if self.downsample == "pool" or self.use_p5
            else input["features"][-1]
        )
        for index in range(len(lateral), self.num_level):
            extra = getattr(self, f"p{index + self.start_level}_{self.downsample}")(
                extra
            )
            outputs.append(extra)
        return {"features": outputs, "strides": self.get_outstrides()}

    def get_outplanes(self):
        return self.outplanes

    def get_outstrides(self):
        return torch.tensor(self.outstrides, dtype=torch.int)
