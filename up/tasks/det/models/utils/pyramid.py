"""Convolution dispatch for the pyramid and its shared RPN head."""

import torch

from up.runtime import get_runtime


def pyramid_conv(layer, feature):
    if layer.training and torch.is_grad_enabled() and not feature.is_cpu:
        op = getattr(get_runtime().native_ops, "pyramid_conv", None)
        if op is not None:
            return op(layer, feature)
    return layer(feature)
