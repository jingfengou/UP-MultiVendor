"""C500 PAP interpolation and allocator guard for detector training."""

import torch

from ..pap_index import pap_linear

__all__ = ["pap_linear", "trim_cache"]


def trim_cache(step, steps):
    """Release reusable blocks only after an optimizer step, never inside PAP."""
    if step == steps or torch.cuda.memory_reserved() >= 28 * (1 << 30):
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
