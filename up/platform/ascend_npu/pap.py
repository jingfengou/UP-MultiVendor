"""PAP interpolation for normalized inputs and fixed policy curves on Ascend."""

import os

import torch

if __package__:
    from ..pap_index import pap_linear as _indexed_linear
else:  # Standalone paper reproduction bundle.
    from pap_index import pap_linear as _indexed_linear


def _where_linear(x, curve):
    """Evaluate a short piecewise-linear curve without dynamic large-tensor indexing.

    PAP curves have a small fixed number of segments. The first two x control
    points may both be zero. In that case x == 0 must use the first non-zero
    segment so its gradient matches the reference implementation.
    """
    knots, values = curve[0::2].contiguous(), curve[1::2].contiguous()
    delta = knots[1:] - knots[:-1]
    safe_delta = torch.where(delta == 0, torch.ones_like(delta), delta)
    slopes = (values[1:] - values[:-1]) / safe_delta

    result = slopes[0] * (x - knots[0]) + values[0]
    for segment in range(1, slopes.numel()):
        current = slopes[segment] * (x - knots[segment]) + values[segment]
        # Strict comparison except for repeated knots at the left endpoint.
        use = (x > knots[segment]) | ((x == 0) & (knots[segment] == 0))
        result = torch.where(use, current, result)
    return result


def pap_linear(x, curve):
    if curve.ndim != 1 or curve.numel() not in (8, 12, 16):
        raise ValueError("PAP requires 4, 6 or 8 (x, y) control points")
    mode = os.getenv("UP_ASCEND_PAP_LINEAR", "index")
    if mode == "index":
        return _indexed_linear(x, curve)
    if mode == "where":
        return _where_linear(x, curve)
    raise ValueError(f"Unknown interpolation: {mode}")
