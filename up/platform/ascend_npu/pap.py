"""PAP interpolation for normalized inputs and fixed policy curves on Ascend."""

import os

import torch


def _indexed_linear(x, curve):
    """Reference implementation retained for numerical A/B checks."""
    knots, values = curve[0::2].contiguous(), curve[1::2].contiguous()
    inner = knots[1:-1]
    segment = sum((x > knot).int() for knot in inner.unbind())
    zeros = (inner == 0).sum(dtype=torch.int32)
    index = torch.where(x == 0, zeros, segment).flatten()
    slopes = (values[1:] - values[:-1]) / (knots[1:] - knots[:-1])
    left = knots.index_select(0, index).view_as(x)
    base = values.index_select(0, index).view_as(x)
    slope = slopes.index_select(0, index).view_as(x)
    return slope * (x - left) + base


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
        # Strict comparison preserves the left derivative at interior knots.
        result = torch.where(x > knots[segment], current, result)

    # Select the first segment leaving an initial zero plateau for x == 0.
    leaves_zero = ((knots[:-1] == 0) & (knots[1:] > 0)).to(x.dtype)
    zero_value = sum(
        (slopes[i] * (x - knots[i]) + values[i]) * leaves_zero[i]
        for i in range(slopes.numel())
    )
    return torch.where(x == 0, zero_value, result)


def pap_linear(x, curve):
    if curve.ndim != 1 or curve.numel() not in (8, 12, 16):
        raise ValueError("PAP requires 4, 6 or 8 (x, y) control points")
    if os.getenv("UP_ASCEND_PAP_LINEAR", "where") == "index":
        return _indexed_linear(x, curve)
    return _where_linear(x, curve)
