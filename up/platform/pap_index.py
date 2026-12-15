"""Memory-bounded interpolation for normalized inputs and fixed PAP curves."""

import torch


def pap_linear(x, curve):
    if curve.ndim != 1 or curve.numel() not in (8, 12, 16):
        raise ValueError("PAP requires 4, 6 or 8 (x, y) control points")
    knots, values = curve[0::2].contiguous(), curve[1::2].contiguous()
    inner = knots[1:-1]
    # Keep the left derivative at interior knots and skip repeated zeros at x=0.
    segment = sum((x > knot).int() for knot in inner.unbind())
    zeros = (inner == 0).sum(dtype=torch.int32)
    index = torch.where(x == 0, zeros, segment).flatten()
    slopes = (values[1:] - values[:-1]) / (knots[1:] - knots[:-1])
    left = knots.index_select(0, index).view_as(x)
    base = values.index_select(0, index).view_as(x)
    slope = slopes.index_select(0, index).view_as(x)
    return slope * (x - left) + base
