"""Encode and decode the authors' 82-dimensional PAP search vector."""

import math

CURVES_PER_STAGE = 5
POINTS_PER_CURVE = 4
CURVE_DIMS_PER_STAGE = CURVES_PER_STAGE * POINTS_PER_CURVE * 2
CURVE_DIMS = CURVE_DIMS_PER_STAGE * 2
THETA_DIMS = CURVE_DIMS + 2


def default_policy_parameters():
    curve_mu = [0.2, 0.2, 0.25, 0.25, 1 / 3, 1 / 3, 0.5, 0.5]
    return curve_mu * (2 * CURVES_PER_STAGE) + [0.5, 0.5]


def _unit_vector(values, expected, name):
    values = [float(value) for value in values]
    if len(values) != expected:
        raise ValueError(f"{name} must contain {expected} values")
    if any(not 0 <= value <= 1 for value in values):
        raise ValueError(f"{name} values must be in [0, 1]")
    return values


def decode_theta(theta):
    """Map bounded sample coordinates to ten monotone six-point curves."""
    theta = _unit_vector(theta, THETA_DIMS, "PAP theta")
    curves = []
    for curve_start in range(0, CURVE_DIMS, 2 * POINTS_PER_CURVE):
        previous_x, previous_y = 0.0, 0.0
        curve = [0.0, 0.0]
        for point in range(POINTS_PER_CURVE):
            x = theta[curve_start + point * 2]
            y = theta[curve_start + point * 2 + 1]
            previous_x += x * (1.0 - previous_x)
            previous_y += y * (1.0 - previous_y)
            curve.extend((previous_x, previous_y))
        curve.extend((1.0, 1.0))
        curves.append(curve)
    scale_values = theta[CURVE_DIMS:]
    return {
        "rpn_ctrl_points": curves[:CURVES_PER_STAGE],
        "roi_ctrl_points": curves[CURVES_PER_STAGE:],
        "reg_weights": {
            "rpn": 10.0 ** (2.0 * scale_values[0] - 1.0),
            "roi": 10.0 ** (2.0 * scale_values[1] - 1.0),
        },
    }


def encode_parameters(parameters):
    """Recover the search vector from stored curves and gradient scales."""
    theta = []
    for stage in ("rpn_ctrl_points", "roi_ctrl_points"):
        curves = parameters[stage]
        if len(curves) != CURVES_PER_STAGE:
            raise ValueError(f"{stage} must contain five curves")
        for curve in curves:
            values = [float(value) for value in curve]
            if len(values) != 12:
                raise ValueError("Each PAP curve must contain six x/y points")
            if values[:2] != [0.0, 0.0] or values[-2:] != [1.0, 1.0]:
                raise ValueError("PAP curve endpoints must be (0, 0) and (1, 1)")
            previous_x, previous_y = 0.0, 0.0
            for point in range(1, 5):
                x, y = values[point * 2 : point * 2 + 2]
                if x < previous_x or y < previous_y:
                    raise ValueError("PAP curve control points must be monotone")
                theta.append(
                    0.0 if previous_x == 1.0 else (x - previous_x) / (1.0 - previous_x)
                )
                theta.append(
                    0.0 if previous_y == 1.0 else (y - previous_y) / (1.0 - previous_y)
                )
                previous_x, previous_y = x, y
    scales = parameters["reg_weights"]
    for key in ("rpn", "roi"):
        value = float(scales[key])
        if value <= 0:
            raise ValueError("PAP regression gradient scales must be positive")
        theta.append((math.log10(value) + 1.0) / 2.0)
    return _unit_vector(theta, THETA_DIMS, "PAP theta")
