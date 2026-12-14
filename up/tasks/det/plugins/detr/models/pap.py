"""Parameterized AP (Tao et al., NeurIPS 2021), adapted for matched queries.

Based on fundamentalvision/Parameterized-AP-Loss (Apache-2.0). The default
curves are digitized from supplementary Fig. 1d, reordered to match paploss.py.
"""

import torch
from torch import nn

from up.runtime import get_runtime
from up.utils.general.registry_factory import LOSSES_REGISTRY

from ..official.box_ops import box_cxcywh_to_xyxy, generalized_box_iou

DEFORMABLE_CURVES = (
    (
        0,
        0,
        0.17079,
        0.09339,
        0.37356,
        0.25248,
        0.67839,
        0.34263,
        0.89477,
        0.64329,
        1,
        1,
    ),
    (
        0,
        0,
        0.23999,
        0.35551,
        0.41510,
        0.39181,
        0.58284,
        0.57233,
        0.70223,
        0.69663,
        1,
        1,
    ),
    (
        0,
        0,
        0.46315,
        0.09224,
        0.77656,
        0.28703,
        0.97071,
        0.51769,
        0.98582,
        0.65898,
        1,
        1,
    ),
    (
        0,
        0,
        0.27811,
        0.22477,
        0.63629,
        0.34952,
        0.77821,
        0.62336,
        0.85942,
        0.76758,
        1,
        1,
    ),
    (
        0,
        0,
        0.06056,
        0.10913,
        0.33143,
        0.14355,
        0.44819,
        0.61323,
        0.84127,
        0.75973,
        1,
        1,
    ),
)


def _linear(x, curve):
    if x.device.type != "cpu":
        result = get_runtime().native_ops.pap_linear(x, curve)
        if result is not None:
            return result
    knots, values = curve[0::2], curve[1::2]
    # Left segment at interior knots, including the reference gradient.
    i = torch.bucketize(x.contiguous(), knots[1:-1].contiguous())
    slopes = values.diff() / knots.diff()
    return values[i] + slopes[i] * (x - knots[i])


@LOSSES_REGISTRY.register("parameterized_ap")
class ParameterizedAP(nn.Module):
    """One local batch across all classes, with a detached rank denominator."""

    def __init__(self, ctrl_points=DEFORMABLE_CURVES, reg_weight=5.2996):
        super().__init__()
        curves = torch.as_tensor(ctrl_points, dtype=torch.float32)
        if curves.shape != (5, 12) or not (
            (curves[:, :2] == 0).all()
            and (curves[:, -2:] == 1).all()
            and (curves[:, 2:] > curves[:, :-2]).all()
        ):
            raise ValueError("Expected five strictly increasing five-segment curves")
        if not 0 < reg_weight < float("inf"):
            raise ValueError("reg_weight must be positive and finite")
        self.register_buffer("curves", curves)
        self.register_buffer("reg_weight", torch.tensor(float(reg_weight)))

    def forward(self, logits, quality, positive):
        # quality is (GIoU + 1)/2 for positives, zero for negative query/classes.
        if not quality.numel():
            return (logits.sum() + quality.sum()) * 0
        scores = logits.float().flatten()
        positive = positive.flatten()
        quality = quality.float()
        quality = quality.detach() + self.reg_weight * (quality - quality.detach())
        all_quality = torch.zeros_like(scores).scatter(0, positive, quality)
        h2, i2, i3, i1, h1 = self.curves.float()
        diff = ((scores[:, None] - scores[positive]) * 0.5 + 0.5).clamp(0, 1)
        rank = _linear(diff.detach(), h1).sum(0)
        errors = _linear(diff, h2) * (1 - _linear(all_quality, i2))[:, None]
        return (
            1 - _linear(quality, i1) + (errors * _linear(quality, i3)).sum(0) / rank
        ).mean()


class PAPCriterion(nn.Module):
    def __init__(self, matcher, loss, layers):
        super().__init__()
        self.matcher = matcher
        self.loss = LOSSES_REGISTRY.build(loss)
        self.weight_dict = {"loss_pap": 1.0}
        self.weight_dict.update({f"loss_pap_{i}": 1.0 for i in range(layers - 1)})

    def layer_loss(self, output, targets):
        matches = self.matcher(output, targets)
        logits = output["pred_logits"]
        boxes = output["pred_boxes"]
        batch, query = zip(
            *[(torch.full_like(q, b), q) for b, (q, _) in enumerate(matches)]
        )
        idx = (torch.cat(batch).to(boxes.device), torch.cat(query).to(boxes.device))
        labels = torch.cat([t["labels"][j] for t, (_, j) in zip(targets, matches)])
        truth = torch.cat([t["boxes"][j] for t, (_, j) in zip(targets, matches)])
        pred = boxes[idx].float()
        giou = generalized_box_iou(
            box_cxcywh_to_xyxy(pred), box_cxcywh_to_xyxy(truth.float())
        ).diag()
        flat = (idx[0] * logits.size(1) + idx[1]) * logits.size(2) + labels
        return self.loss(logits, (giou + 1) / 2, flat)

    def forward(self, outputs, targets):
        result = {"loss_pap": self.layer_loss(outputs, targets)}
        for i, layer in enumerate(outputs.get("aux_outputs", [])):
            result[f"loss_pap_{i}"] = self.layer_loss(layer, targets)
        return result
