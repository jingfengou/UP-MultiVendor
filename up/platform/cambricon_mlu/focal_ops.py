"""Focal losses matching UP's original category and reduction conventions."""

import torch
from torch.nn import functional as F


def _safe_log(log_p):
    # CUDA clamps the log in forward and uses the unclipped log derivative in backward.
    floor = -87.33654475
    return torch.where(log_p < floor, (log_p - log_p.detach()) + floor, log_p)


def softmax_focal(preds, targets, weight_pos, gamma, alpha, num_classes):
    if preds.shape[-1] != num_classes:
        raise ValueError("Incorrect softmax-focal class count")
    label = targets.long()
    log_p = (
        preds.float()
        .log_softmax(dim=-1)
        .gather(1, label.clamp_min(0)[:, None])
        .squeeze(1)
    )
    alpha_t = torch.where(label == 0, 1 - alpha, alpha)
    loss = -((1 - log_p.exp()).pow(gamma) * _safe_log(log_p) * alpha_t)
    return (
        loss.masked_fill(label < 0, 0).sum() / weight_pos.detach().clamp_min(1)
    ).reshape(1)


def _negative_exclusions(packed, num_classes):
    # The packed integer table is configuration metadata, not prediction data.
    values = packed.detach().flatten().tolist()
    offset = 1
    for _ in range(values[0]):
        length = values[offset]
        category = values[offset + 1]
        if (
            length < 1
            or not 1 <= category <= num_classes
            or offset + length >= len(values)
        ):
            raise ValueError("Invalid Cross Focal negative-class map")
        yield category - 1, values[offset + 2 : offset + length + 1]
        offset += length + 1


def cross_focal(
    preds, targets, weight_pos, gamma, alpha, num_classes, gt_class_to_avoid, reduction
):
    if preds.shape[-1] != num_classes:
        raise ValueError("Incorrect cross-focal class count")
    logits = preds.float()
    classes = torch.arange(1, num_classes + 1, device=preds.device)
    positive = targets[:, None] == classes
    negative = (targets[:, None] != -1) & ~positive
    for category, labels in _negative_exclusions(gt_class_to_avoid, num_classes):
        for label in labels:
            negative[:, category] &= targets != label
    p = logits.sigmoid()
    loss_pos = -_safe_log(-F.softplus(-logits)) * (1 - p).pow(gamma) * alpha
    loss_neg = F.softplus(logits) * p.pow(gamma) * (1 - alpha)
    # The original forward always returned a one-element sum.
    loss = loss_pos.masked_fill(~positive, 0) + loss_neg.masked_fill(~negative, 0)
    return (loss.sum() / weight_pos.detach().clamp_min(1)).reshape(1)
