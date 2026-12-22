"""RoI labels for the PAP loss."""

import torch


def make_pap_targets(labels, num_classes, device):
    """Translate UP's 1-based COCO labels to PAP's sigmoid one-hot convention."""
    targets = torch.zeros(
        (len(labels), num_classes), device=device, dtype=torch.float32
    )
    quality = torch.zeros_like(targets)
    targets[labels < 0] = -1
    positive = labels > 0
    if positive.any():
        classes = labels[positive] - 1
        if (classes >= num_classes).any():
            raise ValueError("PAP received a class label outside the sigmoid head")
        targets[positive, classes] = 1
    return targets, quality
