"""Accept original PAP Faster R-CNN checkpoints and native UP checkpoints."""

import cv2
import numpy as np

from up.apis.inference import BaseInference
from up.tasks.det.data.datasets.det_transforms import KeepAspectRatioResize

# Only module names differ. The tensor layout and class order are unchanged.
_MODULES = {
    "backbone.conv1": "backbone.layer0.0",
    "backbone.bn1": "backbone.layer0.1",
    "rpn_head.rpn_conv": "roi_head.conv3x3",
    "rpn_head.rpn_cls": "roi_head.conv_cls",
    "rpn_head.rpn_reg": "roi_head.conv_loc",
    "roi_head.bbox_head.shared_fcs.0": "bbox_head.fc6",
    "roi_head.bbox_head.shared_fcs.1": "bbox_head.fc7",
    "roi_head.bbox_head.fc_cls": "bbox_head.fc_rcnn_cls",
    "roi_head.bbox_head.fc_reg": "bbox_head.fc_rcnn_loc",
}
for i in range(4):
    _MODULES[f"neck.lateral_convs.{i}.conv"] = f"neck.c{i + 2}_lateral"
    _MODULES[f"neck.fpn_convs.{i}.conv"] = f"neck.p{i + 2}_conv"


def detector_state(state, detector):
    if "rpn_head.rpn_conv.weight" not in state:
        return state

    mapped = {}
    for key, value in state.items():
        module, _, field = key.rpartition(".")
        name = f"{_MODULES.get(module, module)}.{field}"
        if name in mapped:
            raise ValueError(f"Duplicate PAP checkpoint key: {name}")
        mapped[name] = value

    # The original detector omits the two training-only loss buffers.
    # All detector parameters and running statistics still load strictly.
    for stage in ("rpn_post_process", "bbox_head_post_process"):
        name = f"{stage}.pap_loss.ctrl_points"
        mapped.setdefault(name, getattr(detector, stage).pap_loss.ctrl_points)
    return mapped


class _MMDetResize(KeepAspectRatioResize):
    """Original PAP resizes uint8 pixels to rounded dimensions before normalization."""

    def resize_image(self, img, scale_factor):
        h, w = img.shape[:2]
        scale_h, scale_w = scale_factor
        size = (int(w * scale_w + 0.5), int(h * scale_h + 0.5))
        return cv2.resize(img, size, interpolation=cv2.INTER_LINEAR).astype(np.float32)


class PAPInference(BaseInference):
    def vis(self, outputs):
        # Native PAP reads RGB pixels as float32 in [0, 255] for the detector.
        # Matplotlib expects float images in [0, 1] or uint8 images in [0, 255].
        super().vis(
            [
                {**out, "image": out["image"].astype(np.uint8, copy=False)}
                for out in outputs
            ]
        )

    def checkpoint_state(self):
        state = super().checkpoint_state()
        mapped = detector_state(state, self.detector)
        if mapped is not state:
            self.image_reader.to_float32 = False
            transforms = self.transformer.transforms
            for i, op in enumerate(transforms):
                if isinstance(op, KeepAspectRatioResize):
                    transforms[i] = _MMDetResize(
                        op.scales, op.max_size, separate_wh=True
                    )
        return mapped
