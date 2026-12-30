"""Class-aware, batched proposal suppression for standalone C500 inference."""

import torch

from up.tasks.det.models.utils.bbox_helper import offset2bbox
from up.tasks.det.plugins.faster_rcnn.postprocess import (
    BboxPost,
    BboxPredictor,
    RPNPost,
)
from up.utils.general.global_flag import ALIGNED_FLAG


def _prefix(predictor, rois, scores, location, info, kernel):
    """Return the same strictly ordered prefix as UP, plus per-image validity."""
    batch, classes = len(info), scores.shape[1]
    per_image = len(rois) // batch
    k, limit = predictor.pre_nms_candidates, predictor.top_n
    image = torch.arange(batch, device=scores.device)[:, None]
    grouped = (rois[:, 0].long().reshape(batch, per_image) == image).all()

    values, ids = scores.reshape(batch, -1).topk(k + 1, dim=1, sorted=True)
    rows = ids[:, :k] // classes + image * per_image
    columns = ids[:, :k] % classes
    offsets = location.reshape(len(rois), classes, 4)[rows, columns]
    boxes = offset2bbox(
        rois[rows.flatten(), 1:5], offsets.reshape(-1, 4), **predictor.bbox_normalize
    )
    bounds = []
    for item in info:
        h, w = item[:2]
        dw, dh = item[6:8] if len(item) >= 8 else (0, 0)
        bounds.append([w - ALIGNED_FLAG.offset + dw, h - ALIGNED_FLAG.offset + dh] * 2)
    boxes = torch.minimum(
        boxes.view(batch, k, 4).clamp_min_(0), boxes.new_tensor(bounds)[:, None]
    )

    # Only a higher score from the same class can suppress a box. The MACA
    # kernel accepts labels directly, without building a dense [B, C, K] mask.
    labels = (columns + 1).int()
    keep = kernel(
        boxes.contiguous(),
        labels.contiguous(),
        float(predictor.nms["nms_iou_thresh"]),
        ALIGNED_FLAG.offset,
        limit + 1,
    )
    ranks = torch.arange(k, device=scores.device).expand(batch, k)
    ranked = ranks.masked_fill(~keep, k).topk(limit + 1, largest=False).values
    order = ranked[:, :limit].clamp_max(k - 1)
    # UP only sorts if it drops at least one detection. Check the first
    # excluded score as well, and let UP resolve any tie at or above the cap.
    ties = (values[:, :-1] == values[:, 1:]) & (ranks <= order[:, -1:])
    valid = (
        (ranked[:, -1] < k)
        & (values.gather(1, ranked[:, -1:]).flatten() > predictor.threshold)
        & values.isfinite().all(1)
        & ~ties.any(1)
    )
    out = torch.cat(
        (
            image.expand(batch, limit).unsqueeze(-1).to(boxes),
            boxes[image, order],
            values.gather(1, order).unsqueeze(-1),
            labels.gather(1, order).unsqueeze(-1).to(boxes),
        ),
        2,
    )
    flags = torch.cat((grouped.view(1), valid)).tolist()
    return out, flags[0], flags[1:]


class _GroupedPredictor(BboxPredictor):
    def _predict_images(
        self, rois, class_scores, location, image_info, start_index, op=None
    ):
        # The parent selects op only for supported, non-shared sigmoid heads.
        batch = len(image_info)
        if (
            op is not None
            and start_index == 0
            and rois.is_cuda
            and rois.dtype == location.dtype == torch.float32
            and 1 < batch <= 65535
            and len(rois) % batch == 0
            and self.top_n < self.pre_nms_candidates <= 4096
            and batch * self.pre_nms_candidates**2 <= 128 * 1024**2
            and class_scores.numel() // batch > self.pre_nms_candidates
        ):
            output, grouped, valid = _prefix(
                self, rois, class_scores, location, image_info, self._mask
            )
            if grouped and all(valid):
                return {"dt_bboxes": output.reshape(-1, 7)}
            if grouped and any(valid):
                # Reuse the original tie handling and larger-prefix retry only
                # for affected images, preserving class order and empty images.
                results = []
                size = len(rois) // batch
                for i, ok in enumerate(valid):
                    if ok:
                        results.append(output[i])
                        continue
                    span = slice(i * size, (i + 1) * size)
                    local = rois[span].clone()
                    local[:, 0] = 0
                    dets = super()._predict_images(
                        local,
                        class_scores[span],
                        location[span],
                        [image_info[i]],
                        0,
                        op,
                    )["dt_bboxes"]
                    if len(dets) == 1 and dets[0, 6] == 0:
                        continue
                    dets[:, 0] = i
                    results.append(dets)
                return {"dt_bboxes": torch.cat(results)}
        return super()._predict_images(
            rois, class_scores, location, image_info, start_index, op
        )


def optimize_detection(model, native_ops):
    for head in model.modules():
        if isinstance(head, RPNPost) and not head.training:
            from .proposals import aligned_proposals

            native_ops.rpn_proposals_aligned = aligned_proposals
        if not isinstance(head, BboxPost) or head.training:
            continue
        p = head.predictor
        if (
            type(p) is not BboxPredictor
            or head.cls_loss.activation_type != "sigmoid"
            or p.threshold <= 0
            or native_ops.grouped_nms is None
        ):
            continue
        grouped = _GroupedPredictor(
            p.bbox_normalize,
            p.threshold,
            p.top_n,
            p.nms,
            p.share_location,
            p.pre_nms_candidates,
        )
        grouped._mask = native_ops._grouped_mask
        head.predictor = grouped
