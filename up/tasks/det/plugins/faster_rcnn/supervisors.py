"""RoI targets, sampling and normalization through UP public registries."""

import torch

from up.runtime import get_runtime
from up.tasks.det.models.utils.bbox_helper import (
    clip_bbox,
    encode_box_targets,
    filter_by_size,
    normalize_offset,
)
from up.tasks.det.models.utils.box_sampler import KeepAllRoiSampler, build_roi_sampler
from up.tasks.det.models.utils.matcher import MaxIoUMatcher, build_matcher
from up.tasks.det.models.utils.mmdet_matcher import MMDetMaxIoUMatcher
from up.utils.general.registry_factory import BBOX_SUPERVISOR_REGISTRY


@BBOX_SUPERVISOR_REGISTRY.register("faster")
class BboxSupervisor:
    def __init__(self, bbox_normalize, matcher, sampler, add_gt_as_proposals=True):
        if not isinstance(add_gt_as_proposals, bool):
            raise TypeError("add_gt_as_proposals must be a bool")
        self.add_gt_as_proposals = add_gt_as_proposals
        self.normalize = bbox_normalize
        self.matcher = build_matcher(matcher)
        self.sampler = build_roi_sampler(sampler)

    @torch.no_grad()
    def get_targets(self, input):
        proposals = input["dt_bboxes"]
        if (
            type(self.matcher) in (MaxIoUMatcher, MMDetMaxIoUMatcher)
            and type(self.sampler) is KeepAllRoiSampler
            and proposals.device.type != "cpu"
        ):
            assign = getattr(get_runtime().native_ops, "roi_targets", None)
            if assign is not None:
                targets = assign(
                    proposals,
                    input,
                    self.matcher,
                    self.normalize,
                    add_gt_as_proposals=self.add_gt_as_proposals,
                )
                if targets is not None:
                    return targets
        chunks, labels, targets, weights, record = [], [], [], [], []
        positives, matched_gt, destinations = [], [], []
        ignores = input.get("gt_ignores", [None] * len(input["gt_bboxes"]))
        if ignores is None:
            ignores = [None] * len(input["gt_bboxes"])
        for image, gt in enumerate(input["gt_bboxes"]):
            boxes = proposals[proposals[:, 0] == image, 1:5]
            gt, _ = filter_by_size(gt, 1)
            if self.add_gt_as_proposals:
                boxes = torch.cat((boxes, gt[:, :4]))
            boxes = clip_bbox(boxes.float(), input["image_info"][image])
            if boxes.shape[0] == 0:
                record.append(None)
                continue
            matched, overlap = self.matcher.match(
                boxes, gt, ignores[image], return_max_overlaps=True
            )
            positive, negative = self.sampler.sample(matched, overlaps=overlap)
            chosen = torch.cat((positive, negative))
            target = boxes.new_zeros((len(chosen), 4))
            label = chosen.new_zeros(len(chosen))
            weight = target.clone()
            gt_indices = matched[positive]
            pos_boxes = boxes[positive]
            if positive.numel():
                selected_gt = gt[gt_indices]
                label[: len(positive)] = selected_gt[:, 4].long()
                positives.append(pos_boxes)
                matched_gt.append(selected_gt[:, :4])
                destinations.append(target[: len(positive)])
                weight[: len(positive)] = 1
            chunks.append(
                torch.cat((boxes.new_full((len(chosen), 1), image), boxes[chosen]), 1)
            )
            labels.append(label)
            targets.append(target)
            weights.append(weight)
            record.append((positive, gt_indices, pos_boxes, label[: len(positive)]))
        if positives:
            offsets = normalize_offset(
                encode_box_targets(positives, matched_gt),
                self.normalize["means"],
                self.normalize["stds"],
            )
            for dest, part in zip(
                destinations, offsets.split([len(d) for d in destinations])
            ):
                dest.copy_(part)
        if not chunks:
            return (
                record,
                proposals.new_empty((0, 5)),
                proposals.new_empty((0,), dtype=torch.long),
                proposals.new_empty((0, 4)),
                proposals.new_empty((0, 4)),
            )
        return (
            record,
            torch.cat(chunks),
            torch.cat(labels),
            torch.cat(targets),
            torch.cat(weights),
        )


def build_bbox_supervisor(config):
    return BBOX_SUPERVISOR_REGISTRY.build(config)
