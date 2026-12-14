"""PAP RetinaNet components for UP's BaseRunner."""

import os
from pathlib import Path

import torch
import torch.distributed as dist
from torch import nn

from up.data.metrics.base_evaluator import Metric
from up.utils.env.dist_helper import env
from up.utils.general.registry_factory import (
    DATA_BUILDER_REGISTY,
    LR_SCHEDULER_REGISTY,
    MODULE_ZOO_REGISTRY,
)

from .reference import recipe


@MODULE_ZOO_REGISTRY.register("pap_resnet50")
class RetinaBackbone(nn.Module):
    def __init__(self, pretrained=None):
        super().__init__()
        cfg = recipe()
        from mmdet.models import build_backbone

        if pretrained is None:
            pretrained = Path(torch.hub.get_dir()) / "checkpoints/resnet50-0676ba61.pth"
        self.body = build_backbone(cfg.model.backbone)
        self.body.init_weights(pretrained=os.path.expandvars(pretrained))

    def forward(self, batch):
        return {"stages": self.body(batch["image"])}


@MODULE_ZOO_REGISTRY.register("pap_fpn")
class RetinaFPN(nn.Module):
    def __init__(self):
        super().__init__()
        cfg = recipe()
        from mmdet.models import build_neck

        self.fpn = build_neck(cfg.model.neck)
        self.fpn.init_weights()

    def forward(self, batch):
        return {"pyramid": self.fpn(batch["stages"])}


@MODULE_ZOO_REGISTRY.register("pap_retina_head")
class RetinaHead(nn.Module):
    def __init__(self, strategy=None, score_thr=0.05):
        super().__init__()
        cfg = recipe(search=strategy is not None)
        from mmdet.models import build_head

        cfg.test_cfg.score_thr = score_thr
        head = cfg.model.bbox_head
        if strategy is not None:
            # The published GradScale reads reg_weight, not grad_scale.
            head.update(
                ctrl_points=strategy["ctrl_points"], reg_weight=strategy["reg_weight"]
            )
        head.update(train_cfg=cfg.train_cfg, test_cfg=cfg.test_cfg)
        self.head = build_head(head)
        self.head.init_weights()
        if self.head.ctrl_points.shape != (5, 12):
            raise ValueError("PAP RetinaNet needs five curves with six XY points each")
        if env.is_master():
            print(
                "PAP reg_weight:",
                self.head.reg_weight,
                "test_cfg:",
                cfg.test_cfg,
                flush=True,
            )

    def forward(self, batch):
        features, metas = batch["pyramid"], batch["img_metas"]
        if self.training:
            out = self.head.forward_train(
                features, metas, batch["gt_bboxes"], batch["gt_labels"]
            )
            return {"model.loss": out["loss"].mean() / batch["window"]}
        from mmdet.core import bbox2result

        (boxes,) = self.head.get_bboxes(*self.head(features), metas, rescale=True)
        return {"detections": bbox2result(*boxes, self.head.num_classes)}


class RetinaLoader:
    metrics_in_place = True

    def __init__(self, loader, training, accumulate):
        self.loader, self.training, self.accumulate = loader, training, accumulate
        self.batch_size, self.batch_sampler = loader.batch_size, loader.batch_sampler
        self.dataset = self

    def get_epoch_size(self):
        return len(self.loader)

    def set_epoch(self, epoch):
        self.loader.sampler.set_epoch(epoch)

    def set_start_iter(self, iteration):
        if iteration % len(self.loader):
            raise ValueError("PAP resume requires an epoch checkpoint")

    def __iter__(self):
        for i, batch in enumerate(self.loader):
            if self.training:
                # The last accumulation window may contain just one batch.
                window = min(
                    self.accumulate, len(self.loader) - i + i % self.accumulate
                )
                yield dict(
                    image=batch["img"].data[0],
                    img_metas=batch["img_metas"].data[0],
                    gt_bboxes=batch["gt_bboxes"].data[0],
                    gt_labels=batch["gt_labels"].data[0],
                    window=window,
                )
            else:
                yield dict(
                    image=batch["img"][0], img_metas=batch["img_metas"][0].data[0]
                )

    def begin_evaluation(self, model, device, amp, output_dir):
        self.results = []

    def update_metrics(self, output):
        self.results.append(output["detections"])

    def finish_evaluation(self):
        if env.distributed:
            parts = [None] * env.world_size if env.is_master() else None
            dist.gather_object(self.results, parts, dst=0)
            self.results = []
            if env.is_master():
                self.results = [item for group in zip(*parts) for item in group][
                    : len(self.loader.dataset)
                ]

    def evaluate(self, res_file, results=None):
        if len(self.results) != len(self.loader.dataset):
            raise RuntimeError("Incomplete COCO predictions")
        if any(len(boxes) for row in self.results for boxes in row):
            scores = self.loader.dataset.evaluate(self.results)
            ap, ap50 = scores["bbox_mAP"], scores["bbox_mAP_50"]
        else:
            ap = ap50 = 0.0
        self.results = []
        metric = Metric({"bbox.AP": float(ap), "bbox.AP50": float(ap50)})
        metric.set_cmp_key("bbox.AP")
        return metric


@DATA_BUILDER_REGISTY.register("pap_retina_coco")
class RetinaData:
    def __init__(self, config, data_source, reload_cfg=None):
        self.config = config
        self.training = data_source.split(":")[-1] == "train"

    def build_dataloader(self):
        config, training = self.config, self.training
        cfg = recipe(config["search"])
        from mmdet.datasets import build_dataloader, build_dataset

        data = cfg.data.train if training else cfg.data.val
        root = Path(os.path.expandvars(config["coco_path"]))
        data.ann_file = str(
            root
            / "annotations"
            / f"instances_{'train' if training else 'val'}2017.json"
        )
        data.img_prefix = str(root / ("train2017" if training else "val2017")) + "/"
        dataset = build_dataset(data, dict(test_mode=not training))
        workers = config["num_workers"]
        loader = build_dataloader(
            dataset,
            config["train" if training else "test"]["batch_size"],
            workers,
            dist=True,
            shuffle=training,
            seed=config["seed"] if training else None,
            **({"multiprocessing_context": "fork"} if workers else {}),
        )
        return RetinaLoader(
            loader, training, config["train"]["accumulate"] if training else 1
        )


@LR_SCHEDULER_REGISTY.register("pap_retina")
class RetinaSchedule:
    """SGD schedule in optimizer updates; the runner counts microbatches."""

    def __init__(self, config, optimizer, data_size, lr_scale):
        self.optimizer = optimizer
        self.size = data_size
        self.steps = 64 // lr_scale
        if not self.steps or self.steps * lr_scale != 64:
            raise ValueError("PAP requires a global batch of 64")
        self.base = [g["lr"] for g in optimizer.param_groups]
        self.milestones = config["kwargs"]["milestones"]
        self.search = config["kwargs"]["search"]
        self.last_epoch = 0

    def build_scheduler(self):
        return self

    def before_batch(self, iteration):
        epoch, offset = divmod(iteration, self.size)
        self.accumulate = min(self.steps, self.size - offset + offset % self.steps)
        update = (
            epoch * ((self.size + self.steps - 1) // self.steps) + offset // self.steps
        )
        # The authors' search helper keeps the last warmup value; their
        # formal MMCV training schedule restores the full base LR at 500.
        factor = 0.001 + 0.999 * min(update, 499 if self.search else 500) / 500
        factor *= 0.1 ** sum(epoch >= m for m in self.milestones)
        for group, base in zip(self.optimizer.param_groups, self.base):
            group["lr"] = base * factor

    def get_lr(self):
        return [group["lr"] for group in self.optimizer.param_groups]

    def step(self):
        self.last_epoch += 1

    def state_dict(self):
        return {"last_epoch": self.last_epoch}

    def load_state_dict(self, state):
        self.last_epoch = state["last_epoch"]
