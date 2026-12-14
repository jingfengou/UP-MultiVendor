"""Official COCO dataset/sampler under UP data and evaluation interfaces."""

from argparse import Namespace
from itertools import islice

import torch
from torch.utils.data import (
    DataLoader,
    DistributedSampler,
    RandomSampler,
    SequentialSampler,
)

from up.data.metrics.base_evaluator import Metric
from up.utils.env.dist_helper import env
from up.utils.general.registry_factory import DATA_BUILDER_REGISTY

from ..models.detr import OfficialDetr
from ..official.data.coco import build as build_coco
from ..official.data.coco_eval import CocoEvaluator
from ..official.misc import collate_fn


class DetrDataset(torch.utils.data.Dataset):
    def __init__(self, dataset):
        self.official = dataset
        self.metrics_in_place = True

    def __len__(self):
        return len(self.official)

    def __getitem__(self, index):
        return self.official[index]

    def __getstate__(self):
        # Spawned data workers must not inherit the rank's CUDA loss or evaluator.
        state = self.__dict__.copy()
        state.pop("criterion", None)
        state.pop("evaluator", None)
        return state

    def begin_evaluation(self, model, device, amp, output_dir):
        (detector,) = (
            module for module in model.modules() if isinstance(module, OfficialDetr)
        )
        self.criterion = detector.criterion
        self.evaluator = CocoEvaluator(self.official.coco, ["bbox"])

    def update_metrics(self, output):
        self.criterion(output["detr_outputs"], output["targets"])
        self.evaluator.update(
            {
                target["image_id"].item(): prediction
                for target, prediction in zip(
                    output["targets"], output["official_predictions"]
                )
            }
        )

    def dump(self, output):
        # Older runners dispatch streaming validators through dataset.dump().
        self.update_metrics(output)
        return []

    def finish_evaluation(self):
        self.evaluator.synchronize_between_processes()

    def evaluate(self, res_file, results=None):
        self.evaluator.accumulate()
        self.evaluator.summarize()
        statistics = self.evaluator.coco_eval["bbox"].stats
        metric = Metric(
            {"bbox.AP": float(statistics[0]), "bbox.AP50": float(statistics[1])}
        )
        metric.set_cmp_key("bbox.AP")
        return metric


class DetrLoader:
    """UP loader protocol with official sampler, collation and finite epochs."""

    def __init__(self, loader, accumulate=1):
        if type(accumulate) is not int or not 1 <= accumulate <= len(loader):
            raise ValueError("Invalid DETR gradient accumulation window")
        self.accumulate = accumulate
        self.loader = loader
        self.dataset, self.batch_sampler = loader.dataset, loader.batch_sampler
        self.batch_size = loader.batch_size

    def __iter__(self):
        for samples, targets in islice(self.loader, self.get_epoch_size()):
            yield {"samples": samples, "targets": targets}

    def get_epoch_size(self):
        # Drop incomplete updates so evaluation and resume stay at step boundaries.
        return len(self.loader) // self.accumulate * self.accumulate

    def set_start_iter(self, iteration):
        if iteration % self.get_epoch_size():
            raise ValueError("Official DETR resume requires an epoch boundary")

    def set_epoch(self, epoch):
        if hasattr(self.loader.sampler, "set_epoch"):
            self.loader.sampler.set_epoch(epoch)


@DATA_BUILDER_REGISTY.register("official_detr")
class DetrDataBuilder:
    def __init__(self, config, data_source, reload_cfg=None):
        self.config = config
        self.phase = data_source.split(":")[-1]

    def build_dataloader(self):
        config = self.config
        training = self.phase == "train"
        dataset = DetrDataset(
            build_coco(
                image_set="train" if training else "val",
                args=Namespace(**config["args"]),
            )
        )
        if env.distributed:
            sampler = DistributedSampler(dataset, shuffle=training)
        else:
            sampler = RandomSampler(dataset) if training else SequentialSampler(dataset)
        loader = DataLoader(
            dataset,
            batch_size=config[self.phase]["batch_size"],
            sampler=sampler,
            drop_last=training,
            collate_fn=collate_fn,
            num_workers=config["num_workers"],
        )
        return DetrLoader(
            loader, config["train"].get("accumulate", 1) if training else 1
        )
