"""Official COCO dataset/sampler under UP data and evaluation interfaces."""

from argparse import Namespace

import torch
from torch.utils.data import (
    DataLoader,
    DistributedSampler,
    RandomSampler,
    SequentialSampler,
)

from up.data.metrics.base_evaluator import Metric
from up.runtime import get_runtime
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

    def __getstate__(self):
        state = vars(self).copy()
        view = state.pop("_worker_view", None)
        if view is not None:
            state["official"] = view
        return state

    def __len__(self):
        return len(self.official)

    def __getitem__(self, index):
        return self.official[index]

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

    def __init__(self, loader, batch_builder=None):
        self.loader = loader
        self.batch_builder = batch_builder
        self.dataset, self.batch_sampler = loader.dataset, loader.batch_sampler
        self.batch_size = loader.batch_size

    def __iter__(self):
        for samples, targets in self.loader:
            if self.batch_builder is not None:
                samples = self.batch_builder.unpack(samples)
            yield {"samples": samples, "targets": targets}

    def close(self):
        view = getattr(self.dataset, "_worker_view", None)
        if view is not None:
            self.dataset._worker_view = None
            view.close()

    def get_epoch_size(self):
        return len(self.loader)

    def set_start_iter(self, iteration):
        if iteration % len(self.loader):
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
        builder = None
        if training:
            builder = get_runtime().build_detr_batch(
                dataset.official._transforms, training=True
            )
            if builder is not None:
                dataset.official._transforms = builder.transform
        if env.distributed:
            sampler = DistributedSampler(dataset, shuffle=training)
        else:
            sampler = RandomSampler(dataset) if training else SequentialSampler(dataset)
        loader = DataLoader(
            dataset,
            batch_size=config[self.phase]["batch_size"],
            sampler=sampler,
            drop_last=training,
            collate_fn=collate_fn if builder is None else builder.collate_train,
            num_workers=config["num_workers"],
        )
        if loader.num_workers and hasattr(builder, "worker_view"):
            dataset._worker_view = builder.worker_view(dataset.official)
        return DetrLoader(loader, builder)
