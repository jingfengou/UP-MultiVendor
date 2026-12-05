"""Official COCO dataset/sampler under UP data and evaluation interfaces."""

import copy
import importlib
from argparse import Namespace

import numpy as np
import torch
from torch.utils.data import (
    DataLoader,
    DistributedSampler,
    RandomSampler,
    SequentialSampler,
)

from up.data.metrics.base_evaluator import Metric
from up.utils.env.dist_helper import all_gather, env
from up.utils.general.registry_factory import DATA_BUILDER_REGISTY

from ..models.detr import OfficialDetr
from ..utils.source_helper import load_source


class DetrDataset(torch.utils.data.Dataset):
    def __init__(self, dataset):
        self.official = dataset
        self.metrics_in_place = True

    def __len__(self):
        return len(self.official)

    def __getitem__(self, index):
        return self.official[index]

    def begin_evaluation(self, model, device, amp, output_dir):
        from datasets.coco_eval import CocoEvaluator

        (detector,) = (
            module for module in model.modules() if isinstance(module, OfficialDetr)
        )
        self.gather_on_cpu = device.type == "mlu" and env.distributed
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
        if not self.gather_on_cpu:
            self.evaluator.synchronize_between_processes()
            return
        # Meta's distributed COCO collector moves pickled records to CUDA.
        # Gather the same per-image records on Gloo and keep the first copy of each ID.
        evaluator = self.evaluator
        records = all_gather(
            (evaluator.img_ids, np.concatenate(evaluator.eval_imgs["bbox"], axis=2))
        )
        ids, images = zip(*records)
        ids, first = np.unique(np.concatenate(ids), return_index=True)
        coco = evaluator.coco_eval["bbox"]
        coco.evalImgs = list(np.concatenate(images, axis=2)[..., first].flatten())
        coco.params.imgIds = list(ids)
        coco._paramsEval = copy.deepcopy(coco.params)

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

    def __init__(self, loader):
        self.loader = loader
        self.dataset, self.batch_sampler = loader.dataset, loader.batch_sampler
        self.batch_size = loader.batch_size

    def __iter__(self):
        for samples, targets in self.loader:
            yield {"samples": samples, "targets": targets}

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
        load_source(config["source"], config["package_sha256"])
        datasets = importlib.import_module("datasets")
        misc = importlib.import_module("util.misc")
        training = self.phase == "train"
        dataset = DetrDataset(
            datasets.build_dataset(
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
            collate_fn=misc.collate_fn,
            num_workers=config["num_workers"],
        )
        return DetrLoader(loader)
