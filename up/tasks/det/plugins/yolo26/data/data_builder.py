"""Official YOLO26 data and metric components driven by UP's own loops."""

import json
import multiprocessing
import os
from contextlib import nullcontext
from copy import copy
from pathlib import Path
from types import SimpleNamespace

import torch

from up.data.metrics.base_evaluator import Metric
from up.runtime import get_runtime
from up.utils.env.dist_helper import env
from up.utils.general.registry_factory import DATA_BUILDER_REGISTY

from ..models.model import official_model
from ..utils.source_helper import load_source
from .classification import (
    ClassificationDataset,
    ClassificationValidator,
    classification_data,
)
from .loader import (
    ContiguousDistributedSampler,
    InfiniteDataLoader,
    master_first,
    seed_worker,
)


class YOLO26Dataset:
    """Keep the official dataset, transforms and per-batch metric calculation."""

    def __init__(self, dataset, task, args, data, loader, training=False):
        self.official, self.task, self.args, self.data = dataset, task, args, data
        self.loader = loader
        self.metrics_in_place = True
        self.training_split = training

    def __len__(self):
        return len(self.official)

    def bind_model(self, model):
        network = official_model(model).network
        network.names = self.data["names"]
        network.nc = self.data["nc"]
        if self.task == "classify" and not self.training_split:
            network.transforms = self.official.torch_transforms

    def begin_evaluation(self, model, device, amp, output_dir):
        self.original_dtype = None
        adapter = official_model(model)
        options = copy(self.args)
        options.half = bool(amp and device.type != "cpu")
        if self.task == "detect":
            from ultralytics.models.yolo.detect import DetectionValidator

            cls = DetectionValidator
        else:
            cls = ClassificationValidator
        # Only single-batch methods are reused. Never call Validator.__call__().
        self.validator = cls(self.loader, Path(output_dir), args=vars(options))
        self.validator.device, self.validator.data = device, self.data
        self.validator.training = True
        self.validator.init_metrics(adapter.network)
        if self.task == "detect":
            self.validator.iouv = torch.linspace(0.5, 0.95, 10, device=device)
            self.validator.niou = 10
        self.model = adapter.network
        self.original_dtype = next(self.model.parameters()).dtype
        self.loss_components = None
        self.model.half() if options.half else self.model.float()
        adapter.prepare_criterion()

    def update_metrics(self, output):
        validator = self.validator
        raw = output["official_predictions"]
        # Official train-time validation computes criterion as well as predictions.
        # Keep this per-batch work even though it does not update the optimizer.
        components = self.model.loss(output, raw)[1].detach()
        self.loss_components = (
            components.clone()
            if self.loss_components is None
            else self.loss_components + components
        )
        predictions = validator.postprocess(raw)
        validator.update_metrics(predictions, output)

    def dump(self, output):
        # Older runners dispatch streaming validators through dataset.dump().
        self.update_metrics(output)
        return []

    def finish_evaluation(self):
        # This method is called on every rank before UP evaluates on rank zero.
        self.validator.gather_stats()
        if self.loss_components is not None and env.distributed:
            torch.distributed.reduce(
                self.loss_components, dst=0, op=torch.distributed.ReduceOp.AVG
            )

    def restore_evaluation_dtype(self):
        if self.original_dtype is not None:
            self.model.to(dtype=self.original_dtype)
            self.original_dtype = None

    def evaluate(self, res_file, results=None):
        validator = self.validator
        stats = validator.get_stats()
        if self.loss_components is not None:
            components = self.loss_components.float().cpu().reshape(-1) / len(
                self.loader
            )
            for index, value in enumerate(components):
                stats["val/component_" + str(index)] = float(value)
        if self.task == "detect":
            validator.finalize_metrics()
            validator.print_results()
            if validator.args.save_json and validator.jdict:
                output = validator.save_dir / "predictions.json"
                with output.open("w", encoding="utf-8") as stream:
                    json.dump(validator.jdict, stream)
                stats = validator.eval_json(stats)
        # Official train-time Validator serializes metrics to five decimal places.
        # Its fitness, not an alternative metric, selects the best checkpoint.
        metric = Metric({key: round(float(value), 5) for key, value in stats.items()})
        metric.set_cmp_key("fitness")
        return metric


class YOLO26Loader:
    def __init__(self, loader, dataset):
        self.loader, self.dataset = loader, dataset
        self.batch_sampler = loader.batch_sampler
        self.batch_size = loader.batch_size

    def __iter__(self):
        yield from self.loader

    def get_epoch_size(self):
        return len(self.loader)

    def set_start_iter(self, iteration):
        if iteration % len(self.loader):
            raise ValueError("Official YOLO26 resume requires an epoch boundary")

    def set_epoch(self, epoch):
        if hasattr(self.loader.sampler, "set_epoch"):
            self.loader.sampler.set_epoch(epoch)

    def reset(self):
        self.loader.reset()

    def close(self):
        self.loader.close()


@DATA_BUILDER_REGISTY.register("official_yolo26")
class YOLO26DataBuilder:
    def __init__(self, config, data_source, reload_cfg=None):
        self.config, self.phase = config, data_source.split(":")[-1]

    def build_dataloader(self):
        config = self.config
        args = SimpleNamespace(**config["recipe"])
        training = self.phase == "train"
        mode = "train" if training else "val"
        batch = config[self.phase]["batch_size"]
        if args.task == "detect":
            load_source(config["source"], config["package_sha256"])
            from ultralytics.cfg import get_cfg
            from ultralytics.data.utils import check_det_dataset

            from .detection import detection_dataset

            args = get_cfg(overrides=config["recipe"])
            data = check_det_dataset(config["data"], autodownload=False)
        else:
            data = classification_data(config["data"])
        with master_first():
            if args.task == "detect":
                dataset = detection_dataset(
                    args,
                    data,
                    mode,
                    batch,
                    overlap_cache=get_runtime().overlap_yolo_cache,
                )
            else:
                dataset = ClassificationDataset(data[mode], args=args, augment=training)
        # ClassificationTrainer omits shuffle= even for train-time validation,
        # so its fixed version uses build_dataloader's default True there.
        shuffle = (args.task == "classify" or training) and not getattr(
            dataset, "rect", False
        )
        runtime = get_runtime()
        visible_devices = runtime.module.device_count()
        workers = args.workers * (2 if args.task == "detect" and not training else 1)
        workers = min((os.cpu_count() or 1) // max(visible_devices, 1), workers)
        batch = min(batch, len(dataset))
        sampler = None
        if env.distributed:
            sampler = (
                torch.utils.data.DistributedSampler(dataset, shuffle=True)
                if shuffle
                else ContiguousDistributedSampler(dataset)
            )
        generator = torch.Generator()
        generator.manual_seed(
            6148914691236517205 + (env.rank if env.distributed else -1)
        )
        stage = (
            training
            and args.task == "detect"
            and not args.cache
            and workers > 1
            and os.name == "posix"
            and multiprocessing.get_start_method() == "spawn"
        )
        with dataset.stage_workers() if stage else nullcontext():
            loader = InfiniteDataLoader(
                dataset,
                batch_size=batch,
                shuffle=shuffle and sampler is None,
                sampler=sampler,
                num_workers=workers,
                prefetch_factor=4 if workers else None,
                pin_memory=runtime.dataloader_pin_memory,
                collate_fn=getattr(dataset, "collate_fn", None),
                worker_init_fn=seed_worker,
                generator=generator,
                defer_workers=not training and args.task == "detect",
                drop_last=getattr(args, "compile", False)
                and training
                and len(dataset) % batch != 0,
            )
        wrapper = YOLO26Dataset(
            dataset, args.task, args, data, loader, training=training
        )
        return YOLO26Loader(loader, wrapper)
