"""C500 DETR batches and ResNet-50 epilogues."""

import multiprocessing
import os
import warnings

import numpy as np
import torch
from PIL import Image

from up.tasks.det.plugins.detr.official.data import transforms as T
from up.tasks.det.plugins.detr.official.misc import NestedTensor

from . import _fusion


class _DetrBatch:
    def __init__(self, transform, normalize, device):
        self.transform = transform
        # Evaluate the actual CPU transform for every possible uint8 value.
        # This preserves the rounding of ToTensor, subtraction and division.
        ramp = np.arange(256, dtype=np.uint8).reshape(16, 16, 1)
        table, _ = normalize(Image.fromarray(ramp.repeat(3, axis=2)), None)
        self.lut = table.reshape(3, 256).contiguous().to(device)

    @staticmethod
    def worker_view(dataset):
        # Avoid pickling the entire COCO graph for each spawned worker.
        if os.name != "posix" or multiprocessing.get_start_method() != "spawn":
            return None

        from .worker_index import CocoDetection, WorkerDetection

        if type(dataset) is not CocoDetection or not dataset.ids:
            return None
        try:
            return WorkerDetection(dataset)
        except OSError as exc:
            warnings.warn(
                f"COCO worker index unavailable, using the full dataset: {exc}"
            )
            return None

    def prepare(self, image):
        resized, _ = self.transform(image, None)
        return np.asarray(resized)

    @staticmethod
    def pack(images):
        sizes = [im.shape[:2] for im in images]
        rgb = np.concatenate([im.reshape(-1) for im in images])
        return torch.from_numpy(rgb), sizes

    @staticmethod
    def collate_train(items):
        # This static method runs in CPU workers. No CUDA state is serialized.
        packed = _DetrBatch.pack([np.asarray(image) for image, _ in items])
        encoded = []
        for image, target in items:
            # Same target math as official Normalize, after all augmentations.
            if "boxes" in target:
                w, h = image.size
                boxes = T.box_xyxy_to_cxcywh(target["boxes"])
                scale = torch.tensor([w, h, w, h], dtype=torch.float32)
                target = {**target, "boxes": boxes / scale}
            encoded.append(target)
        return packed, tuple(encoded)

    def unpack(self, packed):
        data, sizes = packed
        results = _fusion.detr_batch(data.to(self.lut.device), self.lut, sizes)
        return NestedTensor(*results)

    def collate(self, images):
        return self.unpack(self.pack(images))


def build_detr_batch(transform, device, *, training=False):
    # Only replace the last pixel-wise transform of the official pipeline.
    if (
        torch.get_default_dtype() != torch.float32
        or type(transform) is not T.Compose
        or len(transform.transforms) != (3 if training else 2)
        or not hasattr(_fusion, "detr_batch")
    ):
        return None
    *ops, normalize = transform.transforms
    expected = (
        [T.RandomHorizontalFlip, T.RandomSelect] if training else [T.RandomResize]
    )
    if (
        [type(op) for op in ops] == expected
        and type(normalize) is T.Compose
        and [type(op) for op in normalize.transforms] == [T.ToTensor, T.Normalize]
    ):
        return _DetrBatch(T.Compose(ops), normalize, device)
    return None
