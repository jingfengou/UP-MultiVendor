"""Read the next ImageNet sample while the worker augments this one."""

from collections import deque
from concurrent.futures import ThreadPoolExecutor
from functools import partial

from up.data.image_reader import FileSystemPILReader
from up.tasks.cls.data.cls_dataloader import ClassDataLoader
from up.tasks.cls.data.cls_dataset import ClsDataset


def _read_batch(dataset, indices):
    # Only deterministic PIL reads run on the I/O thread. Crop, jitter, PCA
    # lighting and flip consume the original worker's RNG in sampler order.
    pending = deque()
    result = []
    with ThreadPoolExecutor(max_workers=1) as reader:
        for index in indices:
            pending.append(reader.submit(dataset.get_input, index))
            if len(pending) == 3:
                result.append(dataset.transformer(pending.popleft().result()))
        for sample in pending:
            result.append(dataset.transformer(sample.result()))
    return result


def overlap_reads(loader):
    if type(loader) is not ClassDataLoader or not loader.num_workers:
        return
    dataset = loader.dataset
    if (
        type(dataset) is ClsDataset
        and dataset.image_type == "pil"
        and dataset.transformer is not None
        and type(dataset.image_reader) is FileSystemPILReader
        and not hasattr(dataset, "__getitems__")
        and "get_input" not in vars(dataset)
        and "_load_meta" not in vars(dataset)
        and "fs_read" not in vars(dataset.image_reader)
    ):
        dataset.__getitems__ = partial(_read_batch, dataset)
