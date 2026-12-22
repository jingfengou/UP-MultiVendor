"""The YOLO26 epoch sampler and worker lifecycle."""

import math
import random
from contextlib import contextmanager

import numpy as np
import torch
from torch.utils.data import DataLoader, Sampler

from up.utils.env.dist_helper import barrier, env


class RepeatSampler:
    def __init__(self, sampler):
        self.sampler = sampler
        self.stopped = False

    def __iter__(self):
        while not self.stopped:
            for batch in self.sampler:
                yield batch
                if self.stopped:
                    return


class InfiniteDataLoader(DataLoader):
    def __init__(self, *args, defer_workers=False, **kwargs):
        super().__init__(*args, **kwargs)
        object.__setattr__(self, "batch_sampler", RepeatSampler(self.batch_sampler))
        self.iterator = None if defer_workers else super().__iter__()

    def __len__(self):
        return len(self.batch_sampler.sampler)

    def __iter__(self):
        if self.iterator is None:
            self.reset()
        for _ in range(len(self)):
            yield next(self.iterator)

    def reset(self):
        self.close()
        self.batch_sampler.stopped = False
        self.iterator = self._get_iterator()

    def close(self):
        iterator, self.iterator = self.iterator, None
        if iterator is None or not self.num_workers:
            return
        # Stop submitting indices, then let PyTorch finish the outstanding
        # transfers before it shuts down the pinning thread and joins workers.
        self.batch_sampler.stopped = True
        for _ in iterator:
            pass


class ContiguousDistributedSampler(Sampler):
    """Keep rectangular detection batches intact when partitioning validation."""

    def __init__(self, dataset):
        batch = getattr(dataset, "batch_size", 1)
        batches, remainder = divmod(math.ceil(len(dataset) / batch), env.world_size)
        start = env.rank * batches + min(env.rank, remainder)
        end = start + batches + int(env.rank < remainder)
        self.indices = range(start * batch, min(end * batch, len(dataset)))

    def __iter__(self):
        return iter(self.indices)

    def __len__(self):
        return len(self.indices)


def seed_worker(worker_id):
    seed = torch.initial_seed() % 2**32
    np.random.seed(seed)
    random.seed(seed)


@contextmanager
def master_first():
    if env.distributed and not env.is_master():
        barrier()
    yield
    if env.distributed and env.is_master():
        barrier()
