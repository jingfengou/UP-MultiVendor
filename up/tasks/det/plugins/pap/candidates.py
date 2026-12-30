"""Batch ordering and warmup for one-epoch PAP candidate training."""

from bisect import bisect_left

import torch
from torch.utils.data import BatchSampler


class CandidateBatchSampler(BatchSampler):
    """Shuffle COCO in annotation order and pad each aspect group to full updates.

    Shuffle blocks independently of the number of ranks. A 16-image block on
    four ranks becomes two adjacent 8-image batches on eight ranks. Their
    concatenation gives the same images in the same order at each SGD step.
    """

    def __init__(self, sampler, batch_size, aspect_grouping, block_size=16):
        super().__init__(sampler, batch_size, drop_last=False)
        total = batch_size * sampler.num_replicas
        self.block = min(block_size, total)
        if self.block < batch_size or self.block % batch_size or total % self.block:
            raise ValueError(
                "PAP shuffle blocks must contain whole local batches and divide the global batch"
            )
        dataset = sampler.dataset
        positions = {image_id: i for i, image_id in enumerate(dataset.img_ids)}
        groups = [[] for _ in range(len(aspect_grouping) + 1)]
        for image in dataset.coco.imgs.values():
            if image["id"] in positions:
                ratio = image["width"] / image["height"]
                groups[bisect_left(aspect_grouping, ratio)].append(
                    positions[image["id"]]
                )
        self.groups = [group for group in groups if group]
        self.total = total

    def __len__(self):
        return sum((len(group) + self.total - 1) // self.total for group in self.groups)

    def __iter__(self):
        rng = torch.Generator(device="cpu").manual_seed(self.sampler.epoch)
        blocks = []
        for group in self.groups:
            order = torch.randperm(len(group), generator=rng, device="cpu").tolist()
            samples = [group[i] for i in order]
            extra = -len(samples) % self.total
            if extra:
                samples += (samples * ((extra + len(group) - 1) // len(group)))[:extra]
            blocks.extend(
                samples[i : i + self.block] for i in range(0, len(samples), self.block)
            )

        order = torch.randperm(len(blocks), generator=rng, device="cpu").tolist()
        shard, part = divmod(self.sampler.rank, self.block // self.batch_size)
        start = shard * len(self)
        offset = part * self.batch_size
        for i in order[start : start + len(self)]:
            yield blocks[i][offset : offset + self.batch_size]


class CandidateWarmup:
    """Match the search scheduler's zero-based steps before the constant phase."""

    def __init__(self, warmup_iter, init_lr, target_lr):
        self.warmup_iter = warmup_iter
        self.ratios = [a / b for a, b in zip(init_lr, target_lr, strict=True)]
        self.target = target_lr

    def get_lr(self, last_epoch, base_lrs, optimizer):
        remaining = 1.0 - last_epoch / self.warmup_iter
        return [
            lr * (1.0 - remaining * (1.0 - ratio))
            for lr, ratio in zip(self.target, self.ratios, strict=True)
        ]
