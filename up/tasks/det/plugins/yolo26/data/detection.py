"""Detection data fast paths for the pinned Ultralytics checkout.

Import only after load_source() has verified and selected that checkout.
"""

import hashlib
import mmap
import os
import pickle
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryFile
from time import monotonic

from ultralytics.data.dataset import DATASET_CACHE_VERSION, YOLODataset
from ultralytics.data.utils import img2label_paths, load_dataset_cache_file
from ultralytics.utils import LOGGER, colorstr


def _total_size(paths):
    size = 0
    for path in paths:
        try:
            size += os.stat(path).st_size
        except OSError:
            # Match get_hash, including background images without a label file.
            continue
    return size


def _cache_hash(paths, workers=16):
    # Same bytes and order as Ultralytics get_hash. Only the stat calls overlap.
    with ThreadPoolExecutor(max_workers=workers) as pool:
        size = sum(pool.map(_total_size, (paths[i::workers] for i in range(workers))))
    digest = hashlib.sha256(str(size).encode())
    digest.update("".join(paths).encode())
    return digest.hexdigest()


class DetectionDataset(YOLODataset):
    def __init__(self, *args, overlap_cache=False, **kwargs):
        self.overlap_cache = overlap_cache
        super().__init__(*args, **kwargs)

    def get_labels(self):
        self.label_files = img2label_paths(self.im_files)
        path = Path(self.label_files[0]).parent.with_suffix(".cache")
        start = monotonic()
        try:
            signature = None
            if self.overlap_cache and path.is_file():
                # Parallelize only filesystem metadata, never image sampling.
                with ThreadPoolExecutor(max_workers=1) as pool:
                    pending = pool.submit(
                        _cache_hash, self.label_files + self.im_files, 32
                    )
                    cache = load_dataset_cache_file(path)
                    signature = pending.result()
            else:
                cache = load_dataset_cache_file(path)
        except (FileNotFoundError, AttributeError, ModuleNotFoundError):
            return super().get_labels()
        if cache.get("version") != DATASET_CACHE_VERSION or cache.get("msgs"):
            return super().get_labels()
        labels = cache["labels"]
        if [row["im_file"] for row in labels] != self.im_files:
            return super().get_labels()
        if signature is None:
            signature = _cache_hash(self.label_files + self.im_files)
        if cache["hash"] != signature:
            return super().get_labels()
        # Preserve the upstream handling of mixed polygon/box datasets.
        segments = sum(len(row["segments"]) for row in labels)
        if segments and segments != sum(len(row["bboxes"]) for row in labels):
            return super().get_labels()
        LOGGER.info(
            f"{self.prefix}verified {len(labels)} labels from {path} "
            f"in {monotonic() - start:.2f}s"
        )
        return labels

    @contextmanager
    def stage_workers(self):
        # spawn normally pipes the entire COCO index to each child in sequence.
        # Pass a private, already-open descriptor instead. Each worker restores
        # its own copy. Leave transforms, sampler and RNG state to PyTorch.
        fields = (
            "im_files",
            "label_files",
            "npy_files",
            "labels",
            "ims",
            "im_hw0",
            "im_hw",
        )
        with TemporaryFile() as fp:
            pickle.dump({k: vars(self)[k] for k in fields}, fp, protocol=5)
            fp.flush()
            self._staged = (fp, fields)
            try:
                yield
            finally:
                del self._staged

    def __getstate__(self):
        state = vars(self).copy()
        if "_staged" in state:
            from multiprocessing.reduction import DupFd

            fp, fields = state.pop("_staged")
            for field in fields:
                del state[field]
            state["_index_fd"] = DupFd(fp.fileno())
        return state

    def __setstate__(self, state):
        if "_index_fd" in state:
            with os.fdopen(state.pop("_index_fd").detach(), "rb") as fp:
                with mmap.mmap(fp.fileno(), 0, access=mmap.ACCESS_READ) as index:
                    state.update(pickle.load(index))
        vars(self).update(state)


def detection_dataset(args, data, mode, batch, *, overlap_cache=False):
    # Match build_yolo_dataset for the single-modal detection recipe.
    training = mode == "train"
    return DetectionDataset(
        overlap_cache=overlap_cache,
        img_path=data[mode],
        imgsz=args.imgsz,
        batch_size=batch,
        augment=training,
        hyp=args,
        rect=args.rect or not training,
        cache=args.cache or None,
        single_cls=args.single_cls or False,
        stride=32,
        pad=0.0 if training else 0.5,
        prefix=colorstr(f"{mode}: "),
        task=args.task,
        classes=args.classes,
        data=data,
        fraction=args.fraction if training else 1.0,
    )
