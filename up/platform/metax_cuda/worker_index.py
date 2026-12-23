"""Private mmap of exact per-image annotations for C500 DETR spawn workers."""

import mmap
import os
import pickle
from multiprocessing.reduction import DupFd
from tempfile import TemporaryFile

from pycocotools.coco import COCO

from up.tasks.det.plugins.detr.official.data.coco import CocoDetection


class WorkerDetection(CocoDetection):
    """Retain the native image loader, target preparation, and augmentation."""

    def __init__(self, dataset):
        vars(self).update(vars(dataset))
        self.coco = COCO()
        self._store = TemporaryFile()
        try:
            for image_id in self.ids:
                start = self._store.tell()
                target = dataset._load_target(image_id)
                pickle.dump(target, self._store, protocol=5)
                self.coco.imgs[image_id] = {
                    "file_name": dataset.coco.imgs[image_id]["file_name"],
                    "span": (start, self._store.tell()),
                }
            self._store.flush()
        except BaseException:
            self._store.close()
            raise

    def __getstate__(self):
        state = vars(self).copy()
        state["_fd"] = DupFd(state.pop("_store").fileno())
        return state

    def __setstate__(self, state):
        with os.fdopen(state.pop("_fd").detach(), "rb") as f:
            self._store = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
        vars(self).update(state)

    def _load_target(self, image_id):
        start, end = self.coco.imgs[image_id]["span"]
        return pickle.loads(memoryview(self._store)[start:end])

    def close(self):
        self._store.close()
