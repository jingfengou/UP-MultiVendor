"""Lazy bridge to fundamentalvision/Parameterized-AP-Loss (e0ab2ff)."""

import collections
import collections.abc
import os
import sys
import types
from functools import lru_cache
from pathlib import Path


@lru_cache(maxsize=1)
def source():
    import cv2
    import numpy as np
    import torchvision
    from pycocotools.coco import COCO

    root = Path(os.environ["PAP_SOURCE"]).resolve(strict=True)
    if not (root / "search_configs/cfg_search_retina.py").is_file():
        raise ValueError(f"Expected Parameterized-AP-Loss at {root}")
    sys.path.insert(0, str(root))
    cv2.setNumThreads(0)
    # The authors relied on an older Python, NumPy and COCO API fork.
    for name in ("Sequence", "Mapping", "Iterable", "MutableMapping"):
        setattr(collections, name, getattr(collections.abc, name))
    for name, value in (
        ("int", int),
        ("float", float),
        ("bool", np.bool_),
        ("long", np.int64),
    ):
        if name not in vars(np):
            setattr(np, name, value)
    if not hasattr(COCO, "get_cat_ids"):
        COCO.get_cat_ids = lambda self, cat_names: self.getCatIds(catNms=cat_names)
        COCO.get_ann_ids = lambda self, img_ids: self.getAnnIds(imgIds=img_ids)
        COCO.get_img_ids = COCO.getImgIds
        COCO.load_imgs = COCO.loadImgs
        COCO.load_anns = COCO.loadAnns
    if os.environ.get("PAP_TV_NMS") == "1":
        # This fork eagerly imports extensions for other detectors. Only NMS
        # is executed by PAP RetinaNet. Unavailable operators fail on use.
        for ext in (
            "carafe.carafe_ext",
            "carafe.carafe_naive_ext",
            "corner_pool.corner_pool_ext",
            "dcn.deform_conv_ext",
            "dcn.deform_pool_ext",
            "masked_conv.masked_conv2d_ext",
            "roi_align.roi_align_ext",
            "roi_pool.roi_pool_ext",
            "sigmoid_focal_loss.sigmoid_focal_loss_ext",
            "nms.nms_ext",
            "utils.compiling_info",
        ):
            key = "mmdet.ops." + ext
            sys.modules.setdefault(key, types.ModuleType(key))
        compiler = sys.modules["mmdet.ops.utils.compiling_info"]
        compiler.get_compiler_version = lambda: "torchvision"
        compiler.get_compiling_cuda_version = lambda: torchvision.version.cuda
        sys.modules["mmdet.ops.nms.nms_ext"].nms = lambda d, t: torchvision.ops.nms(
            d[:, :4], d[:, 4], t
        )
    import mmdet

    if Path(mmdet.__file__).resolve().parent != root / "mmdet":
        raise RuntimeError(f"Wrong MMDetection package: {mmdet.__file__}")
    return root


def recipe(search=False):
    root = source()
    from mmcv import Config

    path = (
        "search_configs/cfg_search_retina.py"
        if search
        else "configs/paploss/paploss_retinanet_r50_fpn.py"
    )
    return Config.fromfile(str(root / path))
