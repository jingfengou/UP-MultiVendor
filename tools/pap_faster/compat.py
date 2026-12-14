"""Compatibility for the PAP detectors on the A100 PyTorch image."""

import collections
import collections.abc
import json
import os
import random
import sys
import types
from pathlib import Path

import numpy as np

COCO = Path(os.environ["COCO_ROOT"]).resolve()
HERE = Path(__file__).resolve().parent
SRC = HERE / "src"


def prepare():
    ann = COCO / "annotations/instances_train2017.json"
    coco = json.loads(ann.read_bytes())
    ids = sorted(im["id"] for im in coco["images"])
    val = set(random.Random(42).sample(ids, 5000))
    train = set(ids) - val
    assert len(val) == 5000 and not train & val
    assert train | val == {im["id"] for im in coco["images"]}
    for key, ids in zip(("train", "val"), (train, val)):
        subset = dict(coco)
        subset["images"] = [im for im in coco["images"] if im["id"] in ids]
        subset["annotations"] = [a for a in coco["annotations"] if a["image_id"] in ids]
        dest = HERE / f"search_{key}2017.json"
        dest.with_suffix(".tmp").write_text(json.dumps(subset, separators=(",", ":")))
        dest.with_suffix(".tmp").replace(dest)
        print(key, len(ids), len(subset["annotations"]), flush=True)


def imports():
    import cv2
    import torch
    import torchvision
    from pycocotools.coco import COCO

    if not hasattr(COCO, "get_cat_ids"):
        COCO.get_cat_ids = lambda self, cat_names: self.getCatIds(catNms=cat_names)
        COCO.get_ann_ids = lambda self, img_ids: self.getAnnIds(imgIds=img_ids)
        COCO.get_img_ids = COCO.getImgIds
        COCO.load_imgs = COCO.loadImgs
        COCO.load_anns = COCO.loadAnns
    cv2.setNumThreads(0)
    torch.set_num_threads(2)
    sys.path[:0] = [str(SRC), str(SRC / "tools")]
    for name in ("Sequence", "Mapping", "Iterable", "MutableMapping"):
        setattr(collections, name, getattr(collections.abc, name))
    for name, value in (
        ("int", int),
        ("float", float),
        ("bool", np.bool_),
        ("long", np.int64),
    ):
        setattr(np, name, value)
    # Unused legacy extensions must fail on use, never return dummy tensors.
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
        sys.modules[key] = types.ModuleType(key)
    compiler = sys.modules["mmdet.ops.utils.compiling_info"]
    compiler.get_compiler_version = lambda: "torchvision"
    compiler.get_compiling_cuda_version = lambda: torch.version.cuda
    sys.modules["mmdet.ops.nms.nms_ext"].nms = lambda d, t: torchvision.ops.nms(
        d[:, :4], d[:, 4], t
    )
    # The upstream helper compares the first three characters of "0.22" to "0.5".
    version = torchvision.__version__
    try:
        torchvision.__version__ = "0.9"
        import search_util.misc  # noqa: F401
    finally:
        torchvision.__version__ = version
    import search
    from mmdet.ops.roi_align import RoIAlign

    def roi_forward(layer, features, rois):
        return torchvision.ops.roi_align(
            features,
            rois,
            layer.out_size,
            layer.spatial_scale,
            layer.sample_num,
            aligned=layer.aligned,
        )

    RoIAlign.forward = roi_forward
    return search


def config(search, mode, model="retina"):
    if model == "faster":
        file = (
            "search_configs/cfg_search_faster_rcnn.py"
            if mode == "search"
            else "configs/paploss/paploss_fasterrcnn_r50_fpn.py"
        )
    else:
        file = (
            "search_configs/cfg_search_retina.py"
            if mode == "search"
            else "configs/paploss/paploss_retinanet_r50_fpn.py"
        )
    cfg = search.Config.fromfile(str(SRC / file))
    cfg.model.pretrained = str(
        Path(os.environ["TORCH_HOME"]) / "hub/checkpoints/resnet50-0676ba61.pth"
    )
    for phase in ("train", "val"):
        data = cfg.data[phase]
        data.img_prefix = str(COCO / Path(data.img_prefix).name) + "/"
        folder = HERE if mode == "search" else COCO / "annotations"
        data.ann_file = str(folder / Path(data.ann_file).name)
    return cfg


if __name__ == "__main__":
    prepare()
