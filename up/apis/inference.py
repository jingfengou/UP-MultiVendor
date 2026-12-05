import os

import cv2
import numpy as np
import torch
from easydict import EasyDict
from PIL import Image, ImageDraw
from torch.nn.modules.utils import _pair

from up.data.data_utils import get_image_size
from up.data.datasets.transforms import build_transformer
from up.runtime import setup_runtime
from up.utils.general.cfg_helper import merge_opts_into_cfg, validate_model_coordinates
from up.utils.general.global_flag import ALIGNED_FLAG
from up.utils.general.log_helper import default_logger as logger
from up.utils.general.registry_factory import (
    BATCHING_REGISTRY,
    IMAGE_READER_REGISTRY,
    INFERENCER_REGISTRY,
    MODEL_HELPER_REGISTRY,
    SAVER_REGISTRY,
    VISUALIZER_REGISTRY,
)
from up.utils.general.user_analysis_helper import get_task_from_cfg
from up.utils.general.yaml_loader import load_yaml

__all__ = ["BaseInference", "predict"]


def build_inferencer(cfg):
    spec = cfg.get("runtime", {}).get("inferencer", {})
    options = dict(spec.get("kwargs", {}))
    visualizer = options.setdefault("visualizer", {})
    visualizer.setdefault("type", "plt")
    visualizer.setdefault("kwargs", {})
    return INFERENCER_REGISTRY.get(spec.get("type", "base"))(cfg, **options)


def predict(config, checkpoint, image, *, platform=None):
    """Load a UP checkpoint and return the configured model's single-image output."""
    cfg = load_yaml(config, for_inference=True)
    if platform is not None:
        cfg.setdefault("runtime", {})["platform"] = platform
    cfg["args"] = {"ckpt": os.fspath(checkpoint)}
    setup_runtime(cfg, purpose="inference").set_device(0)
    return build_inferencer(cfg).predict_image(os.fspath(image))


@INFERENCER_REGISTRY.register("base")
class BaseInference(object):
    def __init__(self, config, visualizer=None, work_dir="./"):
        self.args = config.get("args", {})
        opts = self.args.get("opts", [])
        config = merge_opts_into_cfg(opts, config)
        self.config = config
        validate_model_coordinates(config)
        self.runtime = setup_runtime(config, purpose="inference")
        ALIGNED_FLAG.aligned = config.get("runtime", {}).get("aligned", False)
        ALIGNED_FLAG.offset = 0 if ALIGNED_FLAG.aligned else 1
        self.runtime.configure_dnn(config.get("runtime", {}).get("dnn"))
        self.vis_cfg = visualizer or {"type": "plt"}
        self.vis_type = self.vis_cfg["type"]
        self.class_names = self.vis_cfg.get("class_names")
        self.visualizer = None
        self.work_dir = work_dir
        self.vis_dir = self.args.get("vis_dir", "vis_dir")
        self.ckpt = self.args["ckpt"]
        self.image_path = self.args.get("image_path")
        self.task_type = get_task_from_cfg(config)
        self.num_classes = config.get("num_classes")

        self.build_data()
        self.build_model()
        self.build_saver()
        self.resume()

    def tensor2numpy(self, x):
        if x is None:
            return x
        if torch.is_tensor(x):
            return x.cpu().numpy()
        if isinstance(x, list):
            x = [_.cpu().numpy() if torch.is_tensor(_) else _ for _ in x]
        return x

    def resume(self):
        checkpoint = self.saver.load_checkpoint(self.ckpt)
        ema = checkpoint.get("ema") or {}
        state_dict = (
            ema["ema_state_dict"]
            if ema
            else checkpoint.get("model", checkpoint.get("state_dict", {}))
        )
        # Transfer learning may load part of a model. Published inference must not.
        self.detector.load_state_dict(state_dict.copy(), strict=True)

    def build_saver(self):
        if "saver" not in self.config:
            # The standard checkpoint reader also works without a training directory.
            self.saver = SAVER_REGISTRY.get("base")
            return
        cfg_saver = self.config["saver"]
        _cfg_saver = cfg_saver
        if "kwargs" not in cfg_saver:
            _cfg_saver = {"type": "base", "kwargs": {}}
            _cfg_saver["kwargs"]["save_cfg"] = cfg_saver
            _cfg_saver["kwargs"]["work_dir"] = self.work_dir
        self.saver = SAVER_REGISTRY.build(_cfg_saver)

    def build_model(self):
        model_helper_cfg = self.config["runtime"].get("model_helper", {})
        model_helper_cfg["type"] = model_helper_cfg.get("type", "base")
        model_helper_cfg["kwargs"] = model_helper_cfg.get(
            "kwargs", {"cfg": self.config["net"]}
        )
        self.detector = (
            MODEL_HELPER_REGISTRY.build(model_helper_cfg).to(self.runtime.device).eval()
        )

    def build_data(self):
        data_cfg = self.config["dataset"]
        assert "test" in data_cfg, "Test dataset config must need !"
        dataset_cfg = data_cfg["test"]["dataset"]["kwargs"]
        self.color_mode = dataset_cfg["image_reader"]["kwargs"]["color_mode"]
        self.image_reader = IMAGE_READER_REGISTRY.build(dataset_cfg["image_reader"])

        self.transformer = build_transformer(dataset_cfg["transformer"])
        loader = data_cfg.get("dataloader", {})
        if "kwargs" not in loader:
            loader = data_cfg["test"]["dataloader"]
        options = loader["kwargs"]
        self.batch_pad = BATCHING_REGISTRY.get(options.get("pad_type", "batch_pad"))(
            options.get("alignment", 1), options.get("pad_value", 0)
        )

    def iterate_image(self, image_dir):
        EXTS = ["jpg", "jpeg", "png", "svg", "bmp"]

        for root, subdirs, subfiles in os.walk(image_dir):
            subdirs.sort()
            for filename in sorted(subfiles):
                ext = filename.rsplit(".", 1)[-1].lower()
                filepath = os.path.join(root, filename)
                if ext in EXTS:
                    yield filepath

    def map_back(self, output):
        """Map predictions to original image
        Args:
           - output: dict
        Returns:
           - output_list: list of dict,
        """
        origin_images = output["origin_image"]
        image_info = output["image_info"]
        bboxes = self.tensor2numpy(output["dt_bboxes"])
        batch_size = len(image_info)

        output_list = []
        for b_ix in range(batch_size):
            img_info = image_info[b_ix]
            scale_h, scale_w = _pair(img_info[2])
            keep_ix = np.where(bboxes[:, 0] == b_ix)[0]

            # resize bbox
            img_bboxes = bboxes[keep_ix]
            img_bboxes[:, 1] /= scale_w
            img_bboxes[:, 2] /= scale_h
            img_bboxes[:, 3] /= scale_w
            img_bboxes[:, 4] /= scale_h
            img_bboxes = img_bboxes[:, 1:]

            img_output = {
                "image": origin_images[b_ix],
                "image_info": img_info,
                "dt_bboxes": img_bboxes,
            }
            output_list.append(img_output)

        return output_list

    def fetch_single(self, filename):
        if isinstance(filename, str):
            img = self.image_reader.read(filename)
            data = EasyDict(
                {
                    "filename": filename,
                    "origin_image": img,
                    "image": img,
                    "flipped": False,
                }
            )
        else:
            origin_img = img = filename
            data = EasyDict(
                {
                    "filename": "temp.jpg",
                    "origin_image": origin_img,
                    "image": img,
                    "flipped": False,
                }
            )

        if self.task_type == "seg":
            data["gt_semantic_seg"] = img
        data = self.transformer(data)
        scale_factor = data.get("scale_factor", 1)

        image_h, image_w = get_image_size(img)
        new_image_h, new_image_w = get_image_size(data.image)
        pad_w, pad_h = data.get("dw", 0), data.get("dh", 0)
        data.image_info = [
            new_image_h,
            new_image_w,
            scale_factor,
            image_h,
            image_w,
            data.flipped,
            pad_w,
            pad_h,
            filename,
        ]
        data.image = data.image.to(self.runtime.device)
        return data

    def fetch(self, filename_list):
        batch = [self.fetch_single(filename) for filename in filename_list]

        batch_keys = list(batch[0].keys())

        def batch_value(key, default=None):
            return [_.get(key, default) for _ in batch]

        data = EasyDict({k: batch_value(k) for k in batch_keys})
        data = self.batch_pad(data)

        return data

    @torch.no_grad()
    def predict_image(self, filename):
        """Return one image's task output without rendering or computing metrics."""
        output = self.detector(self.fetch([os.fspath(filename)]))
        return self.map_back(output) if self.task_type == "det" else output

    def predict(self):
        """Render predictions for the file or directory selected by the CLI."""
        if not self.image_path or not os.path.exists(self.image_path):
            raise ValueError(f"Invalid image path: {self.image_path}")
        os.makedirs(self.vis_dir, exist_ok=True)
        if self.task_type == "det" and self.visualizer is None:
            options = {**self.vis_cfg.get("kwargs", {}), "vis_dir": self.vis_dir}
            self.visualizer = VISUALIZER_REGISTRY.build(
                {**self.vis_cfg, "kwargs": options}
            )
        if os.path.isdir(self.image_path):
            list_imgs = self.iterate_image(self.image_path)
        else:
            list_imgs = [self.image_path]
        for img_idx, filename in enumerate(list_imgs):
            logger.info("predicting {}:{}".format(img_idx, filename))
            output = self.predict_image(filename)
            if self.task_type == "det":
                self.vis(output)
            elif self.task_type == "cls":
                self.vis_cls(output)
            elif self.task_type == "seg":
                self.vis_seg(output)
            else:
                raise ValueError(f"Unsupported inference task: {self.task_type}")

    def vis(self, outputs):
        for img_idx, output in enumerate(outputs):
            img = output["image"]
            if self.color_mode != "RGB":
                cvt_color_vis = getattr(cv2, "COLOR_{}2RGB".format(self.color_mode))
                img = cv2.cvtColor(img, cvt_color_vis)
            boxes = output["dt_bboxes"]
            filename = os.path.basename(output["image_info"][-1])
            if self.vis_type == "plt":
                filename = filename.rsplit(".", 1)[0]
            logger.info("visualizing {}".format(filename))

            classes = boxes[:, -1].astype(np.int32)
            boxes = boxes[:, :-1]
            self.visualizer.vis(img, boxes, classes, filename)

    def vis_cls(self, outputs):
        origin_images = outputs["origin_image"]
        image_info = outputs["image_info"]
        batch_size = len(image_info)
        preds = self.tensor2numpy(outputs["preds"])
        for b_ix in range(batch_size):
            img = origin_images[b_ix]
            pred = str(preds[b_ix])
            filename = os.path.basename(image_info[b_ix][-1])
            draw = ImageDraw.Draw(img)
            draw.text((100, 100), pred, (255, 255, 255))
            logger.info("visualizing {}".format(filename))
            output_name = os.path.basename(filename)
            output_name = os.path.join(self.vis_dir, "{}".format(output_name))
            img.save(output_name)

    def vis_seg(self, outputs):
        image_info = outputs["image_info"]
        batch_size = len(image_info)
        blob_preds = outputs["blob_pred"]
        for b_ix in range(batch_size):
            filename = os.path.basename(image_info[b_ix][-1])
            preds = blob_preds[b_ix]
            pred = preds.reshape(1, preds.shape[0], preds.shape[1], preds.shape[2])
            pred = pred.max(1)[1]
            pred = self.tensor2numpy(pred)[0]
            pred = pred * 255 / self.num_classes
            pred = cv2.applyColorMap(cv2.convertScaleAbs(pred), cv2.COLORMAP_JET)
            img = Image.fromarray(np.uint8(pred))
            img = img.convert("RGB")
            logger.info("visualizing {}".format(filename))
            output_name = os.path.basename(filename)
            output_name = os.path.join(self.vis_dir, "{}".format(output_name))
            img.save(output_name)
