import json
import os
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, contextmanager, nullcontext
from itertools import islice
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
import torch
from easydict import EasyDict
from PIL import Image, ImageDraw
from torch.nn.modules.utils import _pair

from up.data.data_utils import get_image_size
from up.data.datasets.transforms import build_transformer
from up.runtime import get_runtime
from up.utils.env.dist_helper import env, gather_pk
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

__all__ = ["BaseInference"]


@contextmanager
def prediction_file(path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as folder:
        draft = Path(folder) / "predictions.jsonl"
        with draft.open("w", encoding="utf-8") as stream:
            yield stream
        draft.replace(path)


@INFERENCER_REGISTRY.register("base")
class BaseInference:
    class_id_space = "foreground_1based"

    def __init__(self, config, visualizer=None, work_dir="./"):
        self.args = config.get("args", {})
        opts = self.args.get("opts", [])
        config = merge_opts_into_cfg(opts, config)
        self.config = config
        validate_model_coordinates(config)
        self.runtime = get_runtime()
        ALIGNED_FLAG.aligned = config.get("runtime", {}).get("aligned", False)
        ALIGNED_FLAG.offset = 0 if ALIGNED_FLAG.aligned else 1
        self.runtime.configure_dnn(config.get("runtime", {}).get("dnn"))
        self.vis_cfg = visualizer or {"type": "plt"}
        self.vis_type = self.vis_cfg["type"]
        self.class_names = self.vis_cfg.get("class_names")
        self.visualizer = None
        self.work_dir = work_dir
        self.output_path = self.args.get("output")
        self.vis_dir = self.args.get("vis_dir") or (
            None if self.output_path else "vis_dir"
        )
        self.batch_size = self.args.get("batch_size", 1)
        self.fuse_modules = (
            config.get("fuse_conv_bn", []) if self.runtime.use_fused_inference else []
        )
        self.image_workers = config.get("image_workers", 1) if self.fuse_modules else 1
        self.ckpt = self.args["ckpt"]
        self.image_path = self.args.get("image_path")
        self.task_type = get_task_from_cfg(config)
        self.num_classes = config.get("num_classes")

        self.build_data()
        self.build_model()
        self.build_saver()
        self._fused = False
        self.resume()

    def tensor2numpy(self, x):
        if x is None:
            return x
        if torch.is_tensor(x):
            return x.cpu().numpy()
        if isinstance(x, list):
            x = [_.cpu().numpy() if torch.is_tensor(_) else _ for _ in x]
        return x

    def checkpoint_state(self):
        checkpoint = self.saver.load_checkpoint(self.ckpt)
        ema = checkpoint.get("ema") or {}
        return (
            ema["ema_state_dict"]
            if ema
            else checkpoint.get("model", checkpoint.get("state_dict", {}))
        )

    def resume(self):
        state_dict = self.checkpoint_state()
        # Checkpoints store separate convolution and BatchNorm parameters.
        if self._fused:
            self.build_model()
            self._fused = False
        # Transfer learning may load part of a model. Published inference must not.
        self.detector.load_state_dict(state_dict.copy(), strict=True)
        for name in self.fuse_modules:
            module = getattr(self.detector, name)
            module.fuse_conv_bn()
            options = self.config.get("runtime", {}).get("inference_options", {})
            self.runtime.optimize_fused_inference(module, options=options)
            self._fused = True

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

        self.runtime.optimize_model(self.detector)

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
        EXTS = ["jpg", "jpeg", "png", "bmp", "webp", "tif", "tiff", "svg"]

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
            img_bboxes = bboxes[(bboxes[:, 0] == b_ix) & (bboxes[:, 6] > 0)]
            img_bboxes[:, [1, 3]] = (img_bboxes[:, [1, 3]] - img_info[6]) / scale_w
            img_bboxes[:, [2, 4]] = (img_bboxes[:, [2, 4]] - img_info[7]) / scale_h
            img_bboxes = img_bboxes[:, 1:]

            img_output = {
                "image": origin_images[b_ix],
                "image_info": img_info,
                "dt_bboxes": img_bboxes,
            }
            output_list.append(img_output)

        return output_list

    def prepare_image(self, filename):
        """Read and transform a single image on the CPU."""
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
        return data

    def _to_device(self, data):
        data.image = data.image.to(self.runtime.device)
        return data

    def fetch_single(self, filename):
        return self._to_device(self.prepare_image(filename))

    def collate_images(self, filenames, samples):
        data = EasyDict({key: [s.get(key) for s in samples] for key in samples[0]})
        return self.batch_pad(data)

    def fetch(self, filename_list):
        samples = [self.fetch_single(name) for name in filename_list]
        return self.collate_images(filename_list, samples)

    def _image_batches(self, files):
        """Yield local paths and optional CPU samples, prefetching one batch."""
        step = self.batch_size * env.world_size
        offset = self.batch_size * env.rank
        batches = (
            files[i + offset : i + offset + self.batch_size]
            for i in range(0, len(files), step)
        )
        if self.image_workers <= 1 or len(files) <= step:
            for paths in batches:
                yield paths, None
            return

        with ThreadPoolExecutor(max_workers=self.image_workers) as pool:
            paths = next(batches)
            pending = pool.map(self.prepare_image, paths)
            for following in batches:
                ready = list(pending)
                pending = pool.map(self.prepare_image, following)
                yield paths, ready
                paths = following
            # Ranks with an empty tail must still participate in gather_pk.
            yield paths, list(pending)

    @torch.no_grad()
    def _forward(self, inputs):
        output = self.detector(inputs)
        return self.map_back(output) if self.task_type == "det" else output

    @torch.no_grad()
    def predict_batch(self, filenames):
        """Run one forward pass on a nonempty sequence of image paths."""
        paths = [os.fspath(name) for name in filenames]
        if not paths:
            raise ValueError("An inference batch needs at least one image")
        return self._forward(self.fetch(paths))

    def predict_image(self, filename):
        return self.predict_batch([filename])

    def image_key(self, filename):
        if os.path.isdir(self.image_path):
            return Path(filename).relative_to(self.image_path).as_posix()
        return Path(filename).name

    def classification_scores(self, output):
        return output["scores"]

    def export_class_id(self, label):
        return int(label)

    def prediction_records(self, filenames, output):
        names = [self.image_key(path) for path in filenames]
        if self.task_type == "cls":
            scores = self.classification_scores(output)
            indices = scores.topk(min(5, scores.size(1)), dim=1).indices.tolist()
            return [
                {"file_name": name, "topk_idx": row}
                for name, row in zip(names, indices, strict=True)
            ]
        if self.task_type != "det":
            raise ValueError("Prediction files support detection and classification")
        offset = (
            ALIGNED_FLAG.offset if self.class_id_space == "foreground_1based" else 0
        )
        records = []
        for name, item in zip(names, output, strict=True):
            boxes = item["dt_bboxes"]
            if (
                self.class_id_space == "coco_category_id"
                and isinstance(boxes, np.ndarray)
                and boxes.dtype == np.float32
            ):
                # Subtract in the original dtype before conversion to Python.
                # Visualization still needs the unmodified corner coordinates.
                xywh = boxes[:, :4].copy()
                xywh[:, 2:] -= boxes[:, :2]
                detections = [
                    {
                        "bbox": box,
                        "score": score,
                        "class_id": self.export_class_id(label),
                    }
                    for box, (score, label) in zip(
                        xywh.tolist(), boxes[:, 4:].tolist(), strict=True
                    )
                ]
            else:
                detections = [
                    {
                        "bbox": [
                            float(x),
                            float(y),
                            float(x2 - x + offset),
                            float(y2 - y + offset),
                        ],
                        "score": float(score),
                        "class_id": self.export_class_id(label),
                    }
                    for x, y, x2, y2, score, label in boxes
                ]
            records.append(
                {
                    "file_name": name,
                    "class_id_space": self.class_id_space,
                    "detections": detections,
                }
            )
        return records

    def input_images(self):
        manifest = self.args.get("image_list")
        if manifest:
            with open(manifest, encoding="utf-8") as stream:
                for line in stream:
                    if not line.strip():
                        continue
                    relative = Path(line.split()[0])
                    if relative.is_absolute() or ".." in relative.parts:
                        raise ValueError(
                            f"Expected a relative image path in {manifest}"
                        )
                    yield str(Path(self.image_path) / relative)
        elif os.path.isdir(self.image_path):
            yield from self.iterate_image(self.image_path)
        else:
            yield self.image_path

    def predict(self):
        """Predict from images, optionally writing JSONL or visualizations."""
        if not self.image_path or not os.path.exists(self.image_path):
            raise ValueError(f"Invalid image path: {self.image_path}")
        if self.batch_size < 1:
            raise ValueError("--batch-size must be positive")
        limit = self.args.get("limit")
        if limit is not None and limit < 1:
            raise ValueError("--limit must be positive")
        files = list(islice(self.input_images(), limit))
        if not files:
            raise ValueError(f"No images in {self.image_path}")
        if self.output_path and Path(self.output_path).exists():
            target_path = Path(self.output_path).resolve()
            if any(target_path == Path(f).resolve() for f in files):
                raise ValueError("Prediction output would overwrite an input image")
        if self.vis_dir:
            os.makedirs(self.vis_dir, exist_ok=True)
        if self.vis_dir and self.task_type == "det" and self.visualizer is None:
            options = {**self.vis_cfg.get("kwargs", {}), "vis_dir": self.vis_dir}
            self.visualizer = VISUALIZER_REGISTRY.build(
                {**self.vis_cfg, "kwargs": options}
            )
        target = (
            prediction_file(self.output_path)
            if self.output_path and env.is_master()
            else nullcontext()
        )
        # Keep visualization and distributed gathering on the standard path.
        writer = (
            self.runtime.build_prediction_writer(self)
            if self.output_path and not self.vis_dir and env.world_size == 1
            else None
        )
        with target as stream, closing(self._image_batches(files)) as batches:
            if writer is not None:
                writer(batches, stream)
                return
            for batch, samples in batches:
                records = []
                if batch:
                    if samples is None:
                        output = self.predict_batch(batch)
                    else:
                        inputs = self.collate_images(
                            batch, [self._to_device(s) for s in samples]
                        )
                        output = self._forward(inputs)
                    if self.output_path:
                        records = self.prediction_records(batch, output)
                    if self.vis_dir:
                        {"det": self.vis, "cls": self.vis_cls, "seg": self.vis_seg}[
                            self.task_type
                        ](output)
                if self.output_path:
                    for group in gather_pk(records):
                        for record in group:
                            stream.write(json.dumps(record, allow_nan=False) + "\n")

    def visual_path(self, filename):
        path = Path(self.vis_dir) / self.image_key(filename)
        if path.resolve() == Path(filename).resolve():
            raise ValueError(
                "Choose a visualization directory separate from the input images"
            )
        path.parent.mkdir(parents=True, exist_ok=True)
        return path

    def vis(self, outputs):
        for img_idx, output in enumerate(outputs):
            img = output["image"]
            if self.color_mode != "RGB":
                cvt_color_vis = getattr(cv2, f"COLOR_{self.color_mode}2RGB")
                img = cv2.cvtColor(img, cvt_color_vis)
            boxes = output["dt_bboxes"]
            path = self.visual_path(output["image_info"][-1])
            self.visualizer.vis_dir = str(path.parent)
            filename = path.name
            if self.vis_type == "plt":
                filename = filename.rsplit(".", 1)[0]
            logger.info(f"visualizing {filename}")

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
            filename = self.visual_path(image_info[b_ix][-1])
            draw = ImageDraw.Draw(img)
            draw.text((100, 100), pred, (255, 255, 255))
            logger.info(f"visualizing {filename}")
            img.save(filename)

    def vis_seg(self, outputs):
        image_info = outputs["image_info"]
        batch_size = len(image_info)
        blob_preds = outputs["blob_pred"]
        for b_ix in range(batch_size):
            filename = self.visual_path(image_info[b_ix][-1])
            preds = blob_preds[b_ix]
            pred = preds.reshape(1, preds.shape[0], preds.shape[1], preds.shape[2])
            pred = pred.max(1)[1]
            pred = self.tensor2numpy(pred)[0]
            pred = pred * 255 / self.num_classes
            pred = cv2.applyColorMap(cv2.convertScaleAbs(pred), cv2.COLORMAP_JET)
            img = Image.fromarray(np.uint8(pred))
            img = img.convert("RGB")
            logger.info(f"visualizing {filename}")
            img.save(filename)
