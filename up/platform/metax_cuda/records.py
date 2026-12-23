"""Single-process COCO prediction output using the original serializer's schema."""

import json
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from up.tasks.det.plugins.detr.utils.inference_helper import DetrInference
from up.tasks.det.plugins.yolo26.utils.inference_helper import YOLO26Inference

from . import _fusion


def build_encoder(engine):
    if (
        type(engine) not in (YOLO26Inference, DetrInference)
        or engine.task_type != "det"
        or engine.class_id_space != "coco_category_id"
        or not hasattr(_fusion, "encode_boxes")
    ):
        return None
    labels = engine.category_ids if type(engine) is YOLO26Inference else []

    def encode(filenames, output):
        # Build the whole batch before writing, so fallback never duplicates a row.
        lines = []
        for path, item in zip(filenames, output, strict=True):
            boxes = item["dt_bboxes"]
            if not (
                isinstance(boxes, np.ndarray)
                and boxes.dtype == np.float32
                and boxes.flags.c_contiguous
                and boxes.flags.aligned
            ):
                return None
            payload = _fusion.encode_boxes(boxes, labels)
            if payload is None:
                return None
            name = json.dumps(engine.image_key(path), allow_nan=False)
            lines.append(
                '{"file_name": ' + name + ', "class_id_space": "coco_category_id", '
                '"detections": ' + payload + "}\n"
            )
        return "".join(lines)

    return encode


def build_writer(engine):
    encode = build_encoder(engine)
    if encode is None or engine.image_workers <= 1:
        return None
    if isinstance(engine, YOLO26Inference):
        if not engine._fused or engine.task != "detect":
            return None
    elif engine.batch_builder is None:
        return None

    def write(batches, stream):
        def prepare():
            item = next(batches, None)
            if item is None:
                return None
            paths, samples = item
            return paths, engine.pack_images(samples) if samples is not None else None

        def emit(paths, output):
            lines = encode(paths, output)
            if lines is None:
                lines = "".join(
                    json.dumps(row, allow_nan=False) + "\n"
                    for row in engine.prediction_records(paths, output)
                )
            stream.write(lines)

        # Only the caller touches the device. Bound CPU work to one future
        # pack and one preceding write. Drain both before committing the file.
        ready = prepare()
        pending = None
        with ThreadPoolExecutor(max_workers=2) as pool:
            while ready is not None:
                batch, packed = ready
                following = pool.submit(prepare)
                if packed is None:
                    output = engine.predict_batch(batch)
                else:
                    output = engine._forward(engine.unpack_images(batch, packed))
                if pending is not None:
                    pending.result()
                pending = pool.submit(emit, batch, output)
                ready = following.result()
            if pending is not None:
                pending.result()

    return write
