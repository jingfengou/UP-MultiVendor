"""YOLO26 image preprocessing/output conversion for UP's common inference command."""

import cv2
import numpy as np
import torch
from PIL import Image

from up.apis.inference import BaseInference
from up.utils.general.registry_factory import INFERENCER_REGISTRY

from ..data.classification import classification_transform


def letterbox(image, size, rectangular):
    height, width = image.shape[:2]
    gain = min(size / height, size / width)
    resized_width, resized_height = round(width * gain), round(height * gain)
    pad_width, pad_height = size - resized_width, size - resized_height
    if rectangular:
        pad_width, pad_height = pad_width % 32, pad_height % 32
    if (width, height) != (resized_width, resized_height):
        image = cv2.resize(
            image, (resized_width, resized_height), interpolation=cv2.INTER_LINEAR
        )
    pad_width, pad_height = pad_width / 2, pad_height / 2
    return cv2.copyMakeBorder(
        image,
        round(pad_height - 0.1),
        round(pad_height + 0.1),
        round(pad_width - 0.1),
        round(pad_width + 0.1),
        cv2.BORDER_CONSTANT,
        value=(114, 114, 114),
    )


def filter_detections(predictions, confidence, max_det):
    if isinstance(predictions, tuple):
        predictions = predictions[0]
    if not 0 <= confidence <= 1:
        raise ValueError("Confidence must be between zero and one")
    return [rows[rows[:, 4] > confidence][:max_det] for rows in predictions]


def scale_boxes(boxes, input_shape, original_size):
    height, width = input_shape
    original_width, original_height = original_size
    gain = min(height / original_height, width / original_width)
    pad_x = round((width - original_width * gain) / 2 - 0.1)
    pad_y = round((height - original_height * gain) / 2 - 0.1)
    boxes[..., 0::2].sub_(pad_x)
    boxes[..., 1::2].sub_(pad_y)
    boxes /= gain
    boxes[..., 0::2].clamp_(0, original_width)
    boxes[..., 1::2].clamp_(0, original_height)
    return boxes


@INFERENCER_REGISTRY.register("official_yolo26")
class YOLO26Inference(BaseInference):
    class_id_space = "coco_category_id"

    def build_data(self):
        self.color_mode = "RGB"
        self.recipe = self.config["dataset"]["recipe"]
        self.image_size = self.recipe["imgsz"]
        self.task = self.recipe["task"]
        if self.task == "classify":
            self.transform = classification_transform(self.image_size)
        else:
            unused = {12, 26, 29, 30, 45, 66, 68, 69, 71, 83}
            self.category_ids = [index for index in range(1, 91) if index not in unused]

    def export_class_id(self, label):
        return self.category_ids[int(label)]

    def prepare_image(self, filename):
        with Image.open(filename) as image:
            return image.convert("RGB")

    def _to_device(self, data):
        # Rectangular letterboxing needs all the original sizes before transfer.
        return data

    def collate_images(self, filenames, originals):
        tensors = []
        rectangular = len({image.size for image in originals}) == 1
        for image in originals:
            if self.task == "classify":
                tensor = self.transform(image)
            elif self._fused:
                # Keep RGB channels contiguous through letterboxing.
                rgb = letterbox(np.asarray(image), self.image_size, rectangular)
                tensor = torch.from_numpy(rgb.transpose(2, 0, 1))
            else:
                # Official preprocessing starts with BGR and flips before transfer.
                bgr = np.asarray(image)[:, :, ::-1]
                transformed = letterbox(bgr, self.image_size, rectangular)
                tensor = torch.from_numpy(
                    np.ascontiguousarray(transformed[:, :, ::-1].transpose(2, 0, 1))
                )
            tensors.append(tensor)
        return {
            "img": torch.stack(tensors).to(self.runtime.device),
            "origin_image": originals,
            "filenames": filenames,
        }

    def map_back(self, output):
        confidence = self.recipe.get("conf")
        decoded = output["official_predictions"]
        if self._fused:
            # Transfer once, avoiding one device synchronization per image.
            decoded = decoded.clone()
            for rows, image in zip(decoded, output["origin_image"], strict=True):
                scale_boxes(rows[:, :4], output["img"].shape[2:], image.size)
            decoded = decoded.cpu()
        predictions = filter_detections(
            decoded,
            0.25 if confidence is None else confidence,
            self.recipe["max_det"],
        )
        results = []
        for prediction, image, filename in zip(
            predictions, output["origin_image"], output["filenames"]
        ):
            width, height = image.size
            if not self._fused:
                scale_boxes(prediction[:, :4], output["img"].shape[2:], image.size)
            results.append(
                {
                    "image": np.asarray(image),
                    "image_info": [
                        height,
                        width,
                        1.0,
                        height,
                        width,
                        False,
                        0,
                        0,
                        filename,
                    ],
                    "dt_bboxes": prediction.cpu().numpy(),
                }
            )
        return results

    def classification_scores(self, output):
        scores = output["official_predictions"]
        return scores[0] if isinstance(scores, tuple) else scores

    def vis_cls(self, output):
        from PIL import ImageDraw

        predictions = self.classification_scores(output)
        for image, filename, scores in zip(
            output["origin_image"], output["filenames"], predictions
        ):
            index = int(scores.argmax())
            ImageDraw.Draw(image).text((10, 10), str(index), fill=(255, 255, 255))
            image.save(self.visual_path(filename))
