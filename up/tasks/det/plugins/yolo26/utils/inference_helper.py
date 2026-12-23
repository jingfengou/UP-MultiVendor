"""YOLO26 image preprocessing/output conversion for UP's common inference command."""

import cv2
import numpy as np
import torch
from PIL import Image

from up.apis.inference import BaseInference
from up.utils.general.registry_factory import INFERENCER_REGISTRY

from ..data.classification import classification_transform


def _resized_shape(height, width, size):
    gain = min(size / height, size / width)
    return round(height * gain), round(width * gain)


def letterbox(image, size, rectangular):
    height, width = image.shape[:2]
    resized_height, resized_width = _resized_shape(height, width, size)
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


def _box_geometry(input_shape, original_size):
    height, width = input_shape
    original_width, original_height = original_size
    gain = min(height / original_height, width / original_width)
    pad_x = round((width - original_width * gain) / 2 - 0.1)
    pad_y = round((height - original_height * gain) / 2 - 0.1)
    return pad_x, pad_y, gain, original_width, original_height


def scale_boxes(boxes, input_shape, original_size):
    pad_x, pad_y, gain, original_width, original_height = _box_geometry(
        input_shape, original_size
    )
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
            self._restore = getattr(self.runtime.yolo_kernels, "restore_boxes", None)
            unused = {12, 26, 29, 30, 45, 66, 68, 69, 71, 83}
            self.category_ids = [index for index in range(1, 91) if index not in unused]

    def export_class_id(self, label):
        return self.category_ids[int(label)]

    def prepare_image(self, filename):
        with Image.open(filename) as image:
            rgb = image.convert("RGB")
        if self._fused and self.task == "detect":
            # Do the OpenCV work on the same worker that decoded this image.
            pixels = np.asarray(rgb)
            return pixels, letterbox(pixels, self.image_size, False)
        return rgb

    def _to_device(self, data):
        # Rectangular letterboxing needs all the original sizes before transfer.
        return data

    def pack_images(self, originals):
        originals, padded = zip(*originals, strict=True)
        if len({im.shape for im in originals}) == 1:
            # The rectangular path removes a multiple of 32 pixels of
            # padding, split equally between the two sides of each axis.
            s = self.image_size
            h, w = _resized_shape(*originals[0].shape[:2], s)
            dy, dx = (s - h) // 32 * 16, (s - w) // 32 * 16
            padded = [im[dy : s - dy, dx : s - dx] for im in padded]
        # Preserve packed RGB across the transfer. A view gives the model
        # its NCHW shape with channels-last strides and no host transpose.
        return originals, np.stack(padded)

    def unpack_images(self, filenames, data):
        originals, pixels = data
        packed = torch.from_numpy(pixels.reshape(-1)).to(self.runtime.device)
        batch = packed.view(*pixels.shape).permute(0, 3, 1, 2)
        return {"img": batch, "origin_image": originals, "filenames": filenames}

    def collate_images(self, filenames, originals):
        if self._fused and self.task == "detect":
            return self.unpack_images(filenames, self.pack_images(originals))
        rectangular = len({image.size for image in originals}) == 1
        tensors = []
        for image in originals:
            if self.task == "classify":
                tensor = self.transform(image)
            else:
                # Official preprocessing starts with BGR and flips before transfer.
                bgr = np.asarray(image)[:, :, ::-1]
                transformed = letterbox(bgr, self.image_size, rectangular)
                tensor = torch.from_numpy(
                    np.ascontiguousarray(transformed[:, :, ::-1].transpose(2, 0, 1))
                )
            tensors.append(tensor)
        batch = torch.stack(tensors).to(self.runtime.device)
        return {
            "img": batch,
            "origin_image": originals,
            "filenames": filenames,
        }

    def map_back(self, output):
        confidence = self.recipe.get("conf")
        decoded = output["official_predictions"]
        if self._fused:
            shape = output["img"].shape[2:]
            sizes = [im.shape[1::-1] for im in output["origin_image"]]
            if (
                self._restore is not None
                and decoded.is_cuda
                and decoded.dtype == torch.float32
                and decoded.is_contiguous()
                and not decoded.requires_grad
                and decoded.ndim == 3
                and decoded.shape[2] == 6
                and len(sizes) <= 64
                and 0 < decoded.numel() < 2**31
            ):
                transforms = [_box_geometry(shape, size) for size in sizes]
                decoded = self._restore(decoded, transforms).cpu()
            else:
                decoded = decoded.clone()
                for rows, size in zip(decoded, sizes, strict=True):
                    scale_boxes(rows[:, :4], shape, size)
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
            width, height = image.shape[1::-1] if self._fused else image.size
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
