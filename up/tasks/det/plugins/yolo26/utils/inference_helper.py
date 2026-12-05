"""YOLO26 image preprocessing/output conversion for UP's common inference command."""

import numpy as np
import torch
from PIL import Image

from up.apis.inference import BaseInference
from up.utils.general.registry_factory import INFERENCER_REGISTRY

from ..models.model import official_model
from .source_helper import load_source


@INFERENCER_REGISTRY.register("official_yolo26")
class YOLO26Inference(BaseInference):
    class_id_space = "coco_category_id"

    def build_data(self):
        source = self.config["official"]
        load_source(source["source"], source["package_sha256"])
        from ultralytics.data.augment import LetterBox, classify_transforms

        self.color_mode = "RGB"
        self.recipe = self.config["dataset"]["recipe"]
        self.image_size = self.recipe["imgsz"]
        self.task = self.recipe["task"]
        if self.task == "classify":
            self.transform = classify_transforms(self.image_size)
        else:
            from ultralytics.data.converter import coco80_to_coco91_class

            self.category_ids = coco80_to_coco91_class()
            self.transform = LetterBox(
                (self.image_size, self.image_size), auto=True, stride=32
            )
            self.square_transform = LetterBox(
                (self.image_size, self.image_size), auto=False, stride=32
            )

    def export_class_id(self, label):
        return self.category_ids[int(label)]

    def fetch(self, filenames):
        tensors = []
        originals = [Image.open(filename).convert("RGB") for filename in filenames]
        transform = self.transform
        if self.task == "detect" and len({image.size for image in originals}) > 1:
            transform = self.square_transform
        for image in originals:
            if self.task == "classify":
                tensor = self.transform(image)
            else:
                # Official preprocessing starts with BGR and flips before transfer.
                bgr = np.asarray(image)[:, :, ::-1]
                transformed = transform(image=bgr)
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
        from ultralytics.utils import nms, ops

        network = official_model(self.detector).network
        confidence = self.recipe.get("conf")
        predictions = nms.non_max_suppression(
            output["official_predictions"],
            conf_thres=0.25 if confidence is None else confidence,
            iou_thres=self.recipe["iou"],
            max_det=self.recipe["max_det"],
            end2end=network.end2end,
        )
        results = []
        for prediction, image, filename in zip(
            predictions, output["origin_image"], output["filenames"]
        ):
            width, height = image.size
            prediction[:, :4] = ops.scale_boxes(
                output["img"].shape[2:], prediction[:, :4], (height, width)
            )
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
