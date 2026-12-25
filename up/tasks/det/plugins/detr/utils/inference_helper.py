"""DETR image preprocessing/output conversion for UP's common inference command."""

import numpy as np
import torch
from PIL import Image

from up.apis.inference import BaseInference
from up.utils.general.registry_factory import INFERENCER_REGISTRY

from ..official.data.coco import make_coco_transforms
from ..official.misc import nested_tensor_from_tensor_list


@INFERENCER_REGISTRY.register("official_detr")
class DetrInference(BaseInference):
    class_id_space = "coco_category_id"

    def resume(self):
        checkpoint = self.saver.load_checkpoint(self.ckpt)
        ema = checkpoint.get("ema") or {}
        state = ema.get("ema_state_dict", checkpoint["model"])
        # The original COCO checkpoint contains the detector without UP's wrapper.
        model = (
            self.detector.official.detector
            if "class_embed.weight" in state
            else self.detector
        )
        model.load_state_dict(state, strict=True)

    def build_data(self):
        self.transform = make_coco_transforms("val")
        self.nested = nested_tensor_from_tensor_list
        self.batch_builder = self.runtime.build_detr_batch(self.transform)
        self.color_mode = "RGB"
        if self.runtime.use_fused_inference:
            self.image_workers = self.config.get(
                "image_workers", min(self.batch_size, 4)
            )

    def prepare_image(self, filename):
        with Image.open(filename) as src:
            image = src.convert("RGB")
        if self.batch_builder is not None:
            return np.asarray(image), self.batch_builder.prepare(image)
        tensor, _ = self.transform(image, None)
        return np.asarray(image), tensor

    def _to_device(self, data):
        # Pad variable shapes together before transferring the whole batch.
        return data

    def collate_images(self, filenames, samples):
        return self.unpack_images(filenames, self.pack_images(samples))

    def pack_images(self, samples):
        images, tensors = zip(*samples, strict=True)
        if self.batch_builder is not None:
            tensors = self.batch_builder.pack(tensors)
        return images, tensors

    def unpack_images(self, filenames, packed):
        images, tensors = packed
        sizes = torch.tensor(
            [im.shape[:2] for im in images], device=self.runtime.device
        )
        return {
            "samples": self.batch_builder.unpack(tensors)
            if self.batch_builder is not None
            else self.nested(list(tensors)).to(self.runtime.device),
            "targets": [{"orig_size": size} for size in sizes.unbind()],
            "origin_image": list(images),
            "filenames": filenames,
        }

    def map_back(self, output):
        rows = []
        # Official DETR returns the same number of queries for every image.
        predictions = output["official_predictions"]
        boxes_by_image = (
            torch.cat(
                (
                    torch.stack([p["boxes"] for p in predictions]),
                    torch.stack([p["scores"] for p in predictions]).unsqueeze(-1),
                    torch.stack([p["labels"] for p in predictions]).unsqueeze(-1),
                ),
                dim=-1,
            )
            .cpu()
            .numpy()
        )
        for image, filename, boxes in zip(
            output["origin_image"], output["filenames"], boxes_by_image, strict=True
        ):
            height, width = image.shape[:2]
            rows.append(
                {
                    "image": image,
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
                    "dt_bboxes": boxes,
                }
            )
        return rows
