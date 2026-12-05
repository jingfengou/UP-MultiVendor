"""Score per-image inference records against a validation split."""

import json
from pathlib import Path

from up.utils.general.registry_factory import EVALUATOR_REGISTRY


def _index_annotations(items):
    index = {}
    for name, value in items:
        if name in index:
            raise ValueError(f"Duplicate annotated image: {name}")
        index[name] = value
    if not index:
        raise ValueError("The annotation file has no images")
    return index


def _matched_predictions(predictions, annotations):
    remaining = set(annotations)
    with Path(predictions).open(encoding="utf-8") as stream:
        for line in stream:
            record = json.loads(line)
            name = record["file_name"]
            if name not in annotations:
                raise ValueError(f"Prediction has no matching annotation: {name}")
            if name not in remaining:
                raise ValueError(f"Duplicate prediction: {name}")
            remaining.remove(name)
            yield record, annotations[name]
    if remaining:
        raise ValueError(
            f"Missing predictions for {len(remaining)} images, including {min(remaining)}"
        )


def _coco_boxes(records, category_ids):
    for record, image_id in records:
        space = record["class_id_space"]
        if space not in {"coco_category_id", "foreground_1based"}:
            raise ValueError(f"Unknown detection class ID space: {space}")
        for box in record["detections"]:
            label = box["class_id"]
            if space == "foreground_1based":
                if not 1 <= label <= len(category_ids):
                    raise ValueError(
                        f"Foreground index outside the annotation categories: {label}"
                    )
                label = category_ids[label - 1]
            yield {
                "image_id": image_id,
                "category_id": label,
                "bbox": box["bbox"],
                "score": box["score"],
            }


def score_coco(predictions, annotations):
    with Path(annotations).open(encoding="utf-8") as stream:
        data = json.load(stream)
    images = _index_annotations((row["file_name"], row["id"]) for row in data["images"])
    categories = sorted(row["id"] for row in data["categories"])
    del data
    boxes = _coco_boxes(_matched_predictions(predictions, images), categories)
    evaluator = EVALUATOR_REGISTRY.get("COCO")(str(annotations), cmp_key="bbox.AP")
    return evaluator.eval(None, res=[[boxes]])


def score_imagenet(predictions, annotations):
    with Path(annotations).open(encoding="utf-8") as stream:
        labels = _index_annotations(
            (name, int(label))
            for name, label in (
                line.strip().rsplit(maxsplit=1) for line in stream if line.strip()
            )
        )
    rows = []
    for record, label in _matched_predictions(predictions, labels):
        topk = record["topk_idx"]
        if (
            len(topk) != 5
            or len(set(topk)) != 5
            or any(type(i) is not int or not 0 <= i < 1000 for i in topk)
        ):
            raise ValueError(
                f"Expected five distinct ImageNet class indices for {record['file_name']}"
            )
        rows.append({"topk_idx": topk, "label": label})
    return EVALUATOR_REGISTRY.get("imagenet")().eval(None, res=[[rows]])
