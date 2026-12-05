"""Compare MLU590 NativeOps against the Torch path on one visible device."""

import argparse
import json
import os
from functools import partial
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path
from statistics import median
from time import perf_counter
from unittest.mock import patch

import torch

from up.platform import torch_native
from up.platform.cambricon_mlu import cpp_ops, focal_ops, geometry_ops, nms, region_ops
from up.runtime import setup_runtime

# Observe the extension outside the timed region so a fallback cannot pass as native.
SYMBOL = {
    "continuous_nms": "_native_nms_fp32",
    "naive_nms": "naive_nms",
    "overlap": "overlap",
    "sigmoid_focal": "focal",
    "roi_align": "roi_align",
    "psroi_pool": "psroi",
    "psroi_align": "psroi",
    "deform_conv": "deform_conv",
    "softmax_focal": "focal_extra",
    "cross_focal": "focal_extra",
    "bev_iou": "bev_iou",
    "iou3d": "iou3d",
    "nms3d": "nms3d",
    "nms3d_normal": "nms3d",
    "points_in_boxes": "points_in_boxes",
    "roiaware": "roiaware",
    "roipoint": "roipoint",
}


def run_op(function, args, kwargs, grad, upstream):
    value = function(*args, **kwargs)
    if grad is None:
        return value
    return value, torch.autograd.grad(value, grad, upstream)


def check_outputs(actual, expected):
    if isinstance(expected, (list, tuple)):
        if type(actual) is not type(expected):
            raise AssertionError("operator returned a different container type")
        for value, reference in zip(actual, expected, strict=True):
            check_outputs(value, reference)
    elif expected is None:
        if actual is not None:
            raise AssertionError("operator returned an unexpected auxiliary result")
    else:
        if actual.device != expected.device:
            raise AssertionError("operator returned a result on a different device")
        rtol, atol = (1e-4, 1e-5) if expected.is_floating_point() else (0, 0)
        torch.testing.assert_close(
            actual.detach().cpu(), expected.detach().cpu(), rtol=rtol, atol=atol
        )


def measure(calls, repetitions):
    for _ in range(5):
        for call in calls:
            call()
    torch.mlu.synchronize()
    samples = [[], []]
    for turn in range(repetitions):
        for idx in (0, 1) if turn % 2 == 0 else (1, 0):
            start = perf_counter()
            calls[idx]()
            torch.mlu.synchronize()
            samples[idx].append((perf_counter() - start) * 1000)
    return samples


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--repetitions", type=int, default=21)
    parser.add_argument("--op", choices=sorted(SYMBOL), action="append")
    args_cli = parser.parse_args()
    if args_cli.repetitions < 5:
        parser.error("--repetitions must be at least 5")
    for flag in ("UP_MLU_CPP_OPS", "UP_MLU_NATIVE_NMS"):
        os.environ.pop(flag, None)
    runtime = setup_runtime({"runtime": {"platform": "cambricon_mlu"}})
    runtime.set_device(0)
    torch.manual_seed(764)
    torch.mlu.manual_seed(764)
    device = "mlu:0"
    native = runtime.native_ops
    ext = cpp_ops._extension()
    results = []
    report = {
        "device": torch.mlu.get_device_name(0),
        "torch": str(torch.__version__),
        "torch_mlu": version("torch-mlu"),
        "torchvision": version("torchvision"),
        "seed": 764,
        "warmup": 5,
        "repetitions": args_cli.repetitions,
        "dispatch": "default",
        "binary_sha256": sha256(Path(ext.__file__).read_bytes()).hexdigest(),
        "results": results,
    }

    def rand(*shape):
        return torch.rand(shape, device=device)

    def compare(name, args, reference, grad=None, *, edge_cases=(), **kwargs):
        if args_cli.op and name not in args_cli.op:
            return
        row = {
            "op": name,
            "shapes": [list(x.shape) for x in args if isinstance(x, torch.Tensor)],
            "dtypes": [str(x.dtype) for x in args if isinstance(x, torch.Tensor)],
            "strides": [list(x.stride()) for x in args if isinstance(x, torch.Tensor)],
            "mode": "forward" if grad is None else "forward_backward",
        }
        results.append(row)
        module = nms if name == "continuous_nms" else ext
        symbol = SYMBOL[name]
        try:
            upstream = None
            if grad is not None:
                # Both implementations get the same nonuniform output gradient.
                with torch.no_grad():
                    generator = torch.Generator(device=device).manual_seed(765)
                    upstream = torch.empty_like(reference(*args, **kwargs)).normal_(
                        generator=generator
                    )
            candidate = nms.nms if name == "continuous_nms" else getattr(native, name)
            calls = [
                partial(run_op, func, args, kwargs, grad, upstream)
                for func in (reference, candidate)
            ]
            expected = calls[0]()
            if name in {"roi_align", "deform_conv"}:
                check_outputs(calls[1](), expected)
                row.update(status="reference", provider="torchvision")
                return
            with patch.object(module, symbol, wraps=getattr(module, symbol)) as kernel:
                actual = calls[1]()
                used_native = bool(kernel.call_count)
                row["provider"] = (
                    ("torchvision" if name == "continuous_nms" else "mlu_native")
                    if used_native
                    else "torch"
                )
            check_outputs(actual, expected)
            for edge_args in edge_cases:
                # Boundaries can change an NMS index even if random boxes agree.
                check_outputs(
                    candidate(*edge_args, **kwargs),
                    reference(*edge_args, **kwargs),
                )
            if not used_native:
                row["status"] = (
                    "failed"
                    if name in cpp_ops._VERIFIED or name == "continuous_nms"
                    else "reference"
                )
                return
            baseline, compiled = measure(calls, args_cli.repetitions)
            baseline_ms, candidate_ms = median(baseline), median(compiled)
            row.update(
                torch_ms=baseline,
                native_ms=compiled,
                torch_median_ms=baseline_ms,
                native_median_ms=candidate_ms,
                speedup=baseline_ms / candidate_ms,
                paired_wins=sum(b > c for b, c in zip(baseline, compiled)),
            )
            # A speed claim applies only to this measured workload.
            row["status"] = (
                "faster"
                if row["speedup"] > 1 and row["paired_wins"] >= 0.8 * len(baseline)
                else "retain_reference"
            )
        except (AssertionError, RuntimeError, ValueError) as error:
            row.update(status="failed", error=str(error))
        finally:
            args_cli.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
            print(
                name,
                row["shapes"],
                row.get("status"),
                row.get("speedup", ""),
                flush=True,
            )

    def boxes2d(rows):
        xy = rand(rows, 2) * 64
        return torch.cat((xy, xy + rand(rows, 2) * 48), dim=1)

    for rows, cols in (
        (1, 32),
        (4, 100),
        (8, 256),
        (32, 1024),
        (8, 8400),
        (32, 8400),
        (100, 8400),
    ):
        # YOLOX slices xyxy out of [x1, y1, x2, y2, class_id].
        gt = torch.cat((boxes2d(rows), rand(rows, 1)), dim=1)[:, :4]
        compare("overlap", (gt, boxes2d(cols)), torch_native.overlap)
    for rows in (32, 512):
        dets = torch.cat(
            (boxes2d(rows), torch.linspace(1, 0, rows, device=device)[:, None]), dim=1
        )
        compare("naive_nms", (dets, 0.45), torch_native.naive_nms, offset=1)
        tied = torch.tensor(
            [[0, 0, 2, 2], [0, 0, 2, 2], [0, 0, 1, 2], [5, 5, 5, 5]],
            dtype=torch.float32,
            device=device,
        )
        tied_scores = torch.ones(len(tied), device=device)
        compare(
            "continuous_nms",
            (dets[:, :4], dets[:, 4], 0.45),
            torch_native.continuous_nms,
            edge_cases=[(tied, tied_scores, t) for t in (0.0, 0.5, 1.0)],
        )
    for rows, cols in ((128, 20), (4096, 80)):
        x = rand(rows, cols).requires_grad_()
        labels = torch.randint(-1, cols + 1, (rows,), device=device, dtype=torch.int32)
        compare(
            "sigmoid_focal",
            (x, labels, torch.tensor(10.0, device=device), 2.0, 0.25, cols, "sum"),
            torch_native.sigmoid_focal,
            x,
        )

    rois = torch.cat(
        (torch.zeros(32, 1, device=device), rand(32, 2) * 12, rand(32, 2) * 12 + 24),
        dim=1,
    )
    features = rand(2, 128, 48, 48).requires_grad_()
    compare(
        "roi_align",
        (features, rois, 7, 7, 1.0, 2, "AVG"),
        region_ops.roi_align,
        features,
        aligned=True,
    )
    ps_features = rand(2, 144, 48, 48).requires_grad_()
    compare(
        "psroi_align",
        (ps_features, rois, 3, 1.0, 16, 2),
        region_ops.psroi_align,
        ps_features,
    )
    compare(
        "psroi_pool",
        (ps_features, rois, 3, 1.0, 16),
        region_ops.psroi_pool,
        ps_features,
    )
    image = rand(2, 32, 32, 32).requires_grad_()
    offset = (rand(2, 18, 32, 32) - 0.5).requires_grad_()
    weight = rand(32, 32, 3, 3).requires_grad_()
    compare(
        "deform_conv",
        (image, offset, weight, 32, 3, 1, 1, 1, 1, 1),
        region_ops.deform_conv,
        (image, offset, weight),
    )

    logits = (rand(4096, 80) * 8 - 4).requires_grad_()
    target = torch.arange(4096, dtype=torch.int32, device=device) % 80
    normalizer = torch.tensor(2048.0, device=device)
    table = torch.tensor([2, 2, 1, 0, 2, 3, 2], dtype=torch.int32, device=device)
    focal_args = logits, target, normalizer, 2.0, 0.25, 80
    compare("softmax_focal", focal_args, focal_ops.softmax_focal, logits)
    compare("cross_focal", (*focal_args, table, "sum"), focal_ops.cross_focal, logits)

    def boxes(count):
        return torch.cat(
            (rand(count, 3) * 14 - 7, rand(count, 3) * 4 + 1, rand(count, 1) * 3.0),
            dim=1,
        )

    a, b = boxes(128), boxes(160)
    # UP accepts corners within 0.01 of an edge when forming the BEV polygon.
    near = torch.tensor([[0, 0, 0, 2, 2, 2, 0]], dtype=torch.float32, device=device)
    neighbor = near.clone()
    neighbor[:, 0] = 2.005
    boundary = [(near, neighbor)]
    compare("bev_iou", (a, b), geometry_ops.bev_iou, edge_cases=boundary)
    a.requires_grad_()
    b.requires_grad_()
    compare("iou3d", (a, b), geometry_ops.iou3d, (a, b), edge_cases=boundary)
    boxes_nms = boxes(128)
    scores = torch.rand(128, device=device)
    tied_boxes = near.expand(33, -1).clone()
    tied_boxes[:, 0] = torch.arange(33, device=device) * 3
    ties = (tied_boxes, torch.ones(33, device=device), 0.5)
    compare(
        "nms3d",
        (boxes_nms, scores, 0.35, 96),
        geometry_ops.nms3d,
        edge_cases=[(torch.cat((near, neighbor)), scores[:2], 0.001, 2), (*ties, 19)],
    )
    compare(
        "nms3d_normal",
        (boxes_nms, scores, 0.35),
        geometry_ops.nms3d_normal,
        edge_cases=[ties],
    )
    point_boxes = boxes(32).unsqueeze(0)
    points = rand(1, 4096, 3) * 16 - 8
    attrs = rand(1, 4096, 16)
    compare("points_in_boxes", (points, point_boxes), geometry_ops.points_in_boxes)
    feature = attrs[0].requires_grad_()
    compare(
        "roiaware",
        (point_boxes[0], points[0], feature, (3, 3, 3), 16, "avg"),
        geometry_ops.roiaware,
        feature,
    )
    compare(
        "roipoint",
        (points, attrs.detach(), point_boxes, 0.0, 128),
        geometry_ops.roipoint,
    )

    return int(any(row["status"] not in ("faster", "reference") for row in results))


if __name__ == "__main__":
    raise SystemExit(main())
