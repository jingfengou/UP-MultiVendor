"""Benchmark the remaining native MLU590 operator entry points on one card."""

from statistics import median
from time import perf_counter

import torch
import torch_mlu  # noqa: F401

from up.platform.cambricon_mlu import focal_ops, geometry_ops, region_ops
from up.runtime import setup_runtime


def timed(reference, native, repetitions=5):
    for call in (reference, native):
        call()
    torch.mlu.synchronize()
    samples = [[], []]
    calls = (reference, native)
    for turn in range(repetitions):
        for index in ((0, 1) if turn % 2 == 0 else (1, 0)):
            start = perf_counter()
            calls[index]()
            torch.mlu.synchronize()
            samples[index].append((perf_counter() - start) * 1000)
    return tuple(map(median, samples))


def loss_backward(operation, with_grad, *arguments, **kwargs):
    output = operation(*arguments, **kwargs)
    return torch.autograd.grad(output.sum(), with_grad)


def main():
    import os

    os.environ["UP_MLU_CPP_OPS"] = "1"
    torch.manual_seed(764)
    runtime = setup_runtime({"runtime": {"platform": "cambricon_mlu"}})
    runtime.set_device(0)
    native = runtime.native_ops
    device = "mlu:0"
    rand = lambda *shape: torch.rand(shape, device=device)

    def compare(name, args, reference, grad=None, **kwargs):
        implementation = getattr(native, name)
        assert native.capabilities()[name]["provider"].rsplit(".", 1)[-1].startswith("cpp_")
        baseline = lambda: reference(*args, **kwargs)
        compiled = lambda: implementation(*args, **kwargs)
        if grad is not None:
            baseline = lambda: loss_backward(reference, grad, *args, **kwargs)
            compiled = lambda: loss_backward(implementation, grad, *args, **kwargs)
        original, elapsed = timed(baseline, compiled)
        print(f"{name}: baseline={original:.3f} ms native={elapsed:.3f} ms speedup={original / elapsed:.2f}x",
              flush=True)

    rois = torch.cat((torch.zeros(32, 1, device=device), rand(32, 2) * 12,
                      rand(32, 2) * 12 + 24), dim=1)
    features = rand(2, 128, 48, 48).requires_grad_()
    compare("roi_align", (features, rois, 7, 7, 1.0, 2, "AVG"), region_ops.roi_align, features, aligned=True)
    ps_features = rand(2, 144, 48, 48).requires_grad_()
    compare("psroi_align", (ps_features, rois, 3, 1.0, 16, 2), region_ops.psroi_align, ps_features)
    compare("psroi_pool", (ps_features, rois, 3, 1.0, 16), region_ops.psroi_pool, ps_features)
    image = rand(2, 32, 32, 32).requires_grad_()
    offset = (rand(2, 18, 32, 32) - 0.5).requires_grad_()
    weight = rand(32, 32, 3, 3).requires_grad_()
    compare("deform_conv", (image, offset, weight, 32, 3, 1, 1, 1, 1, 1), region_ops.deform_conv,
            (image, offset, weight))

    logits = (rand(4096, 80) * 8 - 4).requires_grad_()
    target = torch.arange(4096, dtype=torch.int32, device=device) % 80
    normalizer = torch.tensor(2048.0, device=device)
    table = torch.tensor([2, 2, 1, 0, 2, 3, 2], dtype=torch.int32, device=device)
    focal_args = logits, target, normalizer, 2.0, 0.25, 80
    compare("softmax_focal", focal_args, focal_ops.softmax_focal, logits)
    compare("cross_focal", (*focal_args, table, "sum"), focal_ops.cross_focal, logits)

    def boxes(count):
        return torch.cat((rand(count, 3) * 14 - 7, rand(count, 3) * 4 + 1,
                          rand(count, 1) * 3.0), dim=1)

    a, b = boxes(128), boxes(160)
    compare("bev_iou", (a, b), geometry_ops.bev_iou)
    a.requires_grad_()
    compare("iou3d", (a, b), geometry_ops.iou3d, a)
    boxes_nms = boxes(128)
    scores = torch.rand(128, device=device)
    compare("nms3d", (boxes_nms, scores, .35, 96), geometry_ops.nms3d)
    compare("nms3d_normal", (boxes_nms, scores, .35), geometry_ops.nms3d_normal)
    point_boxes = boxes(32).unsqueeze(0)
    points = rand(1, 4096, 3) * 16 - 8
    attrs = rand(1, 4096, 16)
    compare("points_in_boxes", (points, point_boxes), geometry_ops.points_in_boxes)
    feature = attrs[0].requires_grad_()
    compare("roiaware", (point_boxes[0], points[0], feature, (3, 3, 3), 16, "avg"),
            geometry_ops.roiaware, feature)
    compare("roipoint", (points, attrs.detach(), point_boxes, 0.0, 128), geometry_ops.roipoint)


if __name__ == "__main__":
    main()

