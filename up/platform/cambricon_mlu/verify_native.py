"""Check the optional C++/BANG C bindings on one MLU."""

import argparse
import os
from statistics import median
from time import perf_counter

import torch
import torch_mlu  # noqa: F401

from up.platform import torch_native
from up.runtime import setup_runtime
from up.tasks.det.models.utils.bbox_helper import bbox_iou_overlaps


def verify_overlap(native, device):
    for rows, cols in ((0, 3), (3, 0), (1, 1), (33, 17), (13, 1041), (23, 8400)):
        for stride in (1, 2):
            a = torch.randn(rows, 5 * stride, device=device)[:, ::stride]
            b = torch.randn(cols, 5 * stride, device=device)[:, ::stride]
            for mode in ("IoU", "IoF", "IoS"):
                out = native.overlap(a, b, mode)
                expected = torch_native.overlap(a, b, mode)
                torch.testing.assert_close(out.cpu(), expected.cpu(), rtol=1e-5, atol=1e-6)
                assert not out.requires_grad
    stream = torch.mlu.Stream()
    with torch.mlu.stream(stream):
        a = torch.tensor([[0., 0., 2., 2.]], device=device, requires_grad=True)
        result = native.overlap(a, a)
    stream.synchronize()
    torch.testing.assert_close(result.cpu(), torch.ones(1, 1))
    assert not result.requires_grad
    torch.testing.assert_close(bbox_iou_overlaps(a, a).cpu(), torch.ones(1, 1))
    print("BANG C overlap verified on", torch.mlu.get_device_name(0))


def verify_nms(native, device):
    for dtype in (torch.float32, torch.float16):
        for size in (0, 1, 33, 255, 257, 520):
            boxes = torch.rand((size, 4), dtype=torch.float32) * 30
            boxes[:, 2:] = boxes[:, :2] + boxes[:, 2:]
            scores = torch.rand((size, 1))
            sortable = torch.cat((boxes, scores), 1).to(dtype)
            dets = sortable[sortable[:, 4].argsort(descending=True)]
            for offset in (0, 1):
                inputs = dets.to(device)
                expected = torch_native.naive_nms(dets, 0.45, offset=offset)
                actual = native.naive_nms(inputs, 0.45, offset=offset)
                torch.testing.assert_close(actual.cpu(), expected)

    a = torch.tensor([[0, 0, 1, 1, 0.5], [0, 0, 1, 1, 0.5],
                      [2, 2, 2, 2, 0.1], [2, 2, 2, 2, 0.0]], dtype=torch.float32)
    for threshold in (0.0, 1.0):
        for offset in (0, 1):
            expected = torch_native.naive_nms(a, threshold, offset=offset)
            inputs = torch.empty((4, 10), device=device)[:, ::2]
            inputs.copy_(a)
            actual = native.naive_nms(inputs, threshold, offset=offset)
            torch.testing.assert_close(actual.cpu(), expected)
    print("BANG C offset-NMS verified on", torch.mlu.get_device_name(0))


def verify_focal(native, device):
    for dtype in (torch.float32, torch.float16):
        for label_dtype in (torch.int32, torch.int64):
            for reduction in ("none", "sum", "mean"):
                for gamma in (0.0, 1.5, 2.0):
                    logits = (torch.randn((9, 14), device=device) * 3).to(dtype)[:, ::2]
                    y = torch.tensor([-1, 0, 1, 2, 3, 4, 5, 6, 7], dtype=label_dtype, device=device)
                    weight = torch.tensor([2.0], device=device)
                    x = logits.detach().requires_grad_()
                    ref = logits.detach().float().requires_grad_()
                    value = native.sigmoid_focal(x, y, weight, gamma, 0.25, 7, reduction)
                    expected = torch_native.sigmoid_focal(ref, y, weight, gamma, 0.25, 7, reduction)
                    torch.testing.assert_close(value.cpu(), expected.cpu(), atol=1e-5, rtol=1e-5)
                    grad = torch.randn(1, device=device).expand_as(value)
                    actual_grad, = torch.autograd.grad(value, x, grad)
                    expected_grad, = torch.autograd.grad(expected, ref, grad)
                    atol = 5e-4 if dtype == torch.float16 else 1e-5
                    torch.testing.assert_close(actual_grad.cpu(), expected_grad.to(dtype).cpu(), atol=atol, rtol=1e-3)

    x = torch.empty((0, 2), device=device, requires_grad=True)
    y = torch.empty(0, dtype=torch.int32, device=device)
    w = torch.tensor(0.5)
    loss = native.sigmoid_focal(x, y, w, 2.0, 0.25, 2, "sum")
    torch.testing.assert_close(loss.cpu(), torch.zeros(1))
    loss.backward()
    assert x.grad.numel() == 0
    print("BANG C Sigmoid Focal Loss forward and backward verified on", torch.mlu.get_device_name(0))

    for dtype in (torch.float32, torch.float16):
        for reduction in ("none", "sum"):
            logits = (torch.randn(157, 37, device=device) * 4).to(dtype)
            y = torch.randint(-1, 38, (157,), device=device, dtype=torch.int32)
            weight = torch.tensor(3.5, device=device)
            x = logits.detach().requires_grad_()
            ref = logits.float().requires_grad_()
            value = native.sigmoid_focal(x, y, weight, 2.0, 0.25, 37, reduction)
            expected = torch_native.sigmoid_focal(ref, y, weight, 2.0, 0.25, 37, reduction)
            torch.testing.assert_close(value.cpu(), expected.cpu(), rtol=2e-5, atol=1e-5)
            grad = torch.randn_like(value)
            actual_grad, = torch.autograd.grad(value, x, grad)
            expected_grad, = torch.autograd.grad(expected, ref, grad)
            torch.testing.assert_close(actual_grad.cpu(), expected_grad.to(dtype).cpu(),
                                       rtol=1e-3, atol=5e-4 if dtype == torch.float16 else 1e-5)
    print("Tiled Focal gamma=2 kernels match on MLU590", flush=True)


def compare(name, baseline, compiled):
    for _ in range(2):
        baseline()
        compiled()
    torch.mlu.synchronize()
    samples = [[], []]
    for turn in range(7):
        order = (0, 1) if turn % 2 == 0 else (1, 0)
        for index in order:
            start = perf_counter()
            (baseline, compiled)[index]()
            torch.mlu.synchronize()
            samples[index].append((perf_counter() - start) * 1000)
    baseline_ms, compiled_ms = map(median, samples)
    print(f"{name}: torch={baseline_ms:.3f} ms native={compiled_ms:.3f} ms ratio={baseline_ms / compiled_ms:.2f}x", flush=True)


def benchmark(native, device):
    def boxes(rows):
        xy = torch.rand(rows, 4, device=device) * 50
        xy[:, 2:] += xy[:, :2]
        return xy


    for rows, cols in ((4, 100), (8, 8400), (32, 8400), (100, 8400)):
        a, b = boxes(rows), boxes(cols)
        compare(f"overlap {rows}x{cols}",
                lambda: torch_native.overlap(a, b), lambda: native.overlap(a, b))

    for rows in (32, 512):
        dets = torch.cat((boxes(rows), torch.linspace(1, 0, rows, device=device)[:, None]), 1)
        compare(f"offset NMS {rows}",
                lambda: torch_native.naive_nms(dets, 0.45, offset=1),
                lambda: native.naive_nms(dets, 0.45, offset=1))

    for rows, cols in ((128, 20), (4096, 80)):
        x = torch.randn(rows, cols, device=device, requires_grad=True)
        y = torch.randint(-1, cols + 1, (rows,), device=device, dtype=torch.int32)
        weight = torch.tensor(10.0, device=device)

        def step(function):
            loss = function(x, y, weight, 2.0, 0.25, cols, "sum")
            torch.autograd.grad(loss, x)

        compare(f"focal fwd+bwd {rows}x{cols}",
                lambda: step(torch_native.sigmoid_focal), lambda: step(native.sigmoid_focal))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", action="store_true", help="also record synchronized operator latency")
    args = parser.parse_args()

    runtime = setup_runtime({"runtime": {"platform": "cambricon_mlu"}})
    runtime.set_device(0)
    native = runtime.native_ops
    os.environ["UP_MLU_CPP_OPS"] = "overlap"
    capabilities = native.capabilities()
    assert capabilities["overlap"]["provider"].endswith(".cpp_ops")
    assert capabilities["naive_nms"]["provider"] == torch_native.__name__

    os.environ["UP_MLU_CPP_OPS"] = "1"
    device = "mlu:0"
    torch.manual_seed(42)
    verify_overlap(native, device)
    verify_nms(native, device)
    verify_focal(native, device)
    if args.benchmark:
        benchmark(native, device)


if __name__ == "__main__":
    main()
