"""Pipe aligned RoI rows and the first FP32 box projection on Ascend."""

from contextlib import contextmanager
from functools import lru_cache

import torch
from torch.autograd.function import once_differentiable

from .pap_roi import _run


@contextmanager
def _pipeline(device):
    main = torch.npu.current_stream(device)
    aux = _auxiliary(device)
    try:
        yield main, aux
    finally:
        # All workspaces originate on main. Join before any can be reused.
        main.wait_stream(aux)


@lru_cache(maxsize=8)
def _auxiliary(device):
    return torch.npu.Stream(device=device)


_CHUNK = 4096


class Projection(torch.autograd.Function):
    @staticmethod
    def forward(ctx, table, sizes, w, b, *features):
        pooled = table.new_empty((len(table), 256, 7, 7))
        output = table.new_empty((len(table), 1024))
        specs = []
        with _pipeline(table.device) as (main, aux):
            start = done = 0
            for i, (size, x) in enumerate(zip(sizes, features, strict=True)):
                end = start + size
                if size < 128:
                    if size:
                        pooled[start:end].copy_(x)
                    specs.append(None)
                else:
                    pixels = x.permute(0, 2, 3, 1)
                    scale = 1.0 / (4 << i)
                    specs.append((pixels.shape, scale))
                    # Project complete contiguous rows while the next tile pools.
                    for lo in range(start, end, _CHUNK):
                        hi = min(lo + _CHUNK, end)
                        _run(pixels, table[lo:hi], pooled[lo:hi], scale, 0)
                        if hi - done >= _CHUNK:
                            aux.wait_stream(main)
                            with torch.npu.stream(aux):
                                torch.addmm(
                                    b,
                                    pooled[done:hi].flatten(1),
                                    w.t(),
                                    out=output[done:hi],
                                )
                            done = hi
                start = end
            if done < len(table):
                torch.addmm(b, pooled[done:].flatten(1), w.t(), out=output[done:])
        ctx.spec = specs
        ctx.sizes = sizes
        ctx.set_materialize_grads(False)
        ctx.save_for_backward(table, w, pooled)
        return pooled, output

    @staticmethod
    @once_differentiable
    def backward(ctx, incoming, grad):
        table, w, pooled = ctx.saved_tensors
        channels = pooled.flatten(1)
        with _pipeline(table.device) as (main, aux):
            delta = torch.empty_like(channels)
            if grad is not None:
                grad = grad.contiguous()
            values = []
            start = 0
            for n, spec in zip(ctx.sizes, ctx.spec, strict=True):
                end = start + n
                if not n:
                    values.append(None)
                    continue
                if spec is not None:
                    shape, scale = spec
                    dx = (
                        grad.new_zeros(shape)
                        if grad is not None
                        else pooled.new_zeros(shape)
                    )
                for lo in range(start, end, _CHUNK):
                    hi = min(end, lo + _CHUNK)
                    block = delta[lo:hi]
                    if grad is not None:
                        torch.mm(grad[lo:hi], w, out=block)
                        if incoming is not None:
                            block.add_(incoming[lo:hi].flatten(1))
                    else:
                        block.copy_(incoming[lo:hi].flatten(1))
                    if spec is not None:
                        aux.wait_stream(main)
                        with torch.npu.stream(aux):
                            _run(dx, table[lo:hi], block.view(-1, 256, 7, 7), scale, 1)
                values.append(
                    dx.permute(0, 3, 1, 2)
                    if spec is not None
                    else delta[start:end].view(-1, 256, 7, 7)
                )
                start = end
            dw = db = None
            if grad is not None:
                dw = grad.t().mm(channels)
                db = grad.sum(0)
        return None, None, dw, db, *values
